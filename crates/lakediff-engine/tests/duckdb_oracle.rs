#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use lakediff_core::schema::SchemaMode;
use lakediff_core::{LakeDiffError, MemoryBudget};
use lakediff_engine::report::{AttributionMode, ExitOutcome, SampleKind};
use lakediff_engine::{DiffOptions, DiffReport, SnapshotOptions, tier2_diff, write_snapshot};
use lakediff_source::open_source;
use serde_json::Value;

fn find_duckdb_binary() -> PathBuf {
    for candidate in ["/opt/homebrew/bin/duckdb", "/usr/local/bin/duckdb"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return p;
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        let exe_name = if cfg!(windows) {
            "duckdb.exe"
        } else {
            "duckdb"
        };
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    panic!("duckdb v2.0.1 binary not found in /opt/homebrew/bin, /usr/local/bin, or PATH");
}

fn ensure_duckdb_v2_with_ducklake(duckdb: &Path) {
    let ver = Command::new(duckdb).arg("--version").output().unwrap();
    assert!(
        ver.status.success(),
        "duckdb --version failed: {}",
        String::from_utf8_lossy(&ver.stderr)
    );
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_str.contains("v2."),
        "expected DuckDB v2.x binary, got `{ver_str}`"
    );

    let ext = Command::new(duckdb)
        .args([
            ":memory:",
            "-json",
            "-c",
            "LOAD ducklake; LOAD sqlite; SELECT 1 AS ok;",
        ])
        .output()
        .unwrap();
    assert!(
        ext.status.success(),
        "failed to load ducklake/sqlite extensions in DuckDB: {}",
        String::from_utf8_lossy(&ext.stderr)
    );
}

fn run_duckdb_exec(duckdb: &Path, sql: &str) {
    let out = Command::new(duckdb)
        .args([":memory:", "-c", sql])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "duckdb SQL failed:\nSQL:\n{sql}\nSTDERR:\n{}\nSTDOUT:\n{}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
}

fn run_duckdb_json(duckdb: &Path, sql: &str) -> Vec<Value> {
    let out = Command::new(duckdb)
        .args([":memory:", "-json", "-c", sql])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "duckdb -json query failed:\nSQL:\n{sql}\nSTDERR:\n{}\nSTDOUT:\n{}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    serde_json::from_str::<Vec<Value>>(trimmed).unwrap_or_else(|e| {
        panic!("failed to parse duckdb -json output: {e}\nRAW:\n{trimmed}\nSQL:\n{sql}")
    })
}

fn current_max_snapshot(duckdb: &Path, db_path: &Path) -> i64 {
    let sql = format!(
        "SET TimeZone = 'UTC'; LOAD ducklake; LOAD sqlite; \
         ATTACH 'ducklake:sqlite:{db}' AS dl (READ_ONLY); \
         SELECT max(snapshot_id) AS snap FROM ducklake_snapshots('dl');",
        db = db_path.display()
    );
    let rows = run_duckdb_json(duckdb, &sql);
    rows[0]["snap"].as_i64().unwrap()
}

fn exec_dl(duckdb: &Path, db_path: &Path, data_path: &Path, stmt: &str) -> i64 {
    exec_dl_with_limit(duckdb, db_path, data_path, 10, stmt)
}

fn exec_dl_with_limit(
    duckdb: &Path,
    db_path: &Path,
    data_path: &Path,
    inlining_limit: usize,
    stmt: &str,
) -> i64 {
    let sql = format!(
        "SET TimeZone = 'UTC'; LOAD ducklake; LOAD sqlite; \
         ATTACH 'ducklake:sqlite:{db}' AS dl (DATA_PATH '{dp}', DATA_INLINING_ROW_LIMIT {inlining_limit}); \
         {stmt}",
        db = db_path.display(),
        dp = data_path.display()
    );
    run_duckdb_exec(duckdb, &sql);
    current_max_snapshot(duckdb, db_path)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OracleCounts {
    left_rows: u64,
    right_rows: u64,
    added: u64,
    removed: u64,
    modified: u64,
}

fn diff_row_maps<K: Ord>(
    left: &BTreeMap<K, Vec<Option<String>>>,
    right: &BTreeMap<K, Vec<Option<String>>>,
) -> OracleCounts {
    let mut added = 0u64;
    let mut removed = 0u64;
    let mut modified = 0u64;

    for (k, lv) in left {
        match right.get(k) {
            None => removed += 1,
            Some(rv) if rv != lv => modified += 1,
            Some(_) => {}
        }
    }
    for k in right.keys() {
        if !left.contains_key(k) {
            added += 1;
        }
    }

    OracleCounts {
        left_rows: left.len() as u64,
        right_rows: right.len() as u64,
        added,
        removed,
        modified,
    }
}

fn json_val_to_canon_opt(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

fn fetch_orders_at_snapshot(
    duckdb: &Path,
    db_path: &Path,
    snap: i64,
) -> BTreeMap<i64, Vec<Option<String>>> {
    let sql = format!(
        "SET TimeZone = 'UTC'; LOAD ducklake; LOAD sqlite; \
         ATTACH 'ducklake:sqlite:{db}' AS dl (READ_ONLY); \
         SELECT id, customer, \
           CASE \
             WHEN amount IS NULL THEN NULL \
             WHEN isnan(amount) THEN 'NaN' \
             WHEN amount = 0.0 THEN '0.0' \
             ELSE printf('%.12g', amount) \
           END AS amount_canon, \
           note \
         FROM dl.main.orders AT (VERSION => {snap}) \
         ORDER BY id;",
        db = db_path.display()
    );
    let rows = run_duckdb_json(duckdb, &sql);
    let mut map = BTreeMap::new();
    for row in rows {
        let id = row["id"].as_i64().unwrap();
        let vals = vec![
            json_val_to_canon_opt(&row["customer"]),
            json_val_to_canon_opt(&row["amount_canon"]),
            json_val_to_canon_opt(&row["note"]),
        ];
        assert!(
            map.insert(id, vals).is_none(),
            "duplicate id {id} in orders AT (VERSION => {snap})"
        );
    }
    map
}

fn apply_orders_table_changes(
    duckdb: &Path,
    db_path: &Path,
    start_snap: i64,
    end_snap: i64,
    initial: &BTreeMap<i64, Vec<Option<String>>>,
) -> BTreeMap<i64, Vec<Option<String>>> {
    let sql = format!(
        "SET TimeZone = 'UTC'; LOAD ducklake; LOAD sqlite; \
         ATTACH 'ducklake:sqlite:{db}' AS dl (READ_ONLY); \
         SELECT snapshot_id, rowid, change_type, id, customer, \
           CASE \
             WHEN amount IS NULL THEN NULL \
             WHEN isnan(amount) THEN 'NaN' \
             WHEN amount = 0.0 THEN '0.0' \
             ELSE printf('%.12g', amount) \
           END AS amount_canon, \
           note \
         FROM ducklake_table_changes('dl', 'main', 'orders', {start_snap}, {end_snap}) \
         ORDER BY snapshot_id ASC, \
           CASE change_type \
             WHEN 'delete' THEN 0 \
             WHEN 'update_preimage' THEN 1 \
             WHEN 'update_postimage' THEN 2 \
             WHEN 'insert' THEN 3 \
             ELSE 4 \
           END ASC, \
           id ASC;",
        db = db_path.display()
    );
    let events = run_duckdb_json(duckdb, &sql);
    let mut state = initial.clone();
    for ev in events {
        let change_type = ev["change_type"].as_str().unwrap();
        let id = ev["id"].as_i64().unwrap();
        let vals = vec![
            json_val_to_canon_opt(&ev["customer"]),
            json_val_to_canon_opt(&ev["amount_canon"]),
            json_val_to_canon_opt(&ev["note"]),
        ];
        match change_type {
            "insert" | "update_postimage" => {
                state.insert(id, vals);
            }
            "delete" => {
                state.remove(&id);
            }
            "update_preimage" => {}
            other => panic!("unexpected ducklake_table_changes change_type `{other}`"),
        }
    }
    state
}

async fn run_lakediff_three_modes(
    left_uri: &str,
    right_uri: &str,
    mut base_opts: DiffOptions,
    scratch: &Path,
    label: &str,
) -> (DiffReport, DiffReport, DiffReport) {
    let left_src = open_source(left_uri).await.unwrap();
    let right_src = open_source(right_uri).await.unwrap();

    // 1. In-memory (128 MiB)
    base_opts.budget = Arc::new(MemoryBudget::default());
    base_opts.force_spill = false;
    base_opts.against_snap = None;
    let mem_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &base_opts)
        .await
        .unwrap();

    // 2. Forced 1 MiB radix spill
    let mut spill_opts = base_opts.clone();
    spill_opts.budget = Arc::new(MemoryBudget::new(1024 * 1024));
    spill_opts.force_spill = true;
    let spill_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &spill_opts)
        .await
        .unwrap();
    assert!(
        spill_rep.spill_triggered,
        "[{label}] expected spill_triggered=true with 1MiB forced spill"
    );

    // 3. .snap baseline (`write_snapshot` + `tier2_diff` `--against`)
    let snap_path = scratch.join(format!("{label}.snap"));
    let mut snap_opts = SnapshotOptions::new(&snap_path, Arc::new(MemoryBudget::default()));
    snap_opts.key_columns = base_opts.key_columns.clone();
    snap_opts.ignore_columns = base_opts.ignore_columns.clone();
    let snap_report = write_snapshot(left_src.as_ref(), &snap_opts).await.unwrap();
    assert_eq!(snap_report.outcome, ExitOutcome::Clean);

    let mut against_opts = base_opts;
    against_opts.budget = Arc::new(MemoryBudget::new(1024 * 1024));
    against_opts.force_spill = false;
    against_opts.against_snap = Some(snap_path);
    let against_rep = tier2_diff(None, right_src.as_ref(), &against_opts)
        .await
        .unwrap();
    assert!(against_rep.baseline_hash_only);

    assert_eq!(
        (mem_rep.added, mem_rep.removed, mem_rep.modified),
        (spill_rep.added, spill_rep.removed, spill_rep.modified),
        "[{label}] mem vs spill mismatch"
    );
    assert_eq!(
        (mem_rep.added, mem_rep.removed, mem_rep.modified),
        (against_rep.added, against_rep.removed, against_rep.modified),
        "[{label}] mem vs --against snapshot mismatch"
    );
    assert_eq!(mem_rep.left_rows, against_rep.left_rows);
    assert_eq!(mem_rep.right_rows, against_rep.right_rows);

    (mem_rep, spill_rep, against_rep)
}

#[tokio::test]
async fn duckdb_oracle_lifecycle_table_changes_sql_and_spill_snapshot_parity() {
    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("lifecycle.sqlite");
    let data_path = dir.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();

    // S1: create table
    let _s1 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CREATE TABLE dl.main.orders (id BIGINT, customer VARCHAR, amount DOUBLE, note VARCHAR);",
    );

    // S2: inlined inserts (<= 10 rows), including -0.0 and NaN floats
    let s2 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "INSERT INTO dl.main.orders VALUES \
         (1, 'alice', (-0.0)::DOUBLE, 'inl1'), \
         (2, 'bob', 20.5, 'inl2'), \
         (3, 'carol', 'NaN'::DOUBLE, 'inl3'), \
         (4, 'dave', 40.0, NULL);",
    );

    // S3: Parquet insert (> 10 rows)
    let s3 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "INSERT INTO dl.main.orders \
         SELECT i, 'cust_' || i, (i * 1.5)::DOUBLE, 'pq' FROM range(10, 55) t(i);",
    );

    // S4: inlined update + inlined delete + inlined delete on Parquet row (<= 10 rows)
    let s4 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "UPDATE dl.main.orders SET amount = 25.0, note = 'upd_inl' WHERE id = 2; \
         DELETE FROM dl.main.orders WHERE id = 4; \
         DELETE FROM dl.main.orders WHERE id = 11;",
    );

    // S5: Explicit Parquet delete file (`write_deletion_vectors = false`, > 10 rows)
    let s5 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL dl.set_option('write_deletion_vectors', false); \
         DELETE FROM dl.main.orders WHERE id BETWEEN 12 AND 23;",
    );

    // S6: Insert a fresh Parquet file (> 10 rows) and delete > 10 rows with Puffin DVs enabled
    // -> bare Puffin DV (footer_size = 0)
    let s6 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL dl.set_option('write_deletion_vectors', true); \
         CALL dl.set_option('rewrite_delete_threshold', 0.0); \
         INSERT INTO dl.main.orders SELECT i, 'puff_' || i, (i * 1.5)::DOUBLE, 'pq2' FROM range(200, 245) t(i); \
         DELETE FROM dl.main.orders WHERE id BETWEEN 200 AND 211;",
    );

    // S7: Second Puffin DV delete on the same Parquet file -> cumulative PFA1 DV (footer_size > 0)
    let s7 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "DELETE FROM dl.main.orders WHERE id BETWEEN 212 AND 223;",
    );

    // S8: Two Parquet inserts with data_inlining_row_limit=0, then S9: compaction (partial_max)
    let s8 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL dl.set_option('data_inlining_row_limit', 0); \
         INSERT INTO dl.main.orders SELECT i, 'c_' || i, (i * 2.0)::DOUBLE, 'b1' FROM range(60, 72) t(i); \
         INSERT INTO dl.main.orders SELECT i, 'c_' || i, (i * 2.0)::DOUBLE, 'b2' FROM range(72, 85) t(i);",
    );
    let s9 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL ducklake_merge_adjacent_files('dl');",
    );
    let s10 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "INSERT INTO dl.main.orders VALUES (100, 'zoe', 9.5, 'post_compact'); \
         UPDATE dl.main.orders SET note = 'post_upd' WHERE id = 65;",
    );

    // Verify DuckDB actually produced:
    // - Parquet delete file
    // - Bare Puffin DV (footer_size = 0) AND cumulative PFA1 Puffin DV (footer_size > 0)
    // - Inlined delete table entries
    // - Compacted file with partial_max IS NOT NULL
    let del_meta = run_duckdb_json(
        &duckdb,
        &format!(
            "LOAD sqlite; \
             SELECT format, footer_size, delete_count \
             FROM sqlite_scan('{db}', 'ducklake_delete_file') \
             ORDER BY delete_file_id;",
            db = db_path.display()
        ),
    );
    assert!(
        del_meta.iter().any(|r| r["format"] == "parquet"),
        "expected Parquet delete file in ducklake_delete_file: {del_meta:?}"
    );
    assert!(
        del_meta
            .iter()
            .any(|r| r["format"] == "puffin" && r["footer_size"].as_i64() == Some(0)),
        "expected bare Puffin DV (footer_size = 0) in ducklake_delete_file: {del_meta:?}"
    );
    assert!(
        del_meta
            .iter()
            .any(|r| r["format"] == "puffin" && r["footer_size"].as_i64().is_some_and(|n| n > 0)),
        "expected cumulative PFA1 Puffin DV (footer_size > 0) in ducklake_delete_file: {del_meta:?}"
    );

    let data_meta = run_duckdb_json(
        &duckdb,
        &format!(
            "LOAD sqlite; \
             SELECT COUNT(*) AS cnt \
             FROM sqlite_scan('{db}', 'ducklake_data_file') \
             WHERE partial_max IS NOT NULL;",
            db = db_path.display()
        ),
    );
    assert!(
        data_meta[0]["cnt"].as_i64().unwrap_or(0) >= 1,
        "expected compacted data file with partial_max IS NOT NULL"
    );

    let inl_del_meta = run_duckdb_json(
        &duckdb,
        &format!(
            "LOAD sqlite; \
             SELECT COUNT(*) AS cnt \
             FROM sqlite_scan('{db}', 'ducklake_inlined_delete_1');",
            db = db_path.display()
        ),
    );
    assert!(
        inl_del_meta[0]["cnt"].as_i64().unwrap_or(0) >= 1,
        "expected ducklake_inlined_delete_1 rows"
    );

    // Verify multiple snapshot pairs across table_changes + SQL AT(VERSION) + lakediff (RAM, spill, .snap)
    let pairs = [
        ("s2_to_s4_inlined_and_parquet", s2, s4),
        ("s3_to_s5_inlined_and_parquet_delete", s3, s5),
        ("s4_to_s6_parquet_and_bare_puffin", s4, s6),
        ("s5_to_s7_cumulative_puffin_dv", s5, s7),
        ("s2_to_s7_full_deletes", s2, s7),
        ("s8_to_s9_compaction_zero_diff", s8, s9),
        ("s7_to_s10_compaction_plus_post", s7, s10),
        ("s2_to_s10_end_to_end", s2, s10),
    ];

    for (label, sa, sb) in pairs {
        let map_a = fetch_orders_at_snapshot(&duckdb, &db_path, sa);
        let map_b = fetch_orders_at_snapshot(&duckdb, &db_path, sb);
        let folded_b = apply_orders_table_changes(&duckdb, &db_path, sa + 1, sb, &map_a);
        assert_eq!(
            folded_b, map_b,
            "[{label}] ducklake_table_changes fold disagreed with AT (VERSION => {sb})"
        );
        let oracle = diff_row_maps(&map_a, &map_b);

        let left_uri = format!("ducklake:sqlite:{}@{sa}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{sb}", db_path.display());
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            attribution_exact: true,
            sample_limit: 50,
            ..Default::default()
        };

        let (mem_rep, _spill_rep, against_rep) =
            run_lakediff_three_modes(&left_uri, &right_uri, opts, dir.path(), label).await;

        assert_eq!(mem_rep.left_rows, oracle.left_rows, "[{label}] left_rows");
        assert_eq!(
            mem_rep.right_rows, oracle.right_rows,
            "[{label}] right_rows"
        );
        assert_eq!(mem_rep.added, oracle.added, "[{label}] added");
        assert_eq!(mem_rep.removed, oracle.removed, "[{label}] removed");
        assert_eq!(mem_rep.modified, oracle.modified, "[{label}] modified");
        assert_eq!(mem_rep.attribution_mode, AttributionMode::Exact);

        if sa == s2 {
            // Rows 1 (-0.0) and 3 (NaN) are canonicalized on both sides / left side.
            assert!(
                mem_rep.canonicalized_float_count >= 2,
                "[{label}] expected canonicalized_float_count >= 2, got {}",
                mem_rep.canonicalized_float_count
            );
        }

        if oracle.removed > 0 {
            assert!(
                against_rep
                    .samples
                    .iter()
                    .any(|s| s.kind == SampleKind::Removed
                        && s.key.starts_with("hash:0x")
                        && s.key.contains("snapshot hashes only")),
                "[{label}] expected hash-only removed sample disclosure, got {:?}",
                against_rep.samples
            );
        }
    }
}

#[tokio::test]
async fn duckdb_oracle_schema_evolution_and_name_mapping() {
    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("schema_evo.sqlite");
    let data_path = dir.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();

    // S1 + S2: Base table with 15 rows (mix of inlined + Parquet)
    let _s1 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CREATE TABLE dl.main.items (id BIGINT, name VARCHAR, price DOUBLE, drop_me VARCHAR);",
    );
    let s2 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "INSERT INTO dl.main.items SELECT i, 'item_' || i, (i * 3.0)::DOUBLE, 'd_' || i FROM range(1, 16) t(i);",
    );

    // S3: ADD COLUMN flag INT DEFAULT 7 + insert new rows with flag=99
    let s3 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "ALTER TABLE dl.main.items ADD COLUMN flag INT DEFAULT 7; \
         INSERT INTO dl.main.items VALUES (16, 'item_16', 48.0, 'd_16', 99), (17, 'item_17', 51.0, 'd_17', 99);",
    );

    // S4: RENAME COLUMN name TO item_name + update 2 rows + insert 1 row
    let s4 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "ALTER TABLE dl.main.items RENAME COLUMN name TO item_name; \
         UPDATE dl.main.items SET price = 999.0 WHERE id IN (2, 12); \
         INSERT INTO dl.main.items VALUES (18, 'item_18', 54.0, 'd_18', 5);",
    );

    // S5: DROP COLUMN drop_me + delete 2 rows
    let s5 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "ALTER TABLE dl.main.items DROP COLUMN drop_me; \
         DELETE FROM dl.main.items WHERE id IN (3, 13);",
    );

    // S6: External Parquet file without field_ids added via ducklake_add_data_files (mapping_id)
    let ext_parquet = dir.path().join("ext_items.parquet");
    run_duckdb_exec(
        &duckdb,
        &format!(
            "COPY (SELECT 19::BIGINT AS id, 'item_19'::VARCHAR AS item_name, 57.0::DOUBLE AS price, 11::INT AS flag \
                   UNION ALL \
                   SELECT 20::BIGINT AS id, 'item_20'::VARCHAR AS item_name, 60.0::DOUBLE AS price, 12::INT AS flag) \
             TO '{}' (FORMAT PARQUET);",
            ext_parquet.display()
        ),
    );
    let s6 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        &format!(
            "CALL ducklake_add_data_files('dl', 'items', '{}');",
            ext_parquet.display()
        ),
    );

    // Verify S2 -> S3: initial_default=7 on pre-DDL rows means rows 1..=15 are unchanged under evolve
    // in live & forced-spill modes; and under intersect mode, .snap --against also matches (2, 0, 0).
    {
        let left_uri = format!("ducklake:sqlite:{}@{s2}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{s3}", db_path.display());
        let left_src = open_source(&left_uri).await.unwrap();
        let right_src = open_source(&right_uri).await.unwrap();

        let evolve_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            ..Default::default()
        };
        let mem_evo = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &evolve_opts)
            .await
            .unwrap();
        assert_eq!(mem_evo.schema_diff.added, vec!["flag"]);
        // Only rows 16 and 17 were added; rows 1..=15 have initial_default=7 on both sides.
        assert_eq!(
            (mem_evo.added, mem_evo.removed, mem_evo.modified),
            (2, 0, 0)
        );

        let mut spill_evo = evolve_opts.clone();
        spill_evo.budget = Arc::new(MemoryBudget::new(1024 * 1024));
        spill_evo.force_spill = true;
        let spill_evo_rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &spill_evo)
            .await
            .unwrap();
        assert!(spill_evo_rep.spill_triggered);
        assert_eq!(
            (
                spill_evo_rep.added,
                spill_evo_rep.removed,
                spill_evo_rep.modified
            ),
            (2, 0, 0)
        );

        let ignored_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            ignore_columns: vec!["flag".to_owned()],
            ..Default::default()
        };
        let (ign_mem, _, _) = run_lakediff_three_modes(
            &left_uri,
            &right_uri,
            ignored_opts,
            dir.path(),
            "evo_add_col_ignored",
        )
        .await;
        assert_eq!(
            (ign_mem.added, ign_mem.removed, ign_mem.modified),
            (2, 0, 0)
        );
    }

    // Verify S3 -> S4 with `--rename item_name=name` against DuckDB SQL AT(VERSION)
    {
        let sql_s3 = run_duckdb_json(
            &duckdb,
            &format!(
                "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS dl (READ_ONLY); \
                 SELECT id, name AS item_name, printf('%.12g', price) AS price, drop_me, flag \
                 FROM dl.main.items AT (VERSION => {s3}) ORDER BY id;",
                db_path.display()
            ),
        );
        let sql_s4 = run_duckdb_json(
            &duckdb,
            &format!(
                "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS dl (READ_ONLY); \
                 SELECT id, item_name, printf('%.12g', price) AS price, drop_me, flag \
                 FROM dl.main.items AT (VERSION => {s4}) ORDER BY id;",
                db_path.display()
            ),
        );
        let to_map = |rows: Vec<Value>| {
            rows.into_iter()
                .map(|r| {
                    (
                        r["id"].as_i64().unwrap(),
                        vec![
                            json_val_to_canon_opt(&r["item_name"]),
                            json_val_to_canon_opt(&r["price"]),
                            json_val_to_canon_opt(&r["drop_me"]),
                            json_val_to_canon_opt(&r["flag"]),
                        ],
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        let oracle = diff_row_maps(&to_map(sql_s3), &to_map(sql_s4));

        let left_uri = format!("ducklake:sqlite:{}@{s3}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{s4}", db_path.display());
        let mut opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            ..Default::default()
        };
        opts.renames
            .insert("item_name".to_owned(), "name".to_owned());

        let left_src = open_source(&left_uri).await.unwrap();
        let right_src = open_source(&right_uri).await.unwrap();
        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(
            (rep.added, rep.removed, rep.modified),
            (oracle.added, oracle.removed, oracle.modified)
        );
        assert_eq!((rep.added, rep.removed, rep.modified), (1, 0, 2));
    }

    // Verify S4 -> S5 under SchemaMode::Intersect (ignores dropped column `drop_me`) vs Evolve
    {
        let left_uri = format!("ducklake:sqlite:{}@{s4}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{s5}", db_path.display());
        let left_src = open_source(&left_uri).await.unwrap();
        let right_src = open_source(&right_uri).await.unwrap();

        let intersect_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Intersect,
            ..Default::default()
        };
        let rep_int = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &intersect_opts)
            .await
            .unwrap();
        // Rows 3 and 13 deleted; remaining rows have identical shared columns.
        assert_eq!(
            (rep_int.added, rep_int.removed, rep_int.modified),
            (0, 2, 0)
        );

        let evolve_opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            schema_mode: SchemaMode::Evolve,
            ..Default::default()
        };
        let rep_evo = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &evolve_opts)
            .await
            .unwrap();
        assert_eq!(rep_evo.schema_diff.removed, vec!["drop_me"]);
        // All 16 surviving rows had non-null `drop_me` in S4 vs NULL in S5.
        assert_eq!(
            (rep_evo.added, rep_evo.removed, rep_evo.modified),
            (0, 2, 16)
        );
    }

    // Verify S5 -> S6 (ducklake_add_data_files + mapping_id) against DuckDB AT(VERSION)
    {
        let sql_s5 = run_duckdb_json(
            &duckdb,
            &format!(
                "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS dl (READ_ONLY); \
                 SELECT id, item_name, printf('%.12g', price) AS price, flag \
                 FROM dl.main.items AT (VERSION => {s5}) ORDER BY id;",
                db_path.display()
            ),
        );
        let sql_s6 = run_duckdb_json(
            &duckdb,
            &format!(
                "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS dl (READ_ONLY); \
                 SELECT id, item_name, printf('%.12g', price) AS price, flag \
                 FROM dl.main.items AT (VERSION => {s6}) ORDER BY id;",
                db_path.display()
            ),
        );
        let to_map = |rows: Vec<Value>| {
            rows.into_iter()
                .map(|r| {
                    (
                        r["id"].as_i64().unwrap(),
                        vec![
                            json_val_to_canon_opt(&r["item_name"]),
                            json_val_to_canon_opt(&r["price"]),
                            json_val_to_canon_opt(&r["flag"]),
                        ],
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        let oracle = diff_row_maps(&to_map(sql_s5), &to_map(sql_s6));

        let left_uri = format!("ducklake:sqlite:{}@{s5}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{s6}", db_path.display());
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..Default::default()
        };
        let (mem_rep, _, _) = run_lakediff_three_modes(
            &left_uri,
            &right_uri,
            opts,
            dir.path(),
            "evo_add_data_files",
        )
        .await;
        assert_eq!(
            (mem_rep.added, mem_rep.removed, mem_rep.modified),
            (oracle.added, oracle.removed, oracle.modified)
        );
        assert_eq!(
            (mem_rep.added, mem_rep.removed, mem_rep.modified),
            (2, 0, 0)
        );
    }
}

#[tokio::test]
async fn duckdb_oracle_keyless_row_id_and_native_ducklake_unsupported() {
    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("keyless.sqlite");
    let data_path = dir.path().join("data");
    std::fs::create_dir_all(&data_path).unwrap();

    // Table with NO natural PK column (duplicate `code` values allowed); diff relies on _ducklake_row_id
    let _s1 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CREATE TABLE dl.main.events (code VARCHAR, val BIGINT);",
    );
    let s2 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "INSERT INTO dl.main.events VALUES ('dup', 1), ('dup', 2), ('solo', 3); \
         INSERT INTO dl.main.events SELECT 'batch_' || (i % 3), i FROM range(10, 35) t(i);",
    );
    let s3 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL dl.set_option('write_deletion_vectors', true); \
         CALL dl.set_option('rewrite_delete_threshold', 0.0); \
         UPDATE dl.main.events SET val = 99 WHERE code = 'solo'; \
         DELETE FROM dl.main.events WHERE val BETWEEN 10 AND 21; \
         INSERT INTO dl.main.events VALUES ('extra', 100);",
    );
    let s4 = exec_dl(
        &duckdb,
        &db_path,
        &data_path,
        "CALL dl.set_option('data_inlining_row_limit', 0); \
         INSERT INTO dl.main.events SELECT 'c', i FROM range(40, 55) t(i); \
         CALL ducklake_merge_adjacent_files('dl');",
    );

    for (label, sa, sb) in [
        ("keyless_s2_s3", s2, s3),
        ("keyless_s2_s4", s2, s4),
        ("keyless_s3_s4", s3, s4),
    ] {
        let fetch_by_rowid = |snap: i64| {
            let rows = run_duckdb_json(
                &duckdb,
                &format!(
                    "LOAD ducklake; LOAD sqlite; ATTACH 'ducklake:sqlite:{}' AS dl (READ_ONLY); \
                     SELECT rowid, code, val FROM dl.main.events AT (VERSION => {snap}) ORDER BY rowid;",
                    db_path.display()
                ),
            );
            rows.into_iter()
                .map(|r| {
                    (
                        r["rowid"].as_i64().unwrap(),
                        vec![
                            json_val_to_canon_opt(&r["code"]),
                            json_val_to_canon_opt(&r["val"]),
                        ],
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };

        let map_a = fetch_by_rowid(sa);
        let map_b = fetch_by_rowid(sb);
        let oracle = diff_row_maps(&map_a, &map_b);

        let left_uri = format!("ducklake:sqlite:{}@{sa}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{sb}", db_path.display());
        let opts = DiffOptions {
            // Omit key_columns -> auto _ducklake_row_id
            key_columns: Vec::new(),
            ..Default::default()
        };
        let (mem_rep, _, _) =
            run_lakediff_three_modes(&left_uri, &right_uri, opts, dir.path(), label).await;

        assert_eq!(mem_rep.key_columns, vec!["_ducklake_row_id"]);
        assert_eq!(
            (mem_rep.added, mem_rep.removed, mem_rep.modified),
            (oracle.added, oracle.removed, oracle.modified),
            "[{label}] keyless _ducklake_row_id mismatch vs DuckDB rowid oracle"
        );
    }

    // Verify native DuckDB `.ducklake` (DUCK-magic) catalog fails cleanly with Unsupported
    let native_path = dir.path().join("native.ducklake");
    let native_data = dir.path().join("native_data");
    std::fs::create_dir_all(&native_data).unwrap();
    run_duckdb_exec(
        &duckdb,
        &format!(
            "LOAD ducklake; \
             ATTACH 'ducklake:{}' AS nat (DATA_PATH '{}'); \
             CREATE TABLE nat.main.t (id BIGINT); \
             INSERT INTO nat.main.t VALUES (1);",
            native_path.display(),
            native_data.display()
        ),
    );
    let err = match open_source(&format!("ducklake:{}", native_path.display())).await {
        Ok(_) => panic!("expected Unsupported for native .ducklake catalog"),
        Err(e) => e,
    };
    match err {
        LakeDiffError::Unsupported(msg) => {
            let lower = msg.to_ascii_lowercase();
            assert!(
                lower.contains("sqlite") && lower.contains("postgres"),
                "expected SQLite/PostgreSQL guidance in Unsupported message, got `{msg}`"
            );
        }
        other => panic!("expected LakeDiffError::Unsupported, got {other:?}"),
    }
}

#[tokio::test]
async fn regression_c1_c2_c3_ducklake_reuse_cross_float_and_initial_default_pruning() {
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use arrow_array::{
        ArrayRef, Float16Array, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);

    let dir = tempfile::tempdir().unwrap();

    // --- C1 (DuckLake): RENAME name -> old_name; ADD COLUMN name DEFAULT 'fresh'; UPDATE id=1 SET name='changed' ---
    {
        let db_path = dir.path().join("reuse.sqlite");
        let data_path = dir.path().join("reuse_data");
        std::fs::create_dir_all(&data_path).unwrap();

        let _s1 = exec_dl(
            &duckdb,
            &db_path,
            &data_path,
            "CREATE TABLE dl.main.items (id BIGINT, name VARCHAR);",
        );
        let s2 = exec_dl(
            &duckdb,
            &db_path,
            &data_path,
            "INSERT INTO dl.main.items SELECT i, 'n_' || i FROM range(1, 6) t(i);",
        );
        let s3 = exec_dl(
            &duckdb,
            &db_path,
            &data_path,
            "ALTER TABLE dl.main.items RENAME COLUMN name TO old_name; \
             ALTER TABLE dl.main.items ADD COLUMN name VARCHAR DEFAULT 'fresh'; \
             UPDATE dl.main.items SET name = 'changed' WHERE id = 1;",
        );

        let left_uri = format!("ducklake:sqlite:{}@{s2}", db_path.display());
        let right_uri = format!("ducklake:sqlite:{}@{s3}", db_path.display());
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            attribution_exact: true,
            sample_limit: 10,
            ..Default::default()
        };
        let left_src = open_source(&left_uri).await.unwrap();
        let right_src = open_source(&right_uri).await.unwrap();
        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();

        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 1));
        assert_eq!(rep.schema_diff.added, vec!["name"]);
        assert!(rep.schema_diff.removed.is_empty());
        assert_eq!(rep.schema_diff.shared_columns, vec!["id", "name->old_name"]);
        assert_eq!(rep.column_attribution.get("name"), Some(&1));
        assert_eq!(rep.column_attribution.get("name->old_name"), None);
        assert_eq!(rep.samples.len(), 1);
        assert_eq!(
            rep.samples[0].values.get("name").map(String::as_str),
            Some("changed")
        );
        assert_eq!(
            rep.samples[0]
                .values
                .get("name->old_name")
                .map(String::as_str),
            Some("n_1")
        );
    }

    // --- C1 (Parquet Order B): [id(1), name(3), old_name(2)] vs [id(1), name(2)] ---
    {
        let fid_field = |name: &str, dt: DataType, fid: &str| {
            let mut m = std::collections::HashMap::new();
            m.insert("PARQUET:field_id".to_owned(), fid.to_owned());
            Field::new(name, dt, false).with_metadata(m)
        };
        let lp = dir.path().join("c1_left.parquet");
        let rp = dir.path().join("c1_right.parquet");
        let l_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                fid_field("id", DataType::Int64, "1"),
                fid_field("name", DataType::Utf8, "2"),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ],
        )
        .unwrap();
        let r_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                fid_field("id", DataType::Int64, "1"),
                fid_field("name", DataType::Utf8, "3"),
                fid_field("old_name", DataType::Utf8, "2"),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringArray::from(vec!["new_a", "new_b"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ],
        )
        .unwrap();
        for (p, b) in [(&lp, &l_batch), (&rp, &r_batch)] {
            let f = std::fs::File::create(p).unwrap();
            let mut w = ArrowWriter::try_new(f, b.schema(), None).unwrap();
            w.write(b).unwrap();
            w.close().unwrap();
        }
        let l_src = open_source(lp.to_str().unwrap()).await.unwrap();
        let r_src = open_source(rp.to_str().unwrap()).await.unwrap();
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            attribution_exact: true,
            ..Default::default()
        };
        let rep = tier2_diff(Some(l_src.as_ref()), r_src.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 2));
        assert_eq!(rep.schema_diff.added, vec!["name"]);
        assert_eq!(rep.schema_diff.shared_columns, vec!["id", "name->old_name"]);
        assert_eq!(rep.column_attribution.get("name"), Some(&2));
        assert_eq!(rep.column_attribution.get("name->old_name"), None);
    }

    // --- C2: Float16/Float32 [-0.0, NaN, 1.5] vs Float64 [0.0, NaN, 1.5] ---
    {
        type F16 = <Float16Type as ArrowPrimitiveType>::Native;
        let f16p = dir.path().join("c2_f16.parquet");
        let f32p = dir.path().join("c2_f32.parquet");
        let f64p = dir.path().join("c2_f64.parquet");

        let b16 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Float16, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float16Array::from(vec![
                    Some(F16::from_f32(-0.0)),
                    Some(F16::NAN),
                    Some(F16::from_f32(1.5)),
                ])),
            ],
        )
        .unwrap();
        let b32 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Float32, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float32Array::from(vec![
                    Some(-0.0),
                    Some(f32::NAN),
                    Some(1.5),
                ])),
            ],
        )
        .unwrap();
        let b64 = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Float64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Float64Array::from(vec![
                    Some(0.0),
                    Some(f64::NAN),
                    Some(1.5),
                ])),
            ],
        )
        .unwrap();
        for (p, b) in [(&f16p, &b16), (&f32p, &b32), (&f64p, &b64)] {
            let f = std::fs::File::create(p).unwrap();
            let mut w = ArrowWriter::try_new(f, b.schema(), None).unwrap();
            w.write(b).unwrap();
            w.close().unwrap();
        }
        let s16 = open_source(f16p.to_str().unwrap()).await.unwrap();
        let s32 = open_source(f32p.to_str().unwrap()).await.unwrap();
        let s64 = open_source(f64p.to_str().unwrap()).await.unwrap();
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..Default::default()
        };
        for src in [&s16, &s32] {
            let rep = tier2_diff(Some(src.as_ref()), s64.as_ref(), &opts)
                .await
                .unwrap();
            assert_eq!(rep.outcome, ExitOutcome::Clean);
            assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 0));
            assert!(rep.canonicalized_float_count >= 2);
            assert_eq!(
                rep.schema_diff.changed[0].compat,
                lakediff_core::schema::SchemaCompat::RepresentationDiff
            );
        }
    }

    // --- C3 (PE4): Cross-catalog initial_defaults differing disables O(1) pruning ---
    {
        let left_db = dir.path().join("c3_left.sqlite");
        let right_db = dir.path().join("c3_right.sqlite");
        let data_path = dir.path().join("c3_data");
        std::fs::create_dir_all(&data_path).unwrap();

        let _ = exec_dl(
            &duckdb,
            &left_db,
            &data_path,
            "CREATE TABLE dl.main.items (id BIGINT, v INT); \
             INSERT INTO dl.main.items SELECT i, i::INT FROM range(1, 21) t(i); \
             ALTER TABLE dl.main.items ADD COLUMN tag VARCHAR DEFAULT 'v1';",
        );
        std::fs::copy(&left_db, &right_db).unwrap();
        run_duckdb_exec(
            &duckdb,
            &format!(
                "LOAD sqlite; ATTACH '{}' AS sq (TYPE sqlite); \
                 UPDATE sq.ducklake_column SET initial_default = 'v2' WHERE column_name = 'tag'; \
                 DETACH sq;",
                right_db.display()
            ),
        );

        let left_uri = format!("ducklake:sqlite:{}", left_db.display());
        let right_uri = format!("ducklake:sqlite:{}", right_db.display());
        let left_src = open_source(&left_uri).await.unwrap();
        let right_src = open_source(&right_uri).await.unwrap();
        let opts = DiffOptions {
            key_columns: vec!["id".to_owned()],
            ..Default::default()
        };
        let rep = tier2_diff(Some(left_src.as_ref()), right_src.as_ref(), &opts)
            .await
            .unwrap();
        assert_eq!(rep.pruned_files, 0);
        assert_eq!(rep.pruned_rows, 0);
        assert_eq!((rep.added, rep.removed, rep.modified), (0, 0, 20));
        assert_eq!(rep.outcome, ExitOutcome::Finding);

        // DuckLake inspect & check coverage
        let insp = lakediff_engine::inspect(left_src.as_ref()).await.unwrap();
        assert_eq!(insp.total_files, 1);
        assert_eq!(insp.total_rows, 20);
        assert!(insp.columns.iter().any(|c| c.name == "tag"));

        let c_path = dir.path().join("dl_contract.toml");
        std::fs::write(
            &c_path,
            "[table]\nrow_count_min = 20\nrow_count_max = 20\n[columns.id]\nunique = true\nnot_null = true\n[columns.tag]\nallowed_values = [\"v1\"]\n",
        )
        .unwrap();
        let chk = lakediff_engine::check(
            left_src.as_ref(),
            &lakediff_engine::CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(c_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();
        assert_eq!(chk.outcome, ExitOutcome::Clean);
        assert!(chk.rules.iter().all(|r| r.passed));
    }
}

#[tokio::test]
async fn regression_r4_b1_ducklake_inlined_and_add_column_tier0_safety() {
    use lakediff_engine::{CheckOptions, MetaDiffOptions, check, inspect, meta_diff};
    use lakediff_source::StatsStatus;

    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);
    let dir = tempfile::tempdir().unwrap();

    // 1. DuckLake 1.1: 1 Parquet row (id=1, limit=0) + 1 active inlined row (id=2, limit=100)
    // `check` with `[columns.id] unique = true` MUST pass (ExitOutcome::Clean, failed_count == 0).
    {
        let db_path = dir.path().join("r4_uniq.sqlite");
        let data_path = dir.path().join("r4_uniq_data");
        std::fs::create_dir_all(&data_path).unwrap();

        let _ = exec_dl_with_limit(
            &duckdb,
            &db_path,
            &data_path,
            0,
            "CREATE TABLE dl.main.t (id BIGINT); INSERT INTO dl.main.t VALUES (1);",
        );
        let _ = exec_dl_with_limit(
            &duckdb,
            &db_path,
            &data_path,
            100,
            "INSERT INTO dl.main.t VALUES (2);",
        );

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let contract_path = dir.path().join("uniq_contract.toml");
        std::fs::write(&contract_path, "[columns.id]\nunique = true\n").unwrap();

        let chk = check(
            src.as_ref(),
            &CheckOptions {
                as_of: None,
                precomputed_duplicates: None,
                contract_path: Some(contract_path),
                contract_object: None,
                baseline: None,
                save_profile: None,
                budget: Arc::new(MemoryBudget::default()),
                vector_columns: Vec::new(),
            },
        )
        .await
        .unwrap();

        assert_eq!(chk.outcome, ExitOutcome::Clean);
        let uniq_rule = chk
            .rules
            .iter()
            .find(|r| r.rule_id == "contract.unique" && r.column.as_deref() == Some("id"))
            .expect("contract.unique rule present");
        assert!(uniq_rule.passed);
        assert_eq!(uniq_rule.failed_count, 0);
    }

    // 2. DuckLake 1.1: Parquet (v in [10, 20]) + active inlined (v = 150)
    // `inspect` reports `v` as StatsStatus::Unknown (min_is_exact=false, max_is_exact=false, null_count=None)
    // and `meta_diff` against [150, 200] reports bounds_disjoint == None (no false meta.bounds_disjoint).
    {
        let db_left = dir.path().join("r4_bounds_left.sqlite");
        let data_left = dir.path().join("r4_bounds_left_data");
        std::fs::create_dir_all(&data_left).unwrap();

        let _ = exec_dl_with_limit(
            &duckdb,
            &db_left,
            &data_left,
            0,
            "CREATE TABLE dl.main.t (id BIGINT, v BIGINT); \
             INSERT INTO dl.main.t VALUES (1, 10), (2, 20);",
        );
        let _ = exec_dl_with_limit(
            &duckdb,
            &db_left,
            &data_left,
            100,
            "INSERT INTO dl.main.t VALUES (3, 150);",
        );

        let db_right = dir.path().join("r4_bounds_right.sqlite");
        let data_right = dir.path().join("r4_bounds_right_data");
        std::fs::create_dir_all(&data_right).unwrap();
        let _ = exec_dl_with_limit(
            &duckdb,
            &db_right,
            &data_right,
            0,
            "CREATE TABLE dl.main.t (id BIGINT, v BIGINT); \
             INSERT INTO dl.main.t VALUES (3, 150), (4, 200);",
        );

        let left_src = open_source(&format!("ducklake:sqlite:{}", db_left.display()))
            .await
            .unwrap();
        let right_src = open_source(&format!("ducklake:sqlite:{}", db_right.display()))
            .await
            .unwrap();

        let insp = inspect(left_src.as_ref()).await.unwrap();
        assert_eq!(insp.total_rows, 3);
        let v_col = insp
            .columns
            .iter()
            .find(|c| c.name == "v")
            .expect("column v present");
        assert_eq!(v_col.stats_status, StatsStatus::Unknown);
        assert!(!v_col.min_is_exact);
        assert!(!v_col.max_is_exact);
        assert_eq!(v_col.null_count, None);

        let md = meta_diff(
            left_src.as_ref(),
            right_src.as_ref(),
            &MetaDiffOptions::default(),
        )
        .await
        .unwrap();
        let v_diff = md
            .column_stats
            .iter()
            .find(|c| c.name == "v")
            .expect("v stats diff present");
        assert_eq!(v_diff.left_status, StatsStatus::Unknown);
        assert_eq!(v_diff.bounds_disjoint, None);
        assert!(
            !md.findings
                .iter()
                .any(|f| f.rule_id == "meta.bounds_disjoint" && f.column.as_deref() == Some("v")),
            "unexpected false meta.bounds_disjoint finding: {:?}",
            md.findings
        );
    }

    // 3. DuckLake 1.1: `ADD COLUMN tag DEFAULT 'v1'` after File 1 + File 2 (tag='v2')
    // `inspect` reports `tag` as StatsStatus::Unknown (min_is_exact=false, max_is_exact=false), never Exact ['v2', 'v2'].
    {
        let db_path = dir.path().join("r4_add_col.sqlite");
        let data_path = dir.path().join("r4_add_col_data");
        std::fs::create_dir_all(&data_path).unwrap();

        let _ = exec_dl_with_limit(
            &duckdb,
            &db_path,
            &data_path,
            0,
            "CREATE TABLE dl.main.t (id BIGINT); INSERT INTO dl.main.t VALUES (1);",
        );
        let _ = exec_dl_with_limit(
            &duckdb,
            &db_path,
            &data_path,
            0,
            "ALTER TABLE dl.main.t ADD COLUMN tag VARCHAR DEFAULT 'v1'; \
             INSERT INTO dl.main.t VALUES (2, 'v2');",
        );

        let src = open_source(&format!("ducklake:sqlite:{}", db_path.display()))
            .await
            .unwrap();
        let insp = inspect(src.as_ref()).await.unwrap();
        assert_eq!(insp.total_rows, 2);
        let tag_col = insp
            .columns
            .iter()
            .find(|c| c.name == "tag")
            .expect("column tag present");
        assert_eq!(tag_col.stats_status, StatsStatus::Unknown);
        assert!(!tag_col.min_is_exact);
        assert!(!tag_col.max_is_exact);
        assert_eq!(tag_col.null_count, None);
        assert_ne!(tag_col.min_display.as_deref(), Some("v2"));
    }
}

#[tokio::test]
async fn regression_r5_b1_ducklake_all_deleted_profile_and_strict_schema_mode() {
    use lakediff_core::drift::{ColumnProfile, DriftStatus, TableProfile};
    use lakediff_engine::{BaselineInput, CheckOptions, check};

    let duckdb = find_duckdb_binary();
    ensure_duckdb_v2_with_ducklake(&duckdb);
    let dir = tempfile::tempdir().unwrap();

    let db_path = dir.path().join("r5_all_deleted.sqlite");
    let data_path = dir.path().join("r5_all_deleted_data");
    std::fs::create_dir_all(&data_path).unwrap();

    let _s1 = exec_dl_with_limit(
        &duckdb,
        &db_path,
        &data_path,
        100,
        "CREATE TABLE dl.main.t (id BIGINT, v DOUBLE, tag VARCHAR);",
    );
    // S2: both inlined and Parquet rows
    let s2 = exec_dl_with_limit(
        &duckdb,
        &db_path,
        &data_path,
        10,
        "INSERT INTO dl.main.t VALUES (1, 1.5, 'a'), (2, 2.5, 'b'); \
         INSERT INTO dl.main.t SELECT i, i * 1.0, 'p' FROM range(10, 25) t(i);",
    );
    // S3: delete all active rows (0 active rows remaining)
    let s3 = exec_dl_with_limit(&duckdb, &db_path, &data_path, 10, "DELETE FROM dl.main.t;");
    // S4: schema change on all-deleted table
    let s4 = exec_dl_with_limit(
        &duckdb,
        &db_path,
        &data_path,
        10,
        "ALTER TABLE dl.main.t ADD COLUMN extra VARCHAR;",
    );

    let strict_contract = dir.path().join("strict.toml");
    std::fs::write(&strict_contract, "[table]\nschema_mode = \"strict\"\n").unwrap();
    let prof_path = dir.path().join("s3_profile.json");

    let s2_uri = format!("ducklake:sqlite:{}@{s2}", db_path.display());
    let s3_uri = format!("ducklake:sqlite:{}@{s3}", db_path.display());
    let s4_uri = format!("ducklake:sqlite:{}@{s4}", db_path.display());

    let s2_src = open_source(&s2_uri).await.unwrap();
    let s3_src = open_source(&s3_uri).await.unwrap();
    let s4_src = open_source(&s4_uri).await.unwrap();

    // 1. All-deleted DuckLake snapshot with --save-profile emits all 3 columns.
    let save_rep = check(
        s3_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: None,
            contract_object: None,
            baseline: None,
            save_profile: Some(prof_path.clone()),
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(save_rep.outcome, ExitOutcome::Clean);
    assert_eq!(save_rep.total_rows, 0);
    let saved: TableProfile =
        serde_json::from_str(&std::fs::read_to_string(&prof_path).unwrap()).unwrap();
    assert_eq!(saved.row_count, 0);
    assert_eq!(saved.columns.len(), 3);
    assert!(matches!(saved.columns["id"], ColumnProfile::Numeric(_)));
    assert!(matches!(saved.columns["v"], ColumnProfile::Numeric(_)));
    assert!(matches!(
        saved.columns["tag"],
        ColumnProfile::Categorical(_)
    ));

    // 2. All-deleted @3 baseline vs non-empty @2 current -> Clean under strict schema_mode.
    let rep = check(
        s2_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(strict_contract.clone()),
            contract_object: None,
            baseline: Some(BaselineInput::Source(open_source(&s3_uri).await.unwrap())),
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(rep.outcome, ExitOutcome::Clean);
    let schema_rule = rep
        .rules
        .iter()
        .find(|r| r.rule_id == "contract.schema_mode")
        .unwrap();
    assert!(schema_rule.passed, "{}", schema_rule.message);
    assert_eq!(schema_rule.failed_count, 0);
    assert_eq!(rep.drift["id"].status, DriftStatus::Unknown);
    assert_eq!(rep.drift["v"].status, DriftStatus::Unknown);
    assert_eq!(rep.drift["tag"].status, DriftStatus::Ok);

    // 3. Non-empty @2 baseline vs all-deleted @3 current -> Clean under strict schema_mode.
    let rev_rep = check(
        s3_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(strict_contract.clone()),
            contract_object: None,
            baseline: Some(BaselineInput::Source(open_source(&s2_uri).await.unwrap())),
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(rev_rep.outcome, ExitOutcome::Clean);
    let rev_rule = rev_rep
        .rules
        .iter()
        .find(|r| r.rule_id == "contract.schema_mode")
        .unwrap();
    assert!(rev_rule.passed, "{}", rev_rule.message);
    assert_eq!(rev_rule.failed_count, 0);

    // 4. All-deleted @3 baseline vs @4 (with ADD COLUMN extra) -> Finding under strict schema_mode.
    let diff_rep = check(
        s4_src.as_ref(),
        &CheckOptions {
            as_of: None,
            precomputed_duplicates: None,
            contract_path: Some(strict_contract),
            contract_object: None,
            baseline: Some(BaselineInput::Source(open_source(&s3_uri).await.unwrap())),
            save_profile: None,
            budget: Arc::new(MemoryBudget::default()),
            vector_columns: Vec::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(diff_rep.outcome, ExitOutcome::Finding);
    let diff_rule = diff_rep
        .rules
        .iter()
        .find(|r| r.rule_id == "contract.schema_mode")
        .unwrap();
    assert!(!diff_rule.passed);
    assert_eq!(diff_rule.failed_count, 1);
}
