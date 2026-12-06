from __future__ import annotations

import datetime
import decimal
import re
import sqlite3

import pyarrow as pa
from e2e_harness import (
    REGISTRY,
    RunContext,
    assert_lkdfsnap_header,
    assert_markdown_table,
    assert_snap_hash_only_removed,
    build_ducklake_1_1_lifecycle,
    build_ducklake_keyless_fixture,
    compute_ducklake_oracle,
    compute_ducklake_table_changes_oracle,
    compute_keyless_ducklake_oracle,
    compute_parquet_oracle,
    current_snap,
    extract_attribution_mode,
    extract_column_attribution,
    extract_diff_counts,
    extract_outcome,
    extract_samples,
    has_removed_sample,
    make_pk_tables,
    open_ducklake_con,
    parse_json_report,
    validate_sarif_2_1_0,
    write_encrypted_parquet_pare,
    write_multi_parquet,
    write_parquet,
)


@REGISTRY.register(
    "T4-01",
    4,
    "Scenario",
    "E-Commerce Orders Lifecycle (DuckLake 1.1 .sqlite across 4 snapshot pairs)",
)
def test_t4_01_ecommerce_lifecycle(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "ecommerce")

    pairs: list[tuple[str, str, dict[str, str] | None]] = [
        ("inlined_insert", "inlined_delete", None),
        ("inlined_delete", "bare_puffin", {"item_name": "name"}),
        ("bare_puffin", "pfa1_puffin", None),
        ("inlined_delete", "merged", {"item_name": "name"}),
        ("inlined_insert", "added_external", {"item_name": "name"}),
    ]
    for left_lbl, right_lbl, renames in pairs:
        s_a = dl.snaps[left_lbl]
        s_b = dl.snaps[right_lbl]
        oracle = compute_ducklake_oracle(
            dl.attach_uri, s_a, s_b, keys=["id"], renames=renames
        )
        assert oracle.total_diffs > 0

        cmd = [
            "diff",
            dl.snap_uri(s_a),
            dl.snap_uri(s_b),
            "--key",
            "id",
            "--format",
            "json",
        ]
        if renames:
            for r_col, l_col in renames.items():
                cmd.extend(["--rename", f"{r_col}={l_col}"])
        res = ctx.run_lakediff(cmd, expected_exit=1)
        if not res.skipped:
            rep = parse_json_report(res.stdout)
            assert extract_diff_counts(rep) == oracle.counts
            assert extract_column_attribution(rep) == oracle.col_mod_counts
            if (left_lbl, right_lbl) == ("bare_puffin", "pfa1_puffin"):
                assert rep.get("pruned_files", 0) >= 1


@REGISTRY.register(
    "T4-02",
    4,
    "Scenario",
    "SQLite DuckLake 1.1 CI Audit (inspect, snapshot @2, diff @5 --against SARIF & MD)",
)
def test_t4_02_sqlite_ducklake_ci_audit(ctx: RunContext) -> None:
    base_dir = ctx.tmp_dir / "sqlite_ci"
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cat_path = base_dir / "ci.sqlite"
    uri_prefix = f"ducklake:sqlite:{cat_path}"

    con = open_ducklake_con()
    try:
        esc_uri = uri_prefix.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_uri}' AS dl "
            f"(DATA_PATH '{esc_data}', DATA_INLINING_ROW_LIMIT 10);"
        )
        # @1: Create table
        con.execute(
            "CREATE TABLE dl.orders "
            "(id BIGINT, customer VARCHAR, amount DECIMAL(10, 2), status VARCHAR);"
        )
        # @2: Parquet insert (35 > 10)
        con.execute(
            "INSERT INTO dl.orders "
            "SELECT i, 'cust_' || i, (i * 10.50)::DECIMAL(10, 2), 'pending' "
            "FROM range(1, 36) t(i);"
        )
        s_base, _ = current_snap(con, "dl")
        # @3: Inlined insert (3 <= 10)
        con.execute(
            "INSERT INTO dl.orders VALUES "
            "(36, 'cust_36', 42.00, 'pending'), "
            "(37, 'cust_37', 55.00, 'pending'), "
            "(38, 'cust_38', 68.00, 'pending');"
        )
        # @4: Updates (2 rows)
        con.execute(
            "UPDATE dl.orders SET status = 'shipped', amount = 999.99 WHERE id IN (1, 2);"
        )
        # @5: Puffin DV delete (12 > 10)
        con.execute("CALL dl.set_option('write_deletion_vectors', true);")
        con.execute("DELETE FROM dl.orders WHERE id BETWEEN 10 AND 21;")
        s_head, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    assert (s_base, s_head) == (2, 5)
    sq = sqlite3.connect(f"file:{cat_path}?mode=ro", uri=True)
    try:
        dvs = sq.execute(
            "SELECT format, footer_size FROM ducklake_delete_file;"
        ).fetchall()
        assert any(fmt == "puffin" for fmt, _ in dvs), (
            f"Expected real DuckDB Puffin DV in {cat_path}, got {dvs}"
        )
    finally:
        sq.close()

    oracle = compute_ducklake_oracle(
        uri_prefix, s_base, s_head, table_name="orders", keys=["id"]
    )
    assert oracle.counts == (3, 12, 2)
    assert (
        compute_ducklake_table_changes_oracle(
            uri_prefix, s_base, s_head, table_name="orders"
        )
        == oracle.counts
    )

    res_insp = ctx.run_lakediff(
        ["inspect", f"{uri_prefix}@{s_head}", "--format", "json"], expected_exit=0
    )
    if not res_insp.skipped:
        insp = parse_json_report(res_insp.stdout)
        assert insp.get("total_files", 0) >= 1
        assert insp.get("total_rows") == 26
        cols = insp.get("columns", [])
        assert {c["name"] for c in cols} == {"id", "customer", "amount", "status"}

    snap_path = ctx.tmp_dir / "base.snap"
    res_snap = ctx.run_lakediff(
        ["snapshot", f"{uri_prefix}@{s_base}", "--key", "id", "-o", str(snap_path)],
        expected_exit=0,
    )
    if not res_snap.skipped:
        assert_lkdfsnap_header(snap_path)

    sarif_out = ctx.tmp_dir / "gate.sarif"
    md_out = ctx.tmp_dir / "gate.md"

    res_sarif = ctx.run_lakediff(
        [
            "diff",
            f"{uri_prefix}@{s_head}",
            "--against",
            str(snap_path),
            "--key",
            "id",
            "--format",
            "sarif",
            "--report",
            str(sarif_out),
        ],
        expected_exit=1,
    )
    res_md = ctx.run_lakediff(
        [
            "diff",
            f"{uri_prefix}@{s_head}",
            "--against",
            str(snap_path),
            "--key",
            "id",
            "--format",
            "markdown",
            "--report",
            str(md_out),
        ],
        expected_exit=1,
    )
    res_json = ctx.run_lakediff(
        [
            "diff",
            f"{uri_prefix}@{s_head}",
            "--against",
            str(snap_path),
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_sarif.skipped and not res_md.skipped and not res_json.skipped:
        sarif = parse_json_report(sarif_out)
        validate_sarif_2_1_0(sarif, require_results=True)
        result_ids = {r["ruleId"] for r in sarif["runs"][0]["results"]}
        assert {"diff.row_changes", "diff.snap_hash_only_removed"}.issubset(result_ids)
        md_text = md_out.read_text(encoding="utf-8")
        assert_markdown_table(md_text)
        md_lower = md_text.lower()
        assert any(
            tok in md_lower for tok in ("snapshot hash", "hash-only", "hash only")
        ), "Expected snapshot hash-only disclosure in T4-02 Markdown output"
        assert re.search(r"hash:0x[0-9a-fA-F]+", md_text), (
            "Expected hash:0x... in T4-02 Markdown sample rows"
        )
        rep_json = parse_json_report(res_json.stdout)
        assert extract_diff_counts(rep_json) == oracle.counts
        assert_snap_hash_only_removed(res_json.stdout, rep_json, require_samples=True)


@REGISTRY.register(
    "T4-03",
    4,
    "Scenario",
    "100K-Row Multi-File Spill, Attribution Exact & .snap Equivalence",
)
def test_t4_03_100k_multifile_spill_attribution_snap(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(
        100_000,
        n_added=6_000,
        n_removed=4_000,
        n_modified=5_500,
        n_dups=20,
        seed=403,
    )
    l_dir = write_multi_parquet(
        ctx.tmp_dir / "left_lake",
        [l_tbl.slice(0, 50_000), l_tbl.slice(50_000)],
    )
    r_dir = write_multi_parquet(
        ctx.tmp_dir / "right_lake",
        [r_tbl.slice(0, 50_000), r_tbl.slice(50_000)],
    )

    oracle = compute_parquet_oracle(l_dir, r_dir, ["id"])
    assert oracle.counts == (6_000, 4_000, 5_500)
    assert oracle.col_mod_counts == {"val": 5_500, "tag": 5_500}

    snap = ctx.tmp_dir / "lake100k.snap"
    ctx.run_lakediff(
        [
            "snapshot",
            str(l_dir),
            "--key",
            "id",
            "--memory-limit",
            "1MiB",
            "-o",
            str(snap),
        ],
        expected_exit=0,
    )

    res_ram = ctx.run_lakediff(
        [
            "diff",
            str(l_dir),
            str(r_dir),
            "--key",
            "id",
            "--on-dup",
            "warn",
            "--memory-limit",
            "128MiB",
            "--attribution",
            "exact",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_spill = ctx.run_lakediff(
        [
            "diff",
            str(l_dir),
            str(r_dir),
            "--key",
            "id",
            "--on-dup",
            "warn",
            "--memory-limit",
            "1MiB",
            "--attribution",
            "exact",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_snap = ctx.run_lakediff(
        [
            "diff",
            str(r_dir),
            "--against",
            str(snap),
            "--key",
            "id",
            "--on-dup",
            "warn",
            "--memory-limit",
            "1MiB",
            "--format",
            "json",
        ],
        expected_exit=1,
    )

    if not res_ram.skipped and not res_spill.skipped and not res_snap.skipped:
        rep_ram = parse_json_report(res_ram.stdout)
        rep_spill = parse_json_report(res_spill.stdout)
        rep_snap = parse_json_report(res_snap.stdout)
        assert extract_diff_counts(rep_ram) == (6_000, 4_000, 5_500)
        assert extract_diff_counts(rep_spill) == (6_000, 4_000, 5_500)
        assert extract_diff_counts(rep_snap) == (6_000, 4_000, 5_500)
        assert len(extract_samples(rep_snap)) <= 20
        if has_removed_sample(rep_snap):
            assert_snap_hash_only_removed(
                res_snap.stdout, rep_snap, require_samples=True
            )
        assert rep_spill.get("spill_triggered") is True
        assert extract_attribution_mode(rep_ram) == "exact"
        assert extract_attribution_mode(rep_spill) == "exact"
        assert extract_column_attribution(rep_ram) == {"val": 5_500, "tag": 5_500}
        assert extract_column_attribution(rep_spill) == {"val": 5_500, "tag": 5_500}


@REGISTRY.register(
    "T4-04",
    4,
    "Scenario",
    "Legacy DuckLake 1.0 & Canonical Schema Evolution (Int/Decimal/View/Map/TZ)",
)
def test_t4_04_ducklake_1_0_and_canonical_evolution(ctx: RunContext) -> None:
    # Build DuckLake 1.0 catalog with canonical types & schema evolution, plus canonical Parquet parity
    db = ctx.tmp_dir / "legacy10.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 10);"
        )
        con.execute(
            "CREATE TABLE dl.items "
            "(id INT, amt DECIMAL(10, 2), label VARCHAR, ts TIMESTAMP);"
        )
        con.execute(
            "INSERT INTO dl.items VALUES "
            "(1, 12.30, 'a', TIMESTAMP '2026-01-01 00:00:00'), "
            "(2, 45.00, 'b', TIMESTAMP '2026-01-02 00:00:00');"
        )
        s1, _ = current_snap(con, "dl")
        con.execute("ALTER TABLE dl.items ADD COLUMN active BOOLEAN DEFAULT true;")
        con.execute(
            "INSERT INTO dl.items VALUES "
            "(3, 99.50, 'c', TIMESTAMP '2026-01-03 00:00:00', false);"
        )
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    # Downgrade to authentic DuckLake 1.0
    sq = sqlite3.connect(db)
    try:
        sq.executescript(
            """
            UPDATE ducklake_metadata SET value = '1.0' WHERE key = 'version';
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_row_id TO row_id;
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_begin_snapshot TO begin_snapshot;
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_end_snapshot TO end_snapshot;
            ALTER TABLE ducklake_inlined_data_1_2 RENAME COLUMN _ducklake_row_id TO row_id;
            ALTER TABLE ducklake_inlined_data_1_2 RENAME COLUMN _ducklake_begin_snapshot TO begin_snapshot;
            ALTER TABLE ducklake_inlined_data_1_2 RENAME COLUMN _ducklake_end_snapshot TO end_snapshot;
            ALTER TABLE ducklake_data_file DROP COLUMN row_group_count;
            ALTER TABLE ducklake_delete_file DROP COLUMN row_group_count;
            ALTER TABLE ducklake_file_column_stats DROP COLUMN min_is_exact;
            ALTER TABLE ducklake_file_column_stats DROP COLUMN max_is_exact;
            ALTER TABLE ducklake_table_column_stats DROP COLUMN min_is_exact;
            ALTER TABLE ducklake_table_column_stats DROP COLUMN max_is_exact;
            ALTER TABLE ducklake_schema DROP COLUMN parent_schema_id;
            """
        )
        sq.commit()
    finally:
        sq.close()

    oracle_dl = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle_dl.counts == (1, 0, 0)

    # Also test canonical Parquet schema evolution (Int32->Int64, Decimal(10,2)->Decimal(18,4), Utf8->Utf8View, Map order, naive->UTC)
    ts_naive = datetime.datetime(2026, 1, 1, 0, 0, 0)
    ts_utc = datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
    pq_l = write_parquet(
        ctx.tmp_dir / "pq_l.parquet",
        pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "amt": pa.array(
                    [decimal.Decimal("12.30"), decimal.Decimal("45.00")],
                    type=pa.decimal128(10, 2),
                ),
                "label": pa.array(["a", "b"], type=pa.string()),
                "attrs": pa.array(
                    [[("k1", 1), ("k2", 2)], [("k3", 3)]],
                    type=pa.map_(pa.string(), pa.int64()),
                ),
                "ts": pa.array([ts_naive, ts_naive], type=pa.timestamp("us")),
            }
        ),
    )
    pq_r = write_parquet(
        ctx.tmp_dir / "pq_r.parquet",
        pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "amt": pa.array(
                    [decimal.Decimal("12.3000"), decimal.Decimal("45.0000")],
                    type=pa.decimal128(18, 4),
                ),
                "label": pa.array(["a", "b"], type=pa.string_view()),
                "attrs": pa.array(
                    [[("k2", 2), ("k1", 1)], [("k3", 3)]],
                    type=pa.map_(pa.string(), pa.int64()),
                ),
                "ts": pa.array([ts_utc, ts_utc], type=pa.timestamp("us", tz="UTC")),
            }
        ),
    )
    oracle_pq = compute_parquet_oracle(pq_l, pq_r, ["id"], coerce_naive_utc=True)
    assert oracle_pq.counts == (0, 0, 0)

    res_dl = ctx.run_lakediff(
        [
            "diff",
            f"{attach_uri}@{s1}",
            f"{attach_uri}@{s2}",
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_pq = ctx.run_lakediff(
        [
            "diff",
            str(pq_l),
            str(pq_r),
            "--key",
            "id",
            "--coerce-naive-utc",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_dl.skipped and not res_pq.skipped:
        assert extract_diff_counts(parse_json_report(res_dl.stdout)) == oracle_dl.counts
        assert extract_diff_counts(parse_json_report(res_pq.stdout)) == (
            0,
            0,
            0,
        )


@REGISTRY.register(
    "T4-05",
    4,
    "Scenario",
    "Keyless DuckLake Table Change Audit (_ducklake_row_id across inserts/updates/deletes/compaction)",
)
def test_t4_05_keyless_ducklake_audit(ctx: RunContext) -> None:
    kl = build_ducklake_keyless_fixture(ctx.tmp_dir / "keyless_audit")

    for left_lbl, right_lbl in (("v1", "v2"), ("v2", "v4"), ("v1", "v4")):
        s_a = kl.snaps[left_lbl]
        s_b = kl.snaps[right_lbl]
        oracle = compute_keyless_ducklake_oracle(kl.attach_uri, s_a, s_b)
        assert oracle.total_diffs > 0

        res = ctx.run_lakediff(
            [
                "diff",
                kl.snap_uri(s_a),
                kl.snap_uri(s_b),
                "--format",
                "json",
            ],
            expected_exit=1,
        )
        if not res.skipped:
            assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T4-06",
    4,
    "Scenario",
    "Strict Production CI Gate Failure-Mode Matrix (Exit [0, 1, 2, 2, 2])",
)
def test_t4_06_ci_gate_failure_matrix(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_modified=4)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    f32_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array([1.0, 2.0], type=pa.float32()),
        }
    )
    f64_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    p32 = write_parquet(ctx.tmp_dir / "f32.parquet", f32_tbl)
    p64 = write_parquet(ctx.tmp_dir / "f64.parquet", f64_tbl)

    pare = write_encrypted_parquet_pare(ctx.tmp_dir / "pare.parquet")
    bad_snap = ctx.tmp_dir / "bad.snap"
    bad_snap.write_bytes(b"BADMAGIC" + b"\x00" * 100)

    steps: list[tuple[list[str], int]] = [
        (["diff", str(lp), str(lp), "--key", "id", "--format", "json"], 0),
        (
            [
                "diff",
                str(lp),
                str(rp),
                "--key",
                "id",
                "--max-diff",
                "2",
                "--format",
                "json",
            ],
            1,
        ),
        (["diff", str(p64), str(p32), "--key", "id", "--strict"], 2),
        (["diff", str(pare), str(lp), "--key", "id"], 2),
        (["diff", str(rp), "--against", str(bad_snap), "--key", "id"], 2),
    ]

    exits: list[int] = []
    for args, expected in steps:
        res = ctx.run_lakediff(args, expected_exit=expected)
        exits.append(res.returncode)
        if not res.skipped and expected == 0:
            assert extract_outcome(parse_json_report(res.stdout)) == "clean"
        if not res.skipped and expected == 1:
            assert extract_outcome(parse_json_report(res.stdout)) == "finding"
    assert exits == [0, 1, 2, 2, 2]
