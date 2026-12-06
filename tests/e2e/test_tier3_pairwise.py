from __future__ import annotations

import datetime
import decimal

import pyarrow as pa
from e2e_harness import (
    REGISTRY,
    RunContext,
    assert_markdown_table,
    assert_snap_hash_only_removed,
    build_ducklake_1_0_sqlite_fixture,
    build_ducklake_1_1_lifecycle,
    build_ducklake_keyless_fixture,
    compute_ducklake_oracle,
    compute_keyless_ducklake_oracle,
    compute_parquet_oracle,
    extract_attribution_mode,
    extract_canonicalized_float_count,
    extract_column_attribution,
    extract_diff_counts,
    extract_outcome,
    extract_samples,
    make_pk_tables,
    parse_json_report,
    validate_sarif_2_1_0,
    write_parquet,
)


@REGISTRY.register(
    "T3-01",
    3,
    "F1xF2xF4",
    "30K rows with --memory-limit 1MiB, --on-dup warn, --max-diff 10, --format sarif",
)
def test_t3_01_spill_ondup_maxdiff_sarif(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(
        30_000, n_added=8, n_removed=4, n_modified=5, n_dups=2, seed=301
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (8, 4, 5)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--memory-limit",
            "1MiB",
            "--on-dup",
            "warn",
            "--max-diff",
            "10",
            "--format",
            "sarif",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        sarif = parse_json_report(res.stdout)
        validate_sarif_2_1_0(sarif, require_results=True)
        run0 = sarif["runs"][0]
        rule_ids = {r["id"] for r in run0["tool"]["driver"]["rules"]}
        result_ids = {r["ruleId"] for r in run0["results"]}
        assert {"diff.duplicate_pk", "diff.row_changes"}.issubset(rule_ids)
        assert {"diff.duplicate_pk", "diff.row_changes"}.issubset(result_ids)


@REGISTRY.register(
    "T3-02",
    3,
    "F1xF3",
    "Composite PK + nested List/Struct + --schema-mode evolve + --rename + --ignore-columns",
)
def test_t3_02_composite_nested_evolve_rename_ignore(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "k1": pa.array(["a", "b", "c"], type=pa.string()),
            "k2": pa.array([1, 2, 3], type=pa.int64()),
            "tags": pa.array([[1, 2], [3], [4]], type=pa.list_(pa.int32())),
            "meta": pa.array(
                [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}, {"x": 3, "y": "c"}],
                type=pa.struct([("x", pa.int64()), ("y", pa.string())]),
            ),
            "l_val": pa.array([10, 20, 30], type=pa.int64()),
            "ts": pa.array([100, 200, 300], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "k1": pa.array(["a", "b", "c"], type=pa.string()),
            "k2": pa.array([1, 2, 3], type=pa.int64()),
            "tags": pa.array([[1, 2], [3, 9], [4]], type=pa.list_(pa.int32())),
            "meta": pa.array(
                [{"y": "a", "x": 1}, {"y": "b", "x": 2}, {"y": "c", "x": 3}],
                type=pa.struct([("y", pa.string()), ("x", pa.int64())]),
            ),
            "r_val": pa.array([10, 20, 30], type=pa.int64()),
            "ts": pa.array([999, 999, 999], type=pa.int64()),
            "added_col": pa.array([None, None, None], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(
        lp,
        rp,
        ["k1", "k2"],
        renames={"r_val": "l_val"},
        ignore_columns={"ts"},
        schema_mode="evolve",
    )
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "k1,k2",
            "--schema-mode",
            "evolve",
            "--rename",
            "r_val=l_val",
            "--ignore-columns",
            "ts",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T3-03",
    3,
    "F1xF5",
    "Forced 1MiB spill .snap + diff --against with canonical -0.0/NaN/Decimal/Utf8View",
)
def test_t3_03_spill_snap_canonical(ctx: RunContext) -> None:
    n = 25_000
    l_tbl = pa.table(
        {
            "id": pa.array(list(range(1, n + 1)), type=pa.int32()),
            "flt": pa.array(
                [-0.0 if i % 2 == 0 else float("nan") for i in range(n)],
                type=pa.float64(),
            ),
            "dec": pa.array([decimal.Decimal("12.30")] * n, type=pa.decimal128(10, 2)),
            "txt": pa.array([f"s_{i % 50}" for i in range(n)], type=pa.string()),
        }
    )
    r_txt = [f"s_{i % 50}" for i in range(n)]
    r_txt[0] = "changed_row_0"
    r_tbl = pa.table(
        {
            "id": pa.array(list(range(1, n + 1)), type=pa.int64()),
            "flt": pa.array(
                [0.0 if i % 2 == 0 else float("nan") for i in range(n)],
                type=pa.float64(),
            ),
            "dec": pa.array(
                [decimal.Decimal("12.3000")] * n, type=pa.decimal128(18, 4)
            ),
            "txt": pa.array(r_txt, type=pa.string_view()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap = ctx.tmp_dir / "canon.snap"

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 1)

    ctx.run_lakediff(
        [
            "snapshot",
            str(lp),
            "--key",
            "id",
            "--memory-limit",
            "1MiB",
            "-o",
            str(snap),
        ],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap),
            "--key",
            "id",
            "--memory-limit",
            "1MiB",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        assert rep.get("spill_triggered") is True
        cnt = extract_canonicalized_float_count(rep)
        assert cnt is not None and cnt >= 12_500


@REGISTRY.register(
    "T3-04",
    3,
    "F2xF3",
    "--strict + --coerce-naive-utc + --schema-mode intersect passes cleanly",
)
def test_t3_04_strict_coerce_intersect(ctx: RunContext) -> None:
    ts = datetime.datetime(2026, 7, 1, 8, 30, 0)
    ts_utc = datetime.datetime(2026, 7, 1, 8, 30, 0, tzinfo=datetime.UTC)
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "ts": pa.array([ts, ts], type=pa.timestamp("us")),
            "left_only": pa.array([10, 20]),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "ts": pa.array([ts_utc, ts_utc], type=pa.timestamp("us", tz="UTC")),
            "right_only": pa.array(["x", "y"]),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(
        lp, rp, ["id"], schema_mode="intersect", coerce_naive_utc=True
    )
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--schema-mode",
            "intersect",
            "--coerce-naive-utc",
            "--strict",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "clean"
        assert extract_diff_counts(rep) == (0, 0, 0)


@REGISTRY.register(
    "T3-05",
    3,
    "F2xF4",
    "5,000 modified rows + --attribution exact + --sample 5 + --report out.json",
)
def test_t3_05_attribution_exact_sample_report(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5_500, n_modified=5_000, seed=305)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    out_json = ctx.tmp_dir / "out.json"

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 5_000)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--attribution",
            "exact",
            "--sample",
            "5",
            "--format",
            "json",
            "--report",
            str(out_json),
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(out_json)
        assert extract_diff_counts(rep) == oracle.counts
        assert extract_attribution_mode(rep) == "exact"
        assert extract_column_attribution(rep) == oracle.col_mod_counts
        assert len(extract_samples(rep)) <= 5


@REGISTRY.register(
    "T3-06",
    3,
    "F3xF6",
    "DuckLake 1.1 initial_default + mapping_id + --ignore-columns + --schema-mode evolve",
)
def test_t3_06_ducklake_evolution_ignore_columns(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_evo")
    s_a = dl.snaps["inlined_delete"]
    s_b = dl.snaps["added_external"]

    oracle = compute_ducklake_oracle(
        dl.attach_uri,
        s_a,
        s_b,
        keys=["id"],
        ignore_columns={"tags"},
        renames={"item_name": "name"},
        schema_mode="evolve",
    )
    assert oracle.modified == 0 and oracle.added > 0

    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s_a),
            dl.snap_uri(s_b),
            "--key",
            "id",
            "--ignore-columns",
            "tags",
            "--rename",
            "item_name=name",
            "--schema-mode",
            "evolve",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T3-07",
    3,
    "F5xF6",
    "DuckLake 1.1 .sqlite @inlined_insert .snap baseline vs live @inlined_delete",
)
def test_t3_07_ducklake_snap_baseline_vs_live(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_snap")
    s_a = dl.snaps["inlined_insert"]
    s_b = dl.snaps["inlined_delete"]

    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (34, 0, 1)

    snap = ctx.tmp_dir / "s_a.snap"
    ctx.run_lakediff(
        ["snapshot", dl.snap_uri(s_a), "--key", "id", "-o", str(snap)],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s_b),
            "--against",
            str(snap),
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T3-08",
    3,
    "F5xF7",
    "DuckLake 1.1 @post_ddl_insert .snap vs compacted @merged (partial_max + PFA1)",
)
def test_t3_08_ducklake_snap_vs_compacted_pfa1(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_comp")
    s_a = dl.snaps["post_ddl_insert"]
    s_b = dl.snaps["merged"]

    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.added > 0 and oracle.removed > 0

    snap = ctx.tmp_dir / "s_a.snap"
    ctx.run_lakediff(
        ["snapshot", dl.snap_uri(s_a), "--key", "id", "-o", str(snap)],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s_b),
            "--against",
            str(snap),
            "--key",
            "id",
            "--sample",
            "100",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        assert_snap_hash_only_removed(res.stdout, rep, require_samples=True)


@REGISTRY.register(
    "T3-09",
    3,
    "F6xF7",
    "SQLite DuckLake 1.1 combining inlining, PFA1, inlined_delete, partial_max & @timestamp",
)
def test_t3_09_sqlite_ducklake_timestamp_and_deletes(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_sq")
    ts1 = dl.snap_times[dl.snaps["inlined_delete"]]
    ts2 = dl.snap_times[dl.snaps["merged"]]

    oracle = compute_ducklake_oracle(
        dl.attach_uri,
        ts1,
        ts2,
        keys=["id"],
        renames={"item_name": "name"},
    )
    assert oracle.added > 0

    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(ts1),
            dl.snap_uri(ts2),
            "--key",
            "id",
            "--rename",
            "item_name=name",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T3-10",
    3,
    "F4xF7",
    "Keyless DuckLake diff (--key omitted) + --max-diff 5% + SARIF & Markdown",
)
def test_t3_10_keyless_ducklake_sarif_markdown(ctx: RunContext) -> None:
    kl = build_ducklake_keyless_fixture(ctx.tmp_dir / "dl_kl")
    s1 = kl.snaps["v1"]
    s2 = kl.snaps["v2"]

    oracle = compute_keyless_ducklake_oracle(kl.attach_uri, s1, s2)
    assert oracle.counts == (1, 0, 1)

    res_sarif = ctx.run_lakediff(
        [
            "diff",
            kl.snap_uri(s1),
            kl.snap_uri(s2),
            "--max-diff",
            "5%",
            "--format",
            "sarif",
        ],
        expected_exit=1,
    )
    res_md = ctx.run_lakediff(
        [
            "diff",
            kl.snap_uri(s1),
            kl.snap_uri(s2),
            "--max-diff",
            "5%",
            "--format",
            "markdown",
        ],
        expected_exit=1,
    )
    res_json = ctx.run_lakediff(
        [
            "diff",
            kl.snap_uri(s1),
            kl.snap_uri(s2),
            "--max-diff",
            "5%",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_sarif.skipped and not res_md.skipped and not res_json.skipped:
        validate_sarif_2_1_0(parse_json_report(res_sarif.stdout), require_results=True)
        assert_markdown_table(res_md.stdout)
        rep = parse_json_report(res_json.stdout)
        assert extract_diff_counts(rep) == (1, 0, 1)
        assert rep.get("key_columns") == ["_ducklake_row_id"]


@REGISTRY.register(
    "T3-11",
    3,
    "F2xF7",
    "DuckLake 1.0 with inlined rows + deletes + --on-dup match + --sample 5",
)
def test_t3_11_ducklake_1_0_ondup_sample(ctx: RunContext) -> None:
    dl10 = build_ducklake_1_0_sqlite_fixture(ctx.tmp_dir / "dl10")
    s1 = dl10.snaps["inlined"]
    s2 = dl10.snaps["updated_deleted"]

    oracle = compute_ducklake_oracle(dl10.attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (16, 0, 1)

    res = ctx.run_lakediff(
        [
            "diff",
            dl10.snap_uri(s1),
            dl10.snap_uri(s2),
            "--key",
            "id",
            "--on-dup",
            "match",
            "--sample",
            "5",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        samples = extract_samples(rep)
        assert 1 <= len(samples) <= 5


@REGISTRY.register(
    "T3-12",
    3,
    "F1xF2xF5",
    "snapshot --ignore-columns + diff --against + --max-diff 1% gating",
)
def test_t3_12_snap_ignore_maxdiff_percent(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array(list(range(1, 201)), type=pa.int64()),
            "val": pa.array(list(range(1, 201)), type=pa.int64()),
            "ts": pa.array([100] * 200, type=pa.int64()),
        }
    )
    r_vals = list(range(1, 201))
    r_vals[0] = -1  # 1 diff out of 200 = 0.5% (<= 1%)
    r_tbl = pa.table(
        {
            "id": pa.array(list(range(1, 201)), type=pa.int64()),
            "val": pa.array(r_vals, type=pa.int64()),
            "ts": pa.array([999] * 200, type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap = ctx.tmp_dir / "base.snap"

    oracle = compute_parquet_oracle(lp, rp, ["id"], ignore_columns={"ts"})
    assert oracle.counts == (0, 0, 1)

    ctx.run_lakediff(
        [
            "snapshot",
            str(lp),
            "--key",
            "id",
            "--ignore-columns",
            "ts",
            "-o",
            str(snap),
        ],
        expected_exit=0,
    )
    res_clean = ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap),
            "--key",
            "id",
            "--ignore-columns",
            "ts",
            "--max-diff",
            "1%",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_clean.skipped:
        assert extract_outcome(parse_json_report(res_clean.stdout)) == "clean"
