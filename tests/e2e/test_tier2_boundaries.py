from __future__ import annotations

import datetime
import decimal
import sqlite3

import pyarrow as pa
from e2e_harness import (
    REGISTRY,
    RunContext,
    assert_lkdfsnap_header,
    assert_markdown_summary,
    assert_markdown_table,
    assert_snap_hash_only_removed,
    assert_term_output,
    build_ducklake_1_1_lifecycle,
    build_ducklake_encrypted_fixture,
    build_ducklake_keyless_fixture,
    build_native_ducklake_catalog,
    compute_ducklake_oracle,
    compute_ducklake_vs_parquet_oracle,
    compute_keyless_ducklake_oracle,
    compute_parquet_oracle,
    current_snap,
    extract_attribution_mode,
    extract_canonicalized_float_count,
    extract_column_attribution,
    extract_diff_counts,
    extract_outcome,
    extract_samples,
    make_pk_tables,
    open_ducklake_con,
    parse_json_report,
    validate_sarif_2_1_0,
    write_encrypted_parquet_pare,
    write_multi_parquet,
    write_parquet,
)

# ---------------------------------------------------------------------------
# F1: Boundaries & Edge Cases (6 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T2-F1-01", 2, "F1", "Empty vs empty Parquet yields (0, 0, 0)")
def test_t2_f1_01_empty_vs_empty(ctx: RunContext) -> None:
    empty = pa.table(
        {
            "id": pa.array([], type=pa.int64()),
            "val": pa.array([], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", empty)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", empty)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=0,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "clean"
        assert extract_diff_counts(rep) == (0, 0, 0)


@REGISTRY.register("T2-F1-02", 2, "F1", "Empty vs non-empty Parquet and reverse")
def test_t2_f1_02_empty_vs_nonempty(ctx: RunContext) -> None:
    empty = pa.table(
        {
            "id": pa.array([], type=pa.int64()),
            "val": pa.array([], type=pa.int64()),
            "tag": pa.array([], type=pa.string()),
        }
    )
    non_empty, _ = make_pk_tables(50)
    ep = write_parquet(ctx.tmp_dir / "empty.parquet", empty)
    fp = write_parquet(ctx.tmp_dir / "full.parquet", non_empty)

    od_add = compute_parquet_oracle(ep, fp, ["id"])
    od_rem = compute_parquet_oracle(fp, ep, ["id"])
    assert od_add.counts == (50, 0, 0)
    assert od_rem.counts == (0, 50, 0)

    r1 = ctx.run_lakediff(
        ["diff", str(ep), str(fp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    r2 = ctx.run_lakediff(
        ["diff", str(fp), str(ep), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not r1.skipped and not r2.skipped:
        assert extract_diff_counts(parse_json_report(r1.stdout)) == (50, 0, 0)
        assert extract_diff_counts(parse_json_report(r2.stdout)) == (0, 50, 0)


@REGISTRY.register(
    "T2-F1-03",
    2,
    "F1",
    "L2 sub-partitioning > 2 MiB (70K dup + 100K unique rows under --on-dup match --memory-limit 8MiB)",
)
def test_t2_f1_03_l2_skewed_bucket(ctx: RunContext) -> None:
    n_dup = 70_000
    n_uniq = 100_000
    # 70K rows on id=1 -> 2.24 MiB (> 2 MiB L2 threshold) in one L1 bucket;
    # + 100K distinct PKs (id=2..100001) = 5.44 MiB total > 5 MiB StatePool under --memory-limit 8MiB
    ids = [1] * n_dup + list(range(2, 2 + n_uniq))
    l_vals = list(range(n_dup)) + list(range(n_uniq))
    r_vals = list(l_vals)
    r_vals[0] = -999
    r_vals[n_dup - 1] = -888
    r_vals[n_dup] = -1
    r_vals[n_dup + 50_000] = -2
    r_vals[-1] = -3

    l_tbl = pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "seq": pa.array(l_vals, type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "seq": pa.array(r_vals, type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 5)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--on-dup",
            "match",
            "--memory-limit",
            "8MiB",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        assert rep.get("spill_triggered") is True
        assert rep.get("l2_spill_triggered") is True


@REGISTRY.register(
    "T2-F1-04",
    2,
    "F1",
    "Multi-file directory vs multi-row-group single file with permuted columns",
)
def test_t2_f1_04_multifile_vs_multirowgroup(ctx: RunContext) -> None:
    parts = [
        pa.table(
            {
                "id": pa.array(list(range(i * 20, (i + 1) * 20)), type=pa.int64()),
                "a": pa.array([f"v_{j}" for j in range(i * 20, (i + 1) * 20)]),
                "b": pa.array(list(range(i * 20, (i + 1) * 20)), type=pa.int32()),
            }
        )
        for i in range(3)
    ]
    dir_a = write_multi_parquet(ctx.tmp_dir / "dir_a", parts)
    combined = pa.concat_tables(parts)
    permuted = pa.table(
        {
            "b": combined["b"],
            "a": combined["a"],
            "id": combined["id"],
        }
    )
    dir_b = ctx.tmp_dir / "dir_b"
    write_parquet(dir_b / "single.parquet", permuted, row_group_size=12)

    oracle = compute_parquet_oracle(dir_a, dir_b, ["id"])
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        ["diff", str(dir_a), str(dir_b), "--key", "id", "--format", "json"],
        expected_exit=0,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == (0, 0, 0)


@REGISTRY.register(
    "T2-F1-05",
    2,
    "F1",
    "NULL values and NULL composite PKs match DuckDB sentinel-aware oracle",
)
def test_t2_f1_05_null_values_and_null_pk(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "k1": pa.array([1, 2, 3, 4], type=pa.int64()),
            "k2": pa.array([None, "x", "y", None], type=pa.string()),
            "v": pa.array([None, 10, None, 40], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "k1": pa.array([1, 2, 3, 4], type=pa.int64()),
            "k2": pa.array([None, "x", "y", None], type=pa.string()),
            "v": pa.array([99, None, None, 40], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["k1", "k2"])
    assert oracle.counts == (0, 0, 2)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "k1,k2", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F1-06",
    2,
    "F1",
    "100K-row forced 1MiB spill accuracy without BudgetExceeded",
)
def test_t2_f1_06_100k_forced_spill(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(
        100_000, n_added=100, n_removed=50, n_modified=120, seed=206
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (100, 50, 120)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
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
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


# ---------------------------------------------------------------------------
# F2: Diff Options, Gating & Hydration Boundaries (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F2-01", 2, "F2", "--on-dup error aborts with Exit 2 on duplicate PK"
)
def test_t2_f2_01_on_dup_error(ctx: RunContext) -> None:
    l_tbl = pa.table({"id": pa.array([1, 1, 2]), "v": pa.array([10, 20, 30])})
    r_tbl = pa.table({"id": pa.array([1, 2]), "v": pa.array([10, 30])})
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--on-dup", "error"],
        expected_exit=2,
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register(
    "T2-F2-02",
    2,
    "F2",
    "--sample 0 returns exact counts with 0 hydrated samples",
)
def test_t2_f2_02_sample_zero(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_modified=25)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 25)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--sample",
            "0",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        assert len(extract_samples(rep)) == 0


@REGISTRY.register(
    "T2-F2-03",
    2,
    "F2",
    "> 4096 modified rows: default sampled vs --attribution exact",
)
def test_t2_f2_03_attribution_above_4096(ctx: RunContext) -> None:
    n = 6_000
    l_ids = list(range(1, n + 1))
    l_v1 = [10] * n
    l_v2 = [20] * n
    r_v1 = [99 if i < 3000 else 10 for i in range(n)]
    r_v2 = [88 if 3000 <= i < 5000 else 20 for i in range(n)]

    lp = write_parquet(
        ctx.tmp_dir / "left.parquet",
        pa.table({"id": l_ids, "v1": l_v1, "v2": l_v2}),
    )
    rp = write_parquet(
        ctx.tmp_dir / "right.parquet",
        pa.table({"id": l_ids, "v1": r_v1, "v2": r_v2}),
    )

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 5000)
    assert oracle.col_mod_counts == {"v1": 3000, "v2": 2000}

    res_sampled = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    res_exact = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--attribution",
            "exact",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_sampled.skipped and not res_exact.skipped:
        rep_s = parse_json_report(res_sampled.stdout)
        rep_e = parse_json_report(res_exact.stdout)
        assert extract_attribution_mode(rep_s) == "sampled"
        assert extract_attribution_mode(rep_e) == "exact"
        assert extract_diff_counts(rep_e) == oracle.counts
        col_attr = extract_column_attribution(rep_e)
        assert col_attr.get("v1") == 3000, f"Unexpected v1 attribution: {col_attr}"
        assert col_attr.get("v2") == 2000, f"Unexpected v2 attribution: {col_attr}"


@REGISTRY.register(
    "T2-F2-04", 2, "F2", "--max-diff 0 and --max-diff 100% boundary thresholds"
)
def test_t2_f2_04_max_diff_zero_and_100pct(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(20, n_modified=1)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--max-diff", "0"],
        expected_exit=1,
    )
    ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--max-diff", "100%"],
        expected_exit=0,
    )


@REGISTRY.register(
    "T2-F2-05",
    2,
    "F2",
    "--attribution-samples 10 is deterministic and tags sampled mode",
)
def test_t2_f2_05_attribution_samples_deterministic(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(600, n_modified=500)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 500)

    args = [
        "diff",
        str(lp),
        str(rp),
        "--key",
        "id",
        "--attribution-samples",
        "10",
        "--format",
        "json",
    ]
    r1 = ctx.run_lakediff(args, expected_exit=1)
    r2 = ctx.run_lakediff(args, expected_exit=1)
    if not r1.skipped and not r2.skipped:
        assert r1.stdout == r2.stdout
        assert extract_attribution_mode(parse_json_report(r1.stdout)) == "sampled"


# ---------------------------------------------------------------------------
# F3: Schema Alignment & --strict Boundaries (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F3-01",
    2,
    "F3",
    "--coerce-naive-utc resolves naive vs UTC timestamp under --strict",
)
def test_t2_f3_01_coerce_naive_utc_strict(ctx: RunContext) -> None:
    ts = datetime.datetime(2026, 6, 1, 12, 0, 0)
    ts_utc = datetime.datetime(2026, 6, 1, 12, 0, 0, tzinfo=datetime.UTC)
    l_tbl = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "created_at": pa.array([ts], type=pa.timestamp("us")),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "created_at": pa.array([ts_utc], type=pa.timestamp("us", tz="UTC")),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"], coerce_naive_utc=True)
    assert oracle.counts == (0, 0, 0)

    ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--strict"],
        expected_exit=2,
    )
    res_coerced = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--coerce-naive-utc",
            "--strict",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_coerced.skipped:
        assert extract_diff_counts(parse_json_report(res_coerced.stdout)) == (
            0,
            0,
            0,
        )


@REGISTRY.register(
    "T2-F3-02",
    2,
    "F3",
    "--strict promotes LossyNumeric (Decimal vs Float64) to Exit 2",
)
def test_t2_f3_02_strict_lossy_numeric(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "amt": pa.array(
                [decimal.Decimal("1.50"), decimal.Decimal("2.50")],
                type=pa.decimal128(10, 2),
            ),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "amt": pa.array([1.5, 2.5], type=pa.float64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--strict"],
        expected_exit=2,
    )
    res_evolve = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res_evolve.skipped:
        rep = parse_json_report(res_evolve.stdout)
        changed = rep["schema_diff"]["changed"]
        assert any(
            c["name"] == "amt" and c["compat"] == "LossyNumeric" for c in changed
        ), f"Missing LossyNumeric schema change: {changed}"
        assert any(
            f["rule_id"] == "diff.lossy_numeric" for f in rep.get("findings", [])
        ), f"Missing diff.lossy_numeric finding: {rep.get('findings')}"


@REGISTRY.register(
    "T2-F3-03",
    2,
    "F3",
    "Incompatible type change (Int64 vs Utf8) emits breaking schema finding",
)
def test_t2_f3_03_incompatible_type_evolve(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array([10, 20], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array(["10", "20"], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--schema-mode",
            "evolve",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_outcome(parse_json_report(res.stdout)) == "finding"


@REGISTRY.register(
    "T2-F3-04", 2, "F3", "Reversed physical column order yields (0, 0, 0)"
)
def test_t2_f3_04_reversed_column_order(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "a": pa.array([10, 20, 30]),
            "b": pa.array(["x", "y", "z"]),
            "c": pa.array([True, False, True]),
        }
    )
    r_tbl = pa.table(
        {
            "c": pa.array([True, False, True]),
            "b": pa.array(["x", "y", "z"]),
            "a": pa.array([10, 20, 30]),
            "id": pa.array([1, 2, 3], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=0,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == (0, 0, 0)


@REGISTRY.register(
    "T2-F3-05",
    2,
    "F3",
    "Multiple --rename flags combined with --ignore-columns",
)
def test_t2_f3_05_multi_rename_and_ignore(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "l1": pa.array([10, 20]),
            "l2": pa.array(["a", "b"]),
            "extra": pa.array([1, 2]),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "r1": pa.array([10, 20]),
            "r2": pa.array(["a", "b"]),
            "extra": pa.array([99, 88]),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(
        lp,
        rp,
        ["id"],
        renames={"r1": "l1", "r2": "l2"},
        ignore_columns={"extra"},
    )
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--rename",
            "r1=l1",
            "--rename",
            "r2=l2",
            "--ignore-columns",
            "extra",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == (0, 0, 0)


# ---------------------------------------------------------------------------
# F4: Output Format & Report Boundaries (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F4-01", 2, "F4", "Deterministic byte-for-byte JSON and SARIF outputs"
)
def test_t2_f4_01_deterministic_json_sarif(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(40, n_added=3, n_removed=2, n_modified=4)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    for fmt in ("json", "sarif"):
        args = ["diff", str(lp), str(rp), "--key", "id", "--format", fmt]
        r1 = ctx.run_lakediff(args, expected_exit=1)
        r2 = ctx.run_lakediff(args, expected_exit=1)
        if not r1.skipped and not r2.skipped:
            assert r1.stdout == r2.stdout


@REGISTRY.register(
    "T2-F4-02", 2, "F4", "Clean diff under --format sarif has empty results"
)
def test_t2_f4_02_clean_sarif(ctx: RunContext) -> None:
    l_tbl, _ = make_pk_tables(20)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(lp), "--key", "id", "--format", "sarif"],
        expected_exit=0,
    )
    if not res.skipped:
        validate_sarif_2_1_0(parse_json_report(res.stdout), require_results=False)


@REGISTRY.register(
    "T2-F4-03",
    2,
    "F4",
    "Markdown escapes pipe and newline characters inside cell values",
)
def test_t2_f4_03_markdown_escaping(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "col|pipe": pa.array(["a|b\r\nc"], type=pa.string()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "col|pipe": pa.array(["x|y\rz"], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "markdown"],
        expected_exit=1,
    )
    if not res.skipped:
        assert_markdown_table(res.stdout)
        # Ensure pipes are escaped and no raw unescaped CR/LF breaks table lines
        assert "\\|" in res.stdout
        assert "\r" not in res.stdout
        table_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("|")]
        assert table_lines
        for ln in table_lines:
            assert ln.endswith("|")


@REGISTRY.register("T2-F4-04", 2, "F4", "Unwritable --report path returns Exit 2")
def test_t2_f4_04_unwritable_report_path(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(10)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    bad_path = ctx.tmp_dir / "missing_dir_xyz" / "out.json"

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--report",
            str(bad_path),
        ],
        expected_exit=2,
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register(
    "T2-F4-05",
    2,
    "F4",
    "lakediff snapshot supports all 4 output formats (term/json/markdown/sarif)",
)
def test_t2_f4_05_snapshot_all_formats(ctx: RunContext) -> None:
    l_tbl, _ = make_pk_tables(40)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)

    for idx, fmt in enumerate(("term", "json", "markdown", "sarif")):
        snap = ctx.tmp_dir / f"s_{idx}.snap"
        res = ctx.run_lakediff(
            [
                "snapshot",
                str(lp),
                "--key",
                "id",
                "-o",
                str(snap),
                "--format",
                fmt,
            ],
            expected_exit=0,
        )
        if not res.skipped:
            _ver, snap_rows = assert_lkdfsnap_header(snap)
            assert snap_rows == 40
            if fmt == "json":
                rep = parse_json_report(res.stdout)
                assert rep["row_count"] == 40
                assert rep["key_columns"] == ["id"]
                assert rep["outcome"] == "clean"
            elif fmt == "sarif":
                validate_sarif_2_1_0(parse_json_report(res.stdout))
            elif fmt == "markdown":
                assert_markdown_summary(res.stdout)
            else:
                assert_term_output(res.stdout)


# ---------------------------------------------------------------------------
# F5: .snap Baselines Boundaries & Negative Cases (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F5-01",
    2,
    "F5",
    "Forced 1MiB spill during snapshot and diff --against on 25K rows",
)
def test_t2_f5_01_forced_1mib_snap_and_against(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(
        25_000, n_added=20, n_removed=10, n_modified=15, seed=251
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap = ctx.tmp_dir / "spill.snap"

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (20, 10, 15)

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
    "T2-F5-02",
    2,
    "F5",
    "Corrupt .snap magic / CRC32 / truncation returns Exit 2",
)
def test_t2_f5_02_corrupt_snap_rejected(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    bad_snap = ctx.tmp_dir / "corrupt.snap"
    bad_snap.write_bytes(b"NOTSNAP!" + b"\x00" * 128)

    res1 = ctx.run_lakediff(
        ["diff", str(rp), "--against", str(bad_snap), "--key", "id"],
        expected_exit=2,
    )
    if not res1.skipped:
        assert res1.stderr.strip()

    # Also test valid header with flipped byte if binary is live
    good_snap = ctx.tmp_dir / "good.snap"
    snap_res = ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(good_snap)],
        expected_exit=0,
    )
    if not snap_res.skipped and good_snap.is_file():
        buf = bytearray(good_snap.read_bytes())
        buf[-1] ^= 0xFF
        flipped = ctx.tmp_dir / "flipped.snap"
        flipped.write_bytes(bytes(buf))
        ctx.run_lakediff(
            ["diff", str(rp), "--against", str(flipped), "--key", "id"],
            expected_exit=2,
        )


@REGISTRY.register("T2-F5-03", 2, "F5", ".snap --key mismatch returns Exit 2")
def test_t2_f5_03_snap_key_mismatch(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "other": pa.array([10, 20, 30], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    snap = ctx.tmp_dir / "base.snap"

    ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap)], expected_exit=0
    )
    res = ctx.run_lakediff(
        ["diff", str(lp), "--against", str(snap), "--key", "other"],
        expected_exit=2,
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register(
    "T2-F5-04",
    2,
    "F5",
    ".snap schema mismatch under --schema-mode strict fails cleanly",
)
def test_t2_f5_04_snap_schema_mismatch(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "a": pa.array([10, 20, 30], type=pa.int64()),
        }
    )
    r_tbl = pa.table({"id": pa.array([1, 2, 3], type=pa.int64())})
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap = ctx.tmp_dir / "base.snap"

    ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap)], expected_exit=0
    )
    ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap),
            "--key",
            "id",
            "--schema-mode",
            "strict",
        ],
        expected_exit=1,
    )


@REGISTRY.register(
    "T2-F5-05",
    2,
    "F5",
    ".snap removed-row count, bounded hydration, and explicit hash-only display without baseline Parquet",
)
def test_t2_f5_05_snap_removed_hydration(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_removed=10)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap = ctx.tmp_dir / "base.snap"

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 10, 0)

    res_snap = ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap)], expected_exit=0
    )
    if not res_snap.skipped:
        lp.unlink()  # Delete baseline Parquet to prove --against does not need it
    res = ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap),
            "--key",
            "id",
            "--sample",
            "5",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == (0, 10, 0)
        samples = extract_samples(rep)
        assert 1 <= len(samples) <= 5
        assert_snap_hash_only_removed(res.stdout, rep, require_samples=True)


# ---------------------------------------------------------------------------
# F6: DuckLake 1.0/1.1 Catalog & Inlining Boundaries (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F6-01",
    2,
    "F6",
    "DuckLake SQLite inlined TEXT types match Parquet flush with 0 diffs",
)
def test_t2_f6_01_sqlite_inlined_text_types(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "inline_types.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"
    flushed = ctx.tmp_dir / "flushed.parquet"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 10);"
        )
        con.execute(
            "CREATE TABLE dl.items ("
            "id BIGINT, d DOUBLE, dec DECIMAL(10, 2), dt DATE, "
            "ts TIMESTAMPTZ, arr INT[], flag BOOLEAN, note VARCHAR);"
        )
        con.execute(
            "INSERT INTO dl.items VALUES "
            "(1, 3.5, 12.30, DATE '2026-01-15', TIMESTAMPTZ '2026-01-15 10:00:00+00', [1, 2], true, 'ok'), "
            "(2, '-0.0'::DOUBLE, 0.00, DATE '2026-02-01', TIMESTAMPTZ '2026-02-01 00:00:00+00', [3], false, NULL), "
            "(3, 'NaN'::DOUBLE, 1.00, DATE '2026-03-01', TIMESTAMPTZ '2026-03-01 00:00:00+00', [], true, 'nan_row');"
        )
        snap_id, _ = current_snap(con, "dl")
        esc_f = str(flushed).replace("'", "''")
        con.execute(f"COPY (SELECT * FROM dl.items) TO '{esc_f}' (FORMAT PARQUET);")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_vs_parquet_oracle(
        attach_uri, snap_id, flushed, keys=["id"]
    )
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            f"{attach_uri}@{snap_id}",
            str(flushed),
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == (0, 0, 0)
        cnt = extract_canonicalized_float_count(rep)
        assert cnt is not None and cnt >= 1


@REGISTRY.register(
    "T2-F6-02",
    2,
    "F6",
    "DuckLake relative path inheritance (data_path -> schema -> NULL table -> file)",
)
def test_t2_f6_02_relative_path_inheritance(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "rel_paths.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 0);"
        )
        con.execute("CREATE SCHEMA dl.analytics;")
        con.execute("CREATE TABLE dl.analytics.metrics (id BIGINT, val INT);")
        con.execute(
            "INSERT INTO dl.analytics.metrics SELECT i, i * 10 FROM range(1, 15) t(i);"
        )
        s1, _ = current_snap(con, "dl")
        con.execute(
            "INSERT INTO dl.analytics.metrics SELECT i, i * 10 FROM range(15, 25) t(i);"
        )
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    # Verify relative path flags and simulate NULL table.path while moving file to schema dir
    sq = sqlite3.connect(db)
    try:
        row = sq.execute(
            "SELECT s.path, s.path_is_relative, t.path, t.path_is_relative "
            "FROM ducklake_schema s JOIN ducklake_table t ON s.schema_id = t.schema_id "
            "WHERE t.table_name = 'metrics';"
        ).fetchone()
        assert row is not None and row[1] == 1 and row[3] == 1
        schema_rel = str(row[0])
        table_rel = str(row[2])
        files = sq.execute("SELECT path FROM ducklake_data_file;").fetchall()
        for (fp_rel,) in files:
            src = data_dir / schema_rel / table_rel / str(fp_rel)
            dst = data_dir / schema_rel / str(fp_rel)
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
        sq.execute(
            "UPDATE ducklake_table SET path = NULL WHERE table_name = 'metrics';"
        )
        sq.commit()
    finally:
        sq.close()

    oracle = compute_ducklake_oracle(
        attach_uri, s1, s2, table_name="analytics.metrics", keys=["id"]
    )
    # DuckLake table qualifier in lakediff vs DuckDB: check analytics.metrics
    assert oracle.counts == (10, 0, 0)

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F6-03",
    2,
    "F6",
    "User column named row_id in DuckLake 1.1 does not collide with _ducklake_row_id",
)
def test_t2_f6_03_user_column_named_row_id(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "uid.sqlite"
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
        con.execute("CREATE TABLE dl.items (id BIGINT, row_id VARCHAR);")
        con.execute(
            "INSERT INTO dl.items VALUES (1, 'usr_1'), (2, 'usr_2'), (3, 'usr_3');"
        )
        s1, _ = current_snap(con, "dl")
        con.execute("UPDATE dl.items SET row_id = 'usr_2_mod' WHERE id = 2;")
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F6-04",
    2,
    "F6",
    "Multi-version inlined tables (_1_1 and _1_2) read accurately across ADD COLUMN",
)
def test_t2_f6_04_multi_version_inlined_tables(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "mv_inline.sqlite"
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
        con.execute("CREATE TABLE dl.items (id BIGINT, name VARCHAR);")
        con.execute("INSERT INTO dl.items VALUES (1, 'a'), (2, 'b');")
        s1, _ = current_snap(con, "dl")
        con.execute("ALTER TABLE dl.items ADD COLUMN tag VARCHAR DEFAULT 'v1';")
        con.execute("INSERT INTO dl.items VALUES (3, 'c', 'v2');")
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (1, 0, 0)

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F6-05",
    2,
    "F6",
    "Historical stats staleness guard avoids mutable ducklake_table_column_stats",
)
def test_t2_f6_05_historical_stats_staleness_guard(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "stats_guard.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 0);"
        )
        con.execute("CREATE TABLE dl.items (id BIGINT, score INT);")
        con.execute("INSERT INTO dl.items SELECT i, 100 FROM range(1, 21) t(i);")
        s1, _ = current_snap(con, "dl")
        con.execute("INSERT INTO dl.items SELECT i, 200 FROM range(21, 41) t(i);")
        s2, _ = current_snap(con, "dl")
        # Latest snapshot widens range and deletes earlier rows (updating table_column_stats)
        con.execute("DELETE FROM dl.items WHERE id <= 40;")
        con.execute("INSERT INTO dl.items VALUES (9999, 9999);")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (20, 0, 0)

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


# ---------------------------------------------------------------------------
# F7: DuckLake Deletes, Compaction, Keyless & Encryption Boundaries (6 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F7-01",
    2,
    "F7",
    "Keyless DuckLake diff (--key omitted) uses _ducklake_row_id",
)
def test_t2_f7_01_keyless_ducklake_row_id(ctx: RunContext) -> None:
    kl = build_ducklake_keyless_fixture(ctx.tmp_dir / "dl_kl")
    s1 = kl.snaps["v1"]
    s2 = kl.snaps["v2"]

    oracle = compute_keyless_ducklake_oracle(kl.attach_uri, s1, s2)
    assert oracle.counts == (1, 0, 1)

    res = ctx.run_lakediff(
        ["diff", kl.snap_uri(s1), kl.snap_uri(s2), "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F7-02",
    2,
    "F7",
    "Tier 0 O(1) file pruning skips untouched file while reading file with deletes",
)
def test_t2_f7_02_tier0_o1_file_pruning(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "prune.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 0);"
        )
        con.execute("CREATE TABLE dl.items (id BIGINT, val INT);")
        con.execute("INSERT INTO dl.items SELECT i, i FROM range(1, 51) t(i);")
        con.execute("INSERT INTO dl.items SELECT i, i FROM range(51, 101) t(i);")
        s1, _ = current_snap(con, "dl")
        # Delete only from file 2 (id 51..100); file 1 (id 1..50) untouched
        con.execute("DELETE FROM dl.items WHERE id IN (60, 70, 80);")
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (0, 3, 0)

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F7-03",
    2,
    "F7",
    "partial_max Tier 0 guard does NOT prune compacted file when partial_max > S",
)
def test_t2_f7_03_partial_max_tier0_guard(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_pm")
    s_a = dl.snaps["merge_batch1"]
    s_b = dl.snaps["merge_batch2"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (12, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s_a),
            dl.snap_uri(s_b),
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
    "T2-F7-04",
    2,
    "F7",
    "initial_default distinguishes SQL NULL vs literal string 'NULL'",
)
def test_t2_f7_04_initial_default_null_vs_string_null(ctx: RunContext) -> None:
    db = ctx.tmp_dir / "idef_null.sqlite"
    data_dir = ctx.tmp_dir / "data"
    data_dir.mkdir()
    attach_uri = f"ducklake:sqlite:{db}"

    con = open_ducklake_con()
    try:
        esc_a = attach_uri.replace("'", "''")
        esc_d = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_a}' AS dl (DATA_PATH '{esc_d}', DATA_INLINING_ROW_LIMIT 0);"
        )
        con.execute("CREATE TABLE dl.items (id BIGINT, v INT);")
        con.execute("INSERT INTO dl.items SELECT i, i * 2 FROM range(1, 21) t(i);")
        s1, _ = current_snap(con, "dl")
        con.execute("ALTER TABLE dl.items ADD COLUMN s1 VARCHAR DEFAULT NULL;")
        con.execute("ALTER TABLE dl.items ADD COLUMN s2 VARCHAR DEFAULT 'NULL';")
        con.execute("INSERT INTO dl.items VALUES (21, 42, 'x', 'y');")
        s2, _ = current_snap(con, "dl")
        con.execute("DETACH dl;")
    finally:
        con.close()

    oracle = compute_ducklake_oracle(attach_uri, s1, s2, keys=["id"])
    assert oracle.counts == (1, 0, 0), (
        f"Expected (1, 0, 0) with literal 'NULL' initial_default, got {oracle}"
    )

    res = ctx.run_lakediff(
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
    if not res.skipped:
        assert extract_diff_counts(parse_json_report(res.stdout)) == oracle.counts


@REGISTRY.register(
    "T2-F7-05", 2, "F7", "Encrypted DuckLake catalog rejected with Exit 2"
)
def test_t2_f7_05_encrypted_ducklake_rejected(ctx: RunContext) -> None:
    enc_db = build_ducklake_encrypted_fixture(ctx.tmp_dir / "dl_enc")
    uri = f"ducklake:sqlite:{enc_db}"

    res = ctx.run_lakediff(
        ["diff", f"{uri}@1", f"{uri}@2", "--key", "id"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register("T2-F7-06", 2, "F7", "Encrypted Parquet (PARE) rejected with Exit 2")
def test_t2_f7_06_encrypted_parquet_pare_rejected(ctx: RunContext) -> None:
    pare = write_encrypted_parquet_pare(ctx.tmp_dir / "pare.parquet")
    plain_tbl, _ = make_pk_tables(5)
    plain = write_parquet(ctx.tmp_dir / "plain.parquet", plain_tbl)

    res = ctx.run_lakediff(
        ["diff", str(pare), str(plain), "--key", "id"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


# ---------------------------------------------------------------------------
# F8: Corrupt & Negative Robustness Boundaries (6 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T2-F8-01", 2, "F8", "Corrupt Parquet file returns Exit 2 without panic"
)
def test_t2_f8_01_corrupt_parquet(ctx: RunContext) -> None:
    bad = ctx.tmp_dir / "bad.parquet"
    bad.write_bytes(b"CORRUPT_PARQUET_BYTES_1234567890")
    good_tbl, _ = make_pk_tables(5)
    good = write_parquet(ctx.tmp_dir / "good.parquet", good_tbl)

    res = ctx.run_lakediff(
        ["diff", str(bad), str(good), "--key", "id"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register(
    "T2-F8-02",
    2,
    "F8",
    "Invalid --memory-limit (512KiB, 0, abc) returns Exit 2",
)
def test_t2_f8_02_invalid_memory_limit(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    for bad_mem in ("512KiB", "0", "abc"):
        res = ctx.run_lakediff(
            [
                "diff",
                str(lp),
                str(rp),
                "--key",
                "id",
                "--memory-limit",
                bad_mem,
            ],
            expected_exit=2,
        )
        if not res.skipped:
            assert res.stderr.strip()


@REGISTRY.register("T2-F8-03", 2, "F8", "Malformed --rename entries return Exit 2")
def test_t2_f8_03_malformed_rename(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    for bad_ren in ("no_equals", "=left", "right="):
        res = ctx.run_lakediff(
            ["diff", str(lp), str(rp), "--key", "id", "--rename", bad_ren],
            expected_exit=2,
        )
        if not res.skipped:
            assert res.stderr.strip()


@REGISTRY.register(
    "T2-F8-04",
    2,
    "F8",
    "Unknown DuckLake snapshot @999999 and missing .ducklake return Exit 2",
)
def test_t2_f8_04_unknown_ducklake_snapshot_or_missing_db(
    ctx: RunContext,
) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_unk")
    s1 = dl.snaps["inlined_insert"]

    ctx.run_lakediff(
        ["diff", dl.snap_uri(s1), dl.snap_uri(999999), "--key", "id"],
        expected_exit=2,
    )
    missing_dl = ctx.tmp_dir / "missing.ducklake"
    ctx.run_lakediff(
        [
            "diff",
            f"ducklake:{missing_dl}@1",
            f"ducklake:{missing_dl}@2",
            "--key",
            "id",
        ],
        expected_exit=2,
    )


@REGISTRY.register(
    "T2-F8-05",
    2,
    "F8",
    "Corrupt SQLite and 0-byte .ducklake catalogs return Exit 2",
)
def test_t2_f8_05_corrupt_sqlite_and_empty_ducklake(ctx: RunContext) -> None:
    bad_sq = ctx.tmp_dir / "bad.sqlite"
    bad_sq.write_bytes(b"not a sqlite file at all")
    empty_dl = ctx.tmp_dir / "empty.ducklake"
    empty_dl.write_bytes(b"")

    ctx.run_lakediff(
        [
            "diff",
            f"ducklake:sqlite:{bad_sq}@1",
            f"ducklake:sqlite:{bad_sq}@2",
            "--key",
            "id",
        ],
        expected_exit=2,
    )
    ctx.run_lakediff(
        [
            "diff",
            f"ducklake:{empty_dl}@1",
            f"ducklake:{empty_dl}@2",
            "--key",
            "id",
        ],
        expected_exit=2,
    )


@REGISTRY.register(
    "T2-F8-06",
    2,
    "F8",
    "Native DUCK-magic .ducklake catalog returns Exit 2 Unsupported pointing to SQLite/Postgres",
)
def test_t2_f8_06_native_ducklake_unsupported(ctx: RunContext) -> None:
    cat_path = build_native_ducklake_catalog(ctx.tmp_dir / "nat_unsupported")
    snap_out = ctx.tmp_dir / "nat.snap"

    cmds = [
        ["inspect", f"ducklake:{cat_path}"],
        ["diff", f"ducklake:{cat_path}@1", f"ducklake:{cat_path}@2", "--key", "id"],
        ["snapshot", f"ducklake:{cat_path}", "--key", "id", "-o", str(snap_out)],
    ]
    for args in cmds:
        res = ctx.run_lakediff(args, expected_exit=2)
        if not res.skipped:
            low = res.stderr.lower()
            assert "unsupported" in low, (
                f"Expected Unsupported diagnostic in stderr for {args!r}, got: {res.stderr!r}"
            )
            assert "sqlite" in low or "postgres" in low, (
                f"Expected SQLite/Postgres guidance in stderr for {args!r}, got: {res.stderr!r}"
            )
