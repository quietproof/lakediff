from __future__ import annotations

import decimal
import sqlite3
from pathlib import Path

import pyarrow as pa
from e2e_harness import (
    REGISTRY,
    RunContext,
    assert_lkdfsnap_header,
    assert_markdown_table,
    assert_snap_hash_only_removed,
    assert_term_output,
    build_ducklake_1_0_sqlite_fixture,
    build_ducklake_1_1_lifecycle,
    build_ducklake_parquet_delete_fixture,
    compute_ducklake_oracle,
    compute_ducklake_table_changes_oracle,
    compute_parquet_oracle,
    extract_attribution_mode,
    extract_canonicalized_float_count,
    extract_diff_counts,
    extract_outcome,
    extract_samples,
    make_pk_tables,
    parse_json_report,
    validate_sarif_2_1_0,
    write_parquet,
)

# ---------------------------------------------------------------------------
# F1: Tier 2 PK Diff Core & Spill Parity (6 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T1-F1-01", 1, "F1", "Single PK diff on Parquet files")
def test_t1_f1_01_single_pk_diff(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(100, n_added=5, n_removed=4, n_modified=6)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (5, 4, 6)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "finding"
        assert extract_diff_counts(rep) == oracle.counts


@REGISTRY.register("T1-F1-02", 1, "F1", "Composite PK diff on (tenant, id)")
def test_t1_f1_02_composite_pk_diff(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "tenant": pa.array(["t1", "t1", "t2", "t2", "t3"], type=pa.string()),
            "id": pa.array([1, 2, 1, 2, 1], type=pa.int64()),
            "amount": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "tenant": pa.array(["t1", "t1", "t2", "t3", "t3"], type=pa.string()),
            "id": pa.array([1, 2, 1, 1, 2], type=pa.int64()),
            "amount": pa.array([10, 25, 30, 50, 60], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["tenant", "id"])
    assert oracle.counts == (1, 1, 1)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "tenant,id", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "finding"
        assert extract_diff_counts(rep) == oracle.counts


@REGISTRY.register(
    "T1-F1-03",
    1,
    "F1",
    "Canonical float (-0.0/+0.0, NaN) and integer width equivalence",
)
def test_t1_f1_03_canonical_float_int(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "score": pa.array([-0.0, float("nan"), 42.5], type=pa.float64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "score": pa.array([0.0, float("nan"), 42.5], type=pa.float64()),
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
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "clean"
        assert extract_diff_counts(rep) == (0, 0, 0)
        cnt = extract_canonicalized_float_count(rep)
        assert cnt is not None and cnt >= 1

    contract_path = ctx.tmp_dir / "float_unique.toml"
    contract_path.write_text("[columns.score]\nunique = true\n", encoding="utf-8")
    res_check = ctx.run_lakediff(
        [
            "check",
            str(lp),
            "--contract",
            str(contract_path),
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_check.skipped:
        check_rep = parse_json_report(res_check.stdout)
        assert extract_outcome(check_rep) == "clean"
        check_cnt = extract_canonicalized_float_count(check_rep)
        assert check_cnt is not None and check_cnt >= 1


@REGISTRY.register(
    "T1-F1-04",
    1,
    "F1",
    "Canonical Decimal scale and Utf8/Utf8View equivalence",
)
def test_t1_f1_04_canonical_decimal_string(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "price": pa.array(
                [decimal.Decimal("12.30"), decimal.Decimal("0.00")],
                type=pa.decimal128(10, 2),
            ),
            "label": pa.array(["alpha", "beta"], type=pa.string()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "price": pa.array(
                [decimal.Decimal("12.3000"), decimal.Decimal("0.0000")],
                type=pa.decimal128(18, 4),
            ),
            "label": pa.array(["alpha", "beta"], type=pa.string_view()),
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
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "clean"
        assert extract_diff_counts(rep) == (0, 0, 0)


@REGISTRY.register(
    "T1-F1-05",
    1,
    "F1",
    "Canonical nested List, Struct (reordered), and Map (reordered K/V)",
)
def test_t1_f1_05_canonical_nested_types(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "tags": pa.array([[1, 2], [3, 4]], type=pa.list_(pa.int32())),
            "meta": pa.array(
                [{"a": "x", "b": 1}, {"a": "y", "b": 2}],
                type=pa.struct([("a", pa.string()), ("b", pa.int64())]),
            ),
            "attrs": pa.array(
                [[("k1", 10), ("k2", 20)], [("k3", 30)]],
                type=pa.map_(pa.string(), pa.int64()),
            ),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "tags": pa.array([[1, 2], [3, 99]], type=pa.list_(pa.int32())),
            "meta": pa.array(
                [{"b": 1, "a": "x"}, {"b": 2, "a": "y"}],
                type=pa.struct([("b", pa.int64()), ("a", pa.string())]),
            ),
            "attrs": pa.array(
                [[("k2", 20), ("k1", 10)], [("k3", 30)]],
                type=pa.map_(pa.string(), pa.int64()),
            ),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "finding"
        assert extract_diff_counts(rep) == oracle.counts


@REGISTRY.register(
    "T1-F1-06",
    1,
    "F1",
    "Forced 1MiB radix spill parity with 128MiB RAM path (30K rows)",
)
def test_t1_f1_06_forced_1mib_spill_parity(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(
        30_000, n_added=25, n_removed=15, n_modified=40, seed=106
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (25, 15, 40)

    res_ram = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--memory-limit",
            "128MiB",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_spill = ctx.run_lakediff(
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
    if not res_ram.skipped and not res_spill.skipped:
        c_ram = extract_diff_counts(parse_json_report(res_ram.stdout))
        c_spill = extract_diff_counts(parse_json_report(res_spill.stdout))
        assert c_ram == oracle.counts
        assert c_spill == c_ram


# ---------------------------------------------------------------------------
# F2: Diff Options, Duplicate Policy, Gating & Bounded Hydration (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T1-F2-01", 1, "F2", "Duplicate PK policy --on-dup match")
def test_t1_f2_01_on_dup_match(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 1, 2], type=pa.int64()),
            "val": pa.array(["a", "a", "z"], type=pa.string()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 1, 2], type=pa.int64()),
            "val": pa.array(["a", "b", "z"], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--on-dup",
            "match",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        findings = rep.get("findings", [])
        assert not any(
            isinstance(f, dict)
            and f.get("severity") == "warning"
            and "dup" in str(f.get("rule_id", "")).lower()
            for f in findings
        )


@REGISTRY.register("T1-F2-02", 1, "F2", "Duplicate PK policy --on-dup warn")
def test_t1_f2_02_on_dup_warn(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 1, 2], type=pa.int64()),
            "val": pa.array(["a", "a", "z"], type=pa.string()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 1, 2], type=pa.int64()),
            "val": pa.array(["a", "b", "z"], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--on-dup",
            "warn",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        findings = rep.get("findings", [])
        has_dup_warn = any(
            isinstance(f, dict) and f.get("severity") == "warning" for f in findings
        ) or ("dup" in res.stderr.lower())
        assert has_dup_warn, "Expected duplicate PK warning under --on-dup warn"


@REGISTRY.register("T1-F2-03", 1, "F2", "Integer --max-diff N gating")
def test_t1_f2_03_max_diff_integer(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.total_diffs == 5

    res_pass = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--max-diff",
            "5",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    res_fail = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--max-diff",
            "4",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_pass.skipped and not res_fail.skipped:
        assert extract_outcome(parse_json_report(res_pass.stdout)) == "clean"
        assert extract_outcome(parse_json_report(res_fail.stdout)) == "finding"


@REGISTRY.register("T1-F2-04", 1, "F2", "Percent --max-diff P% gating")
def test_t1_f2_04_max_diff_percent(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(1000, n_modified=5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 5)
    assert oracle.left_rows == 1000 and oracle.right_rows == 1000

    res_pass = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--max-diff",
            "0.5%",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    res_fail = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--max-diff",
            "0.4%",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_pass.skipped and not res_fail.skipped:
        assert extract_outcome(parse_json_report(res_pass.stdout)) == "clean"
        assert extract_outcome(parse_json_report(res_fail.stdout)) == "finding"


@REGISTRY.register(
    "T1-F2-05",
    1,
    "F2",
    "Bounded --sample N and --attribution-samples exact mode",
)
def test_t1_f2_05_bounded_sample_and_attribution(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(100, n_modified=30)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (0, 0, 30)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--sample",
            "5",
            "--attribution-samples",
            "4096",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_diff_counts(rep) == oracle.counts
        assert extract_attribution_mode(rep) == "exact"
        samples = extract_samples(rep)
        assert len(samples) <= 5


# ---------------------------------------------------------------------------
# F3: Schema Modes & Column Alignment (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T1-F3-01",
    1,
    "F3",
    "--schema-mode evolve treats missing added NULL column as unchanged",
)
def test_t1_f3_01_schema_mode_evolve(ctx: RunContext) -> None:
    l_tbl = pa.table({"id": pa.array([1, 2], type=pa.int64()), "v": pa.array([10, 20])})
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array([10, 20]),
            "note": pa.array([None, None], type=pa.string()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"], schema_mode="evolve")
    assert oracle.counts == (0, 0, 0)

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
        expected_exit=0,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "clean"
        assert extract_diff_counts(rep) == (0, 0, 0)


@REGISTRY.register(
    "T1-F3-02",
    1,
    "F3",
    "--schema-mode intersect hashes only shared columns",
)
def test_t1_f3_02_schema_mode_intersect(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "shared": pa.array(["a", "b"], type=pa.string()),
            "only_left": pa.array([100, 200], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "shared": pa.array(["a", "b"], type=pa.string()),
            "only_right": pa.array([999, 888], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"], schema_mode="intersect")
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
    "T1-F3-03",
    1,
    "F3",
    "--schema-mode strict fails on added column and passes on identical schema",
)
def test_t1_f3_03_schema_mode_strict(ctx: RunContext) -> None:
    l_tbl = pa.table({"id": pa.array([1, 2], type=pa.int64()), "v": pa.array([10, 20])})
    r_extra = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "v": pa.array([10, 20]),
            "extra": pa.array([1, 2]),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp_extra = write_parquet(ctx.tmp_dir / "right_extra.parquet", r_extra)
    rp_same = write_parquet(ctx.tmp_dir / "right_same.parquet", l_tbl)

    res_fail = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp_extra),
            "--key",
            "id",
            "--schema-mode",
            "strict",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_pass = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp_same),
            "--key",
            "id",
            "--schema-mode",
            "strict",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_fail.skipped and not res_pass.skipped:
        assert extract_outcome(parse_json_report(res_fail.stdout)) == "finding"
        assert extract_outcome(parse_json_report(res_pass.stdout)) == "clean"


@REGISTRY.register(
    "T1-F3-04",
    1,
    "F3",
    "--ignore-columns excludes volatile columns from diff",
)
def test_t1_f3_04_ignore_columns(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "val": pa.array([10, 20]),
            "updated_at": pa.array([1, 2]),
            "batch_id": pa.array(["b1", "b1"]),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "val": pa.array([10, 20]),
            "updated_at": pa.array([999, 888]),
            "batch_id": pa.array(["b2", "b2"]),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(
        lp, rp, ["id"], ignore_columns={"updated_at", "batch_id"}
    )
    assert oracle.counts == (0, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--ignore-columns",
            "updated_at,batch_id",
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
    "T1-F3-05",
    1,
    "F3",
    "--rename right=left aligns renamed column across sides",
)
def test_t1_f3_05_rename_column(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "amount": pa.array([100, 200, 300], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "amt": pa.array([100, 250, 300], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    oracle = compute_parquet_oracle(lp, rp, ["id"], renames={"amt": "amount"})
    assert oracle.counts == (0, 0, 1)

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--rename",
            "amt=amount",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "finding"
        assert extract_diff_counts(rep) == oracle.counts


# ---------------------------------------------------------------------------
# F4: Output Formats & --report File Output (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T1-F4-01", 1, "F4", "--format term renders ASCII summary")
def test_t1_f4_01_format_term(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(30, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "term"],
        expected_exit=1,
    )
    if not res.skipped:
        assert_term_output(res.stdout)
        low = res.stdout.lower()
        assert "added: 2" in low and "removed: 1" in low and "modified: 2" in low, (
            f"Term output missing expected counts: {res.stdout}"
        )


@REGISTRY.register("T1-F4-02", 1, "F4", "--format json renders valid JSON")
def test_t1_f4_02_format_json(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(30, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    oracle = compute_parquet_oracle(lp, rp, ["id"])

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert extract_outcome(rep) == "finding"
        assert extract_diff_counts(rep) == oracle.counts


@REGISTRY.register("T1-F4-03", 1, "F4", "--format markdown renders GFM Markdown table")
def test_t1_f4_03_format_markdown(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(30, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "markdown"],
        expected_exit=1,
    )
    if not res.skipped:
        assert_markdown_table(res.stdout)
        low = res.stdout.lower()
        assert (
            "| added | 2 |" in low
            and "| removed | 1 |" in low
            and "| modified | 2 |" in low
        ), f"Markdown output missing expected counts: {res.stdout}"


@REGISTRY.register("T1-F4-04", 1, "F4", "--format sarif emits valid SARIF 2.1.0")
def test_t1_f4_04_format_sarif(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(30, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "sarif"],
        expected_exit=1,
    )
    if not res.skipped:
        sarif = parse_json_report(res.stdout)
        validate_sarif_2_1_0(sarif, require_results=True)
        results = sarif["runs"][0]["results"]
        assert any(
            r.get("ruleId") == "diff.row_changes"
            and "added=2, removed=1, modified=2" in r["message"]["text"]
            for r in results
        ), f"SARIF missing diff.row_changes counts: {results}"


@REGISTRY.register(
    "T1-F4-05", 1, "F4", "--report writes JSON and SARIF reports to disk"
)
def test_t1_f4_05_report_file_output(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(30, n_added=2, n_removed=1, n_modified=2)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    oracle = compute_parquet_oracle(lp, rp, ["id"])

    sarif_path = ctx.tmp_dir / "out.sarif"
    json_path = ctx.tmp_dir / "out.json"

    res_s = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--format",
            "sarif",
            "--report",
            str(sarif_path),
        ],
        expected_exit=1,
    )
    res_j = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--format",
            "json",
            "--report",
            str(json_path),
        ],
        expected_exit=1,
    )
    if not res_s.skipped:
        validate_sarif_2_1_0(parse_json_report(sarif_path), require_results=True)
    if not res_j.skipped:
        assert extract_diff_counts(parse_json_report(json_path)) == oracle.counts


# ---------------------------------------------------------------------------
# F5: LKDFSNAP .snap Baselines (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T1-F5-01", 1, "F5", "lakediff snapshot creates valid LKDFSNAP v1 file"
)
def test_t1_f5_01_snapshot_creation(ctx: RunContext) -> None:
    l_tbl, _ = make_pk_tables(500)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    snap_path = ctx.tmp_dir / "base.snap"

    res = ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap_path)],
        expected_exit=0,
    )
    if not res.skipped:
        _ver, row_count = assert_lkdfsnap_header(snap_path)
        assert row_count == 500


@REGISTRY.register(
    "T1-F5-02",
    1,
    "F5",
    "lakediff diff --against matches live diff and DuckDB oracle",
)
def test_t1_f5_02_diff_against_parity(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(200, n_added=7, n_removed=3, n_modified=9)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap_path = ctx.tmp_dir / "base.snap"

    oracle = compute_parquet_oracle(lp, rp, ["id"])
    assert oracle.counts == (7, 3, 9)

    ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap_path)],
        expected_exit=0,
    )
    res_snap = ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap_path),
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_live = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res_snap.skipped and not res_live.skipped:
        rep_snap = parse_json_report(res_snap.stdout)
        assert extract_diff_counts(rep_snap) == oracle.counts
        assert_snap_hash_only_removed(res_snap.stdout, rep_snap, require_samples=True)
        assert extract_diff_counts(parse_json_report(res_live.stdout)) == oracle.counts


@REGISTRY.register(
    "T1-F5-03", 1, "F5", "diff --against self snapshot reports clean (0 diffs)"
)
def test_t1_f5_03_diff_against_clean(ctx: RunContext) -> None:
    l_tbl, _ = make_pk_tables(120)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    snap_path = ctx.tmp_dir / "base.snap"

    ctx.run_lakediff(
        ["snapshot", str(lp), "--key", "id", "-o", str(snap_path)],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            "--against",
            str(snap_path),
            "--key",
            "id",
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
    "T1-F5-04",
    1,
    "F5",
    "snapshot with composite key and --ignore-columns matches live diff",
)
def test_t1_f5_04_snapshot_composite_ignore(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "k1": pa.array(["a", "a", "b"], type=pa.string()),
            "k2": pa.array([1, 2, 1], type=pa.int64()),
            "val": pa.array([10, 20, 30], type=pa.int64()),
            "ts": pa.array([100, 101, 102], type=pa.int64()),
        }
    )
    r_tbl = pa.table(
        {
            "k1": pa.array(["a", "a", "b"], type=pa.string()),
            "k2": pa.array([1, 2, 1], type=pa.int64()),
            "val": pa.array([10, 99, 30], type=pa.int64()),
            "ts": pa.array([999, 999, 999], type=pa.int64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    snap_path = ctx.tmp_dir / "comp.snap"

    oracle = compute_parquet_oracle(lp, rp, ["k1", "k2"], ignore_columns={"ts"})
    assert oracle.counts == (0, 0, 1)

    ctx.run_lakediff(
        [
            "snapshot",
            str(lp),
            "--key",
            "k1,k2",
            "--ignore-columns",
            "ts",
            "-o",
            str(snap_path),
        ],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            str(rp),
            "--against",
            str(snap_path),
            "--key",
            "k1,k2",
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
    "T1-F5-05",
    1,
    "F5",
    "snapshot from DuckLake @snap diffed --against newer DuckLake @snap",
)
def test_t1_f5_05_snapshot_from_ducklake(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl")
    s2 = dl.snaps["inlined_insert"]
    s4 = dl.snaps["inlined_update"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s2, s4, keys=["id"])
    assert oracle.counts == (35, 0, 1)

    snap_path = ctx.tmp_dir / "dl_s2.snap"
    ctx.run_lakediff(
        ["snapshot", dl.snap_uri(s2), "--key", "id", "-o", str(snap_path)],
        expected_exit=0,
    )
    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s4),
            "--against",
            str(snap_path),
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
# F6: DuckLake 1.0 & 1.1 Catalogs, Time Travel & Inlining (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T1-F6-01", 1, "F6", "DuckLake 1.1 .sqlite time travel @id vs @id")
def test_t1_f6_01_ducklake_sqlite_time_travel(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_sqlite")
    s_a = dl.snaps["inlined_insert"]
    s_b = dl.snaps["parquet_insert"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (35, 0, 0)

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
    "T1-F6-02",
    1,
    "F6",
    "DuckLake 1.1 SQLite URI variants (sqlite:...#items and bare .sqlite)",
)
def test_t1_f6_02_ducklake_sqlite_uri_variants(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_sqlite_uri")
    s_a = dl.snaps["inlined_insert"]
    s_b = dl.snaps["parquet_insert"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (35, 0, 0)

    res = ctx.run_lakediff(
        [
            "diff",
            f"sqlite:{dl.catalog_path}#items@{s_a}",
            f"{dl.catalog_path}@{s_b}",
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
    "T1-F6-03",
    1,
    "F6",
    "DuckLake @timestamp vs latest (omitted @snap) time travel",
)
def test_t1_f6_03_ducklake_timestamp_and_latest(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_ts")
    sid_a = dl.snaps["inlined_insert"]
    ts_a = dl.snap_times[sid_a]
    oracle = compute_ducklake_oracle(dl.attach_uri, ts_a, None, keys=["id"])
    assert oracle.added > 0

    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(ts_a),
            dl.snap_uri(None),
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
    "T1-F6-04",
    1,
    "F6",
    "DuckLake 1.1 data inlining inserts and updates (DATA_INLINING_ROW_LIMIT 10)",
)
def test_t1_f6_04_ducklake_inlining(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_inline")
    s_a = dl.snaps["parquet_insert"]
    s_b = dl.snaps["inlined_update"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (0, 0, 1)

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
    "T1-F6-05",
    1,
    "F6",
    "DuckLake 1.0 .sqlite catalog with row_id/begin_snapshot/end_snapshot",
)
def test_t1_f6_05_ducklake_1_0_catalog(ctx: RunContext) -> None:
    dl = build_ducklake_1_0_sqlite_fixture(ctx.tmp_dir / "dl_v10")
    s_a = dl.snaps["inlined"]
    s_b = dl.snaps["updated_deleted"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (16, 0, 1)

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


# ---------------------------------------------------------------------------
# F7: DuckLake Deletes, Compaction & Schema Evolution (6 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T1-F7-01",
    1,
    "F7",
    "DuckLake Parquet delete file (format='parquet' in ducklake_delete_file)",
)
def test_t1_f7_01_ducklake_parquet_delete_file(ctx: RunContext) -> None:
    dl = build_ducklake_parquet_delete_fixture(ctx.tmp_dir / "dl_pq_del")
    s_a = dl.snaps["inserted"]
    s_b = dl.snaps["deleted"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (0, 4, 0)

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
    "T1-F7-02",
    1,
    "F7",
    "DuckLake bare Puffin deletion vector (footer_size=0)",
)
def test_t1_f7_02_ducklake_bare_puffin_dv(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_bare_dv")
    s_a = dl.snaps["pfa1_puffin"]
    s_b = dl.snaps["bare_puffin_file2"]

    sq = sqlite3.connect(f"file:{dl.catalog_path}?mode=ro", uri=True)
    try:
        added_dvs = sq.execute(
            "SELECT delete_file_id, format, footer_size "
            "FROM ducklake_delete_file "
            "WHERE begin_snapshot > ? AND begin_snapshot <= ?;",
            (s_a, s_b),
        ).fetchall()
    finally:
        sq.close()
    assert any(fmt == "puffin" and footer_sz == 0 for _, fmt, footer_sz in added_dvs), (
        f"Expected bare Puffin DV (format='puffin', footer_size=0) between {s_a} and {s_b}, got {added_dvs}"
    )

    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (0, 12, 0)
    assert (
        compute_ducklake_table_changes_oracle(dl.attach_uri, s_a, s_b) == oracle.counts
    )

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
    "T1-F7-03",
    1,
    "F7",
    "DuckLake 1.1 cumulative PFA1 Puffin DV respects ducklake-snapshot-id <= S",
)
def test_t1_f7_03_ducklake_pfa1_cumulative_dv(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_pfa1")
    s_a = dl.snaps["bare_puffin"]
    s_b = dl.snaps["pfa1_puffin"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (0, 12, 0)
    assert (
        compute_ducklake_table_changes_oracle(dl.attach_uri, s_a, s_b) == oracle.counts
    )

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
    "T1-F7-04",
    1,
    "F7",
    "DuckLake combined deletes (inlined_delete + Puffin DV on same file)",
)
def test_t1_f7_04_ducklake_combined_deletes(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_comb")
    s_a = dl.snaps["parquet_insert"]
    s_b = dl.snaps["pfa1_puffin"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.removed == 25  # 1 inlined + 12 bare + 12 pfa1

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
    "T1-F7-05",
    1,
    "F7",
    "DuckLake compaction partial_max > S filters _ducklake_internal_snapshot_id",
)
def test_t1_f7_05_ducklake_compaction_partial_max(ctx: RunContext) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_merge")
    s_a = dl.snaps["merge_batch1"]
    s_b = dl.snaps["merge_batch3"]
    oracle = compute_ducklake_oracle(dl.attach_uri, s_a, s_b, keys=["id"])
    assert oracle.counts == (24, 0, 0)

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
    "T1-F7-06",
    1,
    "F7",
    "DuckLake initial_default + RENAME + add_data_files mapping_id",
)
def test_t1_f7_06_ducklake_initial_default_and_mapping_id(
    ctx: RunContext,
) -> None:
    dl = build_ducklake_1_1_lifecycle(ctx.tmp_dir / "dl_evo")
    s_a = dl.snaps["inlined_delete"]
    s_b = dl.snaps["added_external"]
    # Note: name was renamed to item_name between s_a and s_b; pass --rename item_name=name
    oracle = compute_ducklake_oracle(
        dl.attach_uri,
        s_a,
        s_b,
        keys=["id"],
        renames={"item_name": "name"},
    )
    assert oracle.modified == 0, (
        f"Untouched pre-DDL rows should have 0 false modifications, got {oracle}"
    )
    assert oracle.added > 0

    res = ctx.run_lakediff(
        [
            "diff",
            dl.snap_uri(s_a),
            dl.snap_uri(s_b),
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


# ---------------------------------------------------------------------------
# F8: Negative & Robustness Guards (5 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register("T1-F8-01", 1, "F8", "Unknown CLI flag returns Exit 2")
def test_t1_f8_01_unknown_flag(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--no-such-flag"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register("T1-F8-02", 1, "F8", "Missing local Parquet file returns Exit 2")
def test_t1_f8_02_missing_parquet_file(ctx: RunContext) -> None:
    _, r_tbl = make_pk_tables(5)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    missing = Path(ctx.tmp_dir) / "does_not_exist.parquet"

    res = ctx.run_lakediff(
        ["diff", str(missing), str(rp), "--key", "id"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register("T1-F8-03", 1, "F8", "Missing --key on Parquet diff returns Exit 2")
def test_t1_f8_03_missing_key_on_parquet(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(["diff", str(lp), str(rp)], expected_exit=2)
    if not res.skipped:
        assert res.stderr.strip()


@REGISTRY.register("T1-F8-04", 1, "F8", "Invalid --max-diff syntax returns Exit 2")
def test_t1_f8_04_invalid_max_diff(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    for bad in ("abc", "-1", "101%"):
        res = ctx.run_lakediff(
            ["diff", str(lp), str(rp), "--key", "id", "--max-diff", bad],
            expected_exit=2,
        )
        if not res.skipped:
            assert res.stderr.strip()


@REGISTRY.register("T1-F8-05", 1, "F8", "Non-existent --key column returns Exit 2")
def test_t1_f8_05_nonexistent_key_column(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(5)
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "missing_col"], expected_exit=2
    )
    if not res.skipped:
        assert res.stderr.strip()


# ---------------------------------------------------------------------------
# F9: v0.4 Agent Gate, Shapley, ODCS v3.2, Init & MCP (4 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T1-F9-01",
    1,
    "F9",
    "v0.4 --select, --expect, --shapley, and --format agent-brief (<= 4096B)",
)
def test_t1_f9_01_v04_select_expect_shapley_agent_brief(ctx: RunContext) -> None:
    l_base, r_base = make_pk_tables(40, n_added=2, n_removed=1, n_modified=4)
    l_tbl = l_base.append_column(
        "other_col", pa.array(list(range(l_base.num_rows)), type=pa.int64())
    )
    r_tbl = r_base.append_column(
        "other_col",
        pa.array([10_000 + i for i in range(r_base.num_rows)], type=pa.int64()),
    )
    lp = write_parquet(ctx.tmp_dir / "left.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right.parquet", r_tbl)
    expect_path = ctx.tmp_dir / "expect.toml"
    expect_path.write_text("max_removed_pct = 0.0\n", encoding="utf-8")

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--select",
            "id,val,tag",
            "--expect",
            str(expect_path),
            "--shapley",
            "--format",
            "agent-brief",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        assert len(res.stdout.encode("utf-8")) <= 4096
        brief = parse_json_report(res.stdout)
        assert brief["verdict"] == "fail"
        assert brief["expect_failures"]

    res_json = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--select",
            "id,val,tag",
            "--expect",
            str(expect_path),
            "--shapley",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res_json.skipped:
        rep = parse_json_report(res_json.stdout)
        assert rep.get("shapley_attributions"), (
            "expected non-empty --shapley attributions"
        )
        assert "other_col" not in rep["schema_diff"]["shared_columns"]
        assert (rep["added"], rep["removed"], rep["modified"]) == (2, 1, 4), (
            f"--select failed to exclude other_col changes: {(rep['added'], rep['removed'], rep['modified'])}"
        )


@REGISTRY.register("T1-F9-02", 1, "F9", "v0.4 lakediff init generates valid suite.toml")
def test_t1_f9_02_v04_init_and_suite(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_added=1, n_removed=0, n_modified=2)
    l_dir = ctx.tmp_dir / "v1"
    r_dir = ctx.tmp_dir / "v2"
    l_dir.mkdir()
    r_dir.mkdir()
    write_parquet(l_dir / "orders.parquet", l_tbl)
    write_parquet(r_dir / "orders.parquet", r_tbl)

    suite_path = ctx.tmp_dir / "suite.toml"
    res_init = ctx.run_lakediff(
        ["init", str(r_dir), "-o", str(suite_path), "--format", "json"],
        expected_exit=0,
    )
    if not res_init.skipped:
        assert suite_path.exists()
        init_rep = parse_json_report(res_init.stdout)
        assert init_rep["tables"][0]["key_columns"] == ["id"]
        res_suite_json = ctx.run_lakediff(
            [
                "suite",
                str(l_dir),
                str(r_dir),
                "--config",
                str(suite_path),
                "--format",
                "json",
            ],
            expected_exit=1,
        )
        if not res_suite_json.skipped:
            srep = parse_json_report(res_suite_json.stdout)
            assert srep["tables"][0]["status"] == "finding"
            assert srep["tables"][0]["added"] == 1
            assert srep["tables"][0]["modified"] == 2
        res_suite = ctx.run_lakediff(
            [
                "suite",
                str(l_dir),
                str(r_dir),
                "--config",
                str(suite_path),
                "--format",
                "agent-brief",
            ],
            expected_exit=1,
        )
        if not res_suite.skipped:
            brief = parse_json_report(res_suite.stdout)
            assert brief["command"] == "suite"
            assert brief["verdict"] == "fail"


@REGISTRY.register(
    "T1-F9-03", 1, "F9", "v0.4 ODCS v3.2 YAML contract check and --strict escalation"
)
def test_t1_f9_03_v04_odcs_yaml(ctx: RunContext) -> None:
    tbl, _ = make_pk_tables(30)
    pp = write_parquet(ctx.tmp_dir / "orders.parquet", tbl)
    odcs_path = ctx.tmp_dir / "contract.odcs.yaml"
    odcs_path.write_text(
        """apiVersion: v3.2.0
kind: DataContract
schema:
  - name: orders
    properties:
      - name: id
        required: true
        unique: true
      - name: tag
        quality:
          - metric: nullValues
            unit: percent
            mustBe: 50
    quality:
      - metric: rowCount
        mustBeGreaterThanOrEqual: 10
      - metric: customSqlCheck
        query: "SELECT 1"
""",
        encoding="utf-8",
    )

    res_ok = ctx.run_lakediff(
        [
            "check",
            str(pp),
            "--contract",
            str(odcs_path),
            "--object",
            "orders",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    bad_tbl = pa.table(
        {
            "id": pa.array([1, 1] + list(range(3, 15)), type=pa.int64()),
            "val": pa.array([10] * 14, type=pa.int64()),
            "tag": pa.array(["x"] * 14, type=pa.string()),
        }
    )
    bp = write_parquet(ctx.tmp_dir / "orders_bad.parquet", bad_tbl)
    res_bad = ctx.run_lakediff(
        [
            "check",
            str(bp),
            "--contract",
            str(odcs_path),
            "--object",
            "orders",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    res_strict = ctx.run_lakediff(
        [
            "check",
            str(pp),
            "--contract",
            str(odcs_path),
            "--object",
            "orders",
            "--strict",
        ],
        expected_exit=2,
    )
    if not res_ok.skipped and not res_bad.skipped and not res_strict.skipped:
        rep_ok = parse_json_report(res_ok.stdout)
        assert rep_ok["outcome"] == "clean"
        ok_rules = {r["rule_id"]: r["passed"] for r in rep_ok["rules"]}
        assert ok_rules.get("contract.unique") is True
        assert ok_rules.get("contract.not_null") is True
        assert ok_rules.get("contract.row_count_min") is True
        rep_bad = parse_json_report(res_bad.stdout)
        assert rep_bad["outcome"] == "finding"
        assert any(
            r["rule_id"] == "contract.unique" and r["passed"] is False
            for r in rep_bad["rules"]
        ), f"Expected ODCS unique rule failure: {rep_bad['rules']}"
        assert (
            "odcs" in res_strict.stdout.lower() or "odcs" in res_strict.stderr.lower()
        )


@REGISTRY.register(
    "T1-F9-04",
    1,
    "F9",
    "v0.4 lakediff mcp dual-era, security bounds, and 20-call flat RSS",
)
def test_t1_f9_04_v04_mcp_20_calls(ctx: RunContext) -> None:
    import json as _json
    import os as _os
    import re as _re
    import resource as _resource
    import subprocess as _sp
    import sys as _sys
    import tempfile as _tf

    if ctx.dry_run or ctx.lakediff_bin is None:
        return

    tbl, _ = make_pk_tables(25)
    pp = write_parquet(ctx.tmp_dir / "items.parquet", tbl)
    outside_fd, outside_name = _tf.mkstemp(suffix=".parquet")
    _os.close(outside_fd)
    outside_path = Path(outside_name)
    symlink_escape = ctx.tmp_dir / "escape.parquet"
    try:
        outside_path.write_bytes(pp.read_bytes())
        symlink_escape.symlink_to(outside_path)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "ping",
                "params": {
                    "_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01"}
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25"},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "lakediff_inspect",
                    "arguments": {"uri": "s3://bucket/a.parquet"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "lakediff_inspect",
                    "arguments": {"uri": str(ctx.tmp_dir / ".." / outside_path.name)},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "lakediff_inspect",
                    "arguments": {"uri": str(symlink_escape)},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "lakediff_diff",
                    "arguments": {
                        "left_uri": str(pp),
                        "right_uri": str(pp),
                        "key": ["id"],
                    },
                },
            },
        ]
        for idx in range(8, 28):
            requests.append(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": "2026-07-28"
                        },
                        "name": "lakediff_inspect",
                        "arguments": {"uri": str(pp)},
                    },
                }
            )

        payload = "\n".join(_json.dumps(r) for r in requests) + "\n"
        base_cmd = [
            str(ctx.lakediff_bin),
            "mcp",
            "--allow-root",
            str(ctx.tmp_dir),
            "--memory-limit",
            "128MiB",
        ]
        rss_bytes: int | None = None
        if _sys.platform == "darwin" and Path("/usr/bin/time").is_file():
            proc = _sp.run(
                ["/usr/bin/time", "-l", *base_cmd],
                input=payload,
                text=True,
                capture_output=True,
                check=True,
            )
            m = _re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
            assert m is not None, f"missing macOS RSS output: {proc.stderr}"
            rss_bytes = int(m.group(1))
        elif Path("/usr/bin/time").is_file():
            proc = _sp.run(
                ["/usr/bin/time", "-v", *base_cmd],
                input=payload,
                text=True,
                capture_output=True,
                check=True,
            )
            m = _re.search(
                r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr
            )
            if m is not None:
                rss_bytes = int(m.group(1)) * 1024
        else:
            proc = _sp.run(
                base_cmd,
                input=payload,
                text=True,
                capture_output=True,
                check=True,
            )

        if rss_bytes is None:
            ru_max = _resource.getrusage(_resource.RUSAGE_CHILDREN).ru_maxrss
            rss_bytes = int(ru_max if _sys.platform == "darwin" else ru_max * 1024)
        assert rss_bytes < 128 * 1024 * 1024, f"RSS exceeded 128MiB: {rss_bytes}"

        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == len(requests)
        responses = [_json.loads(ln) for ln in lines]
        assert "2026-07-28" in responses[0]["result"]["protocolVersions"]
        assert responses[1]["error"]["code"] == -32022
        assert responses[2]["result"]["protocolVersion"] == "2025-11-25"
        assert responses[3]["result"]["isError"] is True
        assert responses[4]["result"]["isError"] is True
        assert responses[5]["result"]["isError"] is True
        assert responses[6]["result"]["isError"] is False
        for resp in responses[7:]:
            assert resp["result"]["isError"] is False
    finally:
        symlink_escape.unlink(missing_ok=True)
        outside_path.unlink(missing_ok=True)
        brief = _json.loads(resp["result"]["content"][0]["text"])
        assert brief["command"] == "inspect"


# ---------------------------------------------------------------------------
# F10: v0.5 Keyless IBLT, Vector/Stitching Drift, Triage Pack & Page-Skip (3 tests)
# ---------------------------------------------------------------------------


@REGISTRY.register(
    "T1-F10-01",
    1,
    "F10",
    "v0.5 --keyless multiset diff uses IBLT fast path and overflow fallback",
)
def test_t1_f10_01_v05_keyless_iblt_and_fallback(ctx: RunContext) -> None:
    l_tbl, r_tbl = make_pk_tables(50, n_added=3, n_removed=2, n_modified=0, n_dups=2)
    lp = write_parquet(ctx.tmp_dir / "left_small.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "right_small.parquet", r_tbl)

    res_iblt = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--keyless", "--format", "json"],
        expected_exit=1,
    )
    if not res_iblt.skipped:
        rep = parse_json_report(res_iblt.stdout)
        assert rep["keyless"] is True
        assert rep["iblt_fast_path"] is True
        assert rep["added"] == 3
        assert rep["removed"] == 2
        assert rep["duplicate_pk_count"] == 0

    # Overflow fallback (> IBLT_D_MAX=1520 differences).
    l_big, r_big = make_pk_tables(2000, n_added=1600, n_removed=0, n_modified=0)
    lp_big = write_parquet(ctx.tmp_dir / "left_big.parquet", l_big)
    rp_big = write_parquet(ctx.tmp_dir / "right_big.parquet", r_big)

    res_fb = ctx.run_lakediff(
        ["diff", str(lp_big), str(rp_big), "--keyless", "--format", "json"],
        expected_exit=1,
    )
    if not res_fb.skipped:
        rep_fb = parse_json_report(res_fb.stdout)
        assert rep_fb["keyless"] is True
        assert rep_fb["iblt_fast_path"] is False
        assert rep_fb["added"] == 1600
        assert rep_fb["removed"] == 0

    # Asymmetric duplicate multiset multiplicity check (id=1: 2 left vs 1 right; id=2: 1 left vs 3 right)
    asym_l = pa.table(
        {
            "id": pa.array([1, 1, 2], type=pa.int64()),
            "val": pa.array([10, 10, 20], type=pa.int64()),
        }
    )
    asym_r = pa.table(
        {
            "id": pa.array([1, 2, 2, 2], type=pa.int64()),
            "val": pa.array([10, 20, 20, 20], type=pa.int64()),
        }
    )
    lp_asym = write_parquet(ctx.tmp_dir / "asym_left.parquet", asym_l)
    rp_asym = write_parquet(ctx.tmp_dir / "asym_right.parquet", asym_r)
    res_asym = ctx.run_lakediff(
        ["diff", str(lp_asym), str(rp_asym), "--keyless", "--format", "json"],
        expected_exit=1,
    )
    if not res_asym.skipped:
        rep_asym = parse_json_report(res_asym.stdout)
        assert (rep_asym["added"], rep_asym["removed"], rep_asym["modified"]) == (
            2,
            1,
            0,
        ), f"Asymmetric keyless counts mismatch: {rep_asym}"


@REGISTRY.register(
    "T1-F10-02",
    1,
    "F10",
    "v0.5 --vector-col (f16le & FixedSizeList), --min-cosine, --norm-tol & --write-triage-pack",
)
def test_t1_f10_02_v05_vector_diff_and_triage_pack(ctx: RunContext) -> None:
    import struct

    l_vecs = [
        struct.pack("<4e", 1.0, 0.0, 0.0, 0.0),
        struct.pack("<4e", 0.0, 1.0, 0.0, 0.0),
    ]
    # Row 1: scaled 2x (cosine=1.0, norm_rel_delta=1.0 > 0.05 -> norm violation!).
    # Row 2: orthogonal (cosine=0.0 < 0.9 -> cosine violation!).
    r_vecs = [
        struct.pack("<4e", 2.0, 0.0, 0.0, 0.0),
        struct.pack("<4e", 0.0, 0.0, 1.0, 0.0),
    ]

    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "cat": pa.array(["a", "b"], type=pa.string()),
            "vec_bin": pa.array(l_vecs, type=pa.binary()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "cat": pa.array(["a", "b"], type=pa.string()),
            "vec_bin": pa.array(r_vecs, type=pa.binary()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "vec_l.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "vec_r.parquet", r_tbl)
    triage_jsonl = ctx.tmp_dir / "triage.jsonl"

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--vector-col",
            "vec_bin:f16le",
            "--min-cosine",
            "0.9",
            "--norm-tol",
            "0.05",
            "--write-triage-pack",
            str(triage_jsonl),
            "--triage-limit",
            "10",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert rep["within_tolerance_rows"] == 0, f"rep={rep}"
        assert len(rep["vector_diff"]) == 1, f"rep={rep}"
        assert rep["vector_diff"][0]["drifted_pairs"] == 2, f"rep={rep}"
        assert rep["vector_diff"][0]["within_tolerance_pairs"] == 0, f"rep={rep}"
        assert rep["vector_diff"][0]["max_norm_rel_delta"] >= 0.5, f"rep={rep}"
        assert rep["vector_diff"][0]["max_cosine_distance"] >= 0.99, f"rep={rep}"
        assert rep["triage_pack_rows"] >= 1, f"rep={rep}"
        assert triage_jsonl.exists()


@REGISTRY.register(
    "T1-F10-03",
    1,
    "F10",
    "v0.5 byte-exact page-skip matches full scan across --on-dup modes",
)
def test_t1_f10_03_v05_page_skip_equivalence(ctx: RunContext) -> None:
    import pyarrow.parquet as pq

    n_rows = 1000
    l_tbl = pa.table(
        {
            "id": pa.array(list(range(n_rows)), type=pa.int64()),
            "val": pa.array([f"v_{i:06d}" for i in range(n_rows)], type=pa.string()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array(list(range(n_rows)), type=pa.int64()),
            "val": pa.array(
                ["CHANGED" if i == n_rows - 1 else f"v_{i:06d}" for i in range(n_rows)],
                type=pa.string(),
            ),
        }
    )
    lp = ctx.tmp_dir / "left_p.parquet"
    rp = ctx.tmp_dir / "right_p.parquet"
    pq.write_table(
        l_tbl,
        lp,
        write_page_index=True,
        data_page_size=256,
        write_batch_size=100,
        use_dictionary=False,
    )
    pq.write_table(
        r_tbl,
        rp,
        write_page_index=True,
        data_page_size=256,
        write_batch_size=100,
        use_dictionary=False,
    )

    for policy in ("error", "warn", "match"):
        res = ctx.run_lakediff(
            [
                "diff",
                str(lp),
                str(rp),
                "--key",
                "id",
                "--on-dup",
                policy,
                "--format",
                "json",
            ],
            expected_exit=1,
        )
        res_full = ctx.run_lakediff(
            [
                "diff",
                str(lp),
                str(rp),
                "--key",
                "id",
                "--on-dup",
                policy,
                "--no-content-prune",
                "--format",
                "json",
            ],
            expected_exit=1,
        )
        if not res.skipped and not res_full.skipped:
            rep = parse_json_report(res.stdout)
            rep_full = parse_json_report(res_full.stdout)
            assert rep["added"] == 0
            assert rep["removed"] == 0
            assert rep["modified"] == 1
            assert rep["page_skip"] is not None
            assert rep["page_skip"]["rows_skipped"] > 0
            assert (rep["added"], rep["removed"], rep["modified"]) == (
                rep_full["added"],
                rep_full["removed"],
                rep_full["modified"],
            )

    # Duplicate PK interaction with page skipping across --on-dup policies
    dup_ids = [0, *list(range(n_rows))]
    dup_vals = ["v_000000", *[f"v_{i:06d}" for i in range(n_rows)]]
    r_dup_vals = [
        "v_000000",
        *["CHANGED" if i == n_rows - 1 else f"v_{i:06d}" for i in range(n_rows)],
    ]
    lp_dup = ctx.tmp_dir / "left_dup_p.parquet"
    rp_dup = ctx.tmp_dir / "right_dup_p.parquet"
    for p, vals in ((lp_dup, dup_vals), (rp_dup, r_dup_vals)):
        pq.write_table(
            pa.table(
                {
                    "id": pa.array(dup_ids, type=pa.int64()),
                    "val": pa.array(vals, type=pa.string()),
                }
            ),
            p,
            write_page_index=True,
            data_page_size=256,
            write_batch_size=100,
            use_dictionary=False,
        )
    for policy, exp_rc in (("error", 2), ("warn", 1), ("match", 1)):
        res_dp = ctx.run_lakediff(
            [
                "diff",
                str(lp_dup),
                str(rp_dup),
                "--key",
                "id",
                "--on-dup",
                policy,
                "--format",
                "json",
            ],
            expected_exit=exp_rc,
        )
        res_dp_full = ctx.run_lakediff(
            [
                "diff",
                str(lp_dup),
                str(rp_dup),
                "--key",
                "id",
                "--on-dup",
                policy,
                "--no-content-prune",
                "--format",
                "json",
            ],
            expected_exit=exp_rc,
        )
        if exp_rc == 1 and not res_dp.skipped and not res_dp_full.skipped:
            r1 = parse_json_report(res_dp.stdout)
            r2 = parse_json_report(res_dp_full.stdout)
            assert (r1["added"], r1["removed"], r1["modified"]) == (
                r2["added"],
                r2["removed"],
                r2["modified"],
            )


@REGISTRY.register(
    "T1-F10-04",
    1,
    "F10",
    "v0.4 import-odcs round-trip to lakediff check pass and fail",
)
def test_t1_f10_04_import_odcs_roundtrip(ctx: RunContext) -> None:
    odcs_yaml = ctx.tmp_dir / "contract.odcs.yaml"
    odcs_yaml.write_text(
        """apiVersion: v3.0.2
kind: DataContract
id: orders-odcs
schema:
  - name: orders
    properties:
      - name: id
        logicalType: integer
        primaryKey: true
        required: true
      - name: amount
        logicalType: number
        required: true
        logicalTypeOptions:
          minimum: 0
""",
        encoding="utf-8",
    )
    toml_path = ctx.tmp_dir / "contract.toml"
    res_imp = ctx.run_lakediff(
        ["import-odcs", str(odcs_yaml), "-o", str(toml_path)],
        expected_exit=0,
    )
    if not res_imp.skipped:
        assert toml_path.exists()

    ok_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "amount": pa.array([10.0, 25.0], type=pa.float64()),
        }
    )
    bad_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "amount": pa.array([10.0, -5.0], type=pa.float64()),
        }
    )
    ok_pq = write_parquet(ctx.tmp_dir / "odcs_ok.parquet", ok_tbl)
    bad_pq = write_parquet(ctx.tmp_dir / "odcs_bad.parquet", bad_tbl)

    res_ok = ctx.run_lakediff(
        ["check", str(ok_pq), "--contract", str(toml_path), "--format", "json"],
        expected_exit=0,
    )
    res_bad = ctx.run_lakediff(
        ["check", str(bad_pq), "--contract", str(toml_path), "--format", "json"],
        expected_exit=1,
    )
    if not res_ok.skipped and not res_bad.skipped:
        assert extract_outcome(parse_json_report(res_ok.stdout)) == "clean"
        assert extract_outcome(parse_json_report(res_bad.stdout)) == "finding"


@REGISTRY.register(
    "T1-F10-05",
    1,
    "F10",
    "v0.5 SW2 vector drift and cross-modal stitching profile",
)
def test_t1_f10_05_sw2_and_stitching_drift(ctx: RunContext) -> None:
    import struct

    n = 60
    cats_l = ["a" if i < 30 else "b" for i in range(n)]
    vecs_l = [
        struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)
        if c == "a"
        else struct.pack("<4f", 0.0, 1.0, 0.0, 0.0)
        for c in cats_l
    ]
    # Permute stitching and shift embeddings on right side.
    vecs_r = [
        struct.pack("<4f", 0.0, 0.0, 5.0, 0.0)
        if c == "a"
        else struct.pack("<4f", 5.0, 0.0, 0.0, 0.0)
        for c in cats_l
    ]

    l_tbl = pa.table(
        {
            "id": pa.array(list(range(n)), type=pa.int64()),
            "cat": pa.array(cats_l, type=pa.string()),
            "emb": pa.array(vecs_l, type=pa.binary()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array(list(range(n)), type=pa.int64()),
            "cat": pa.array(cats_l, type=pa.string()),
            "emb": pa.array(vecs_r, type=pa.binary()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "sw2_l.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "sw2_r.parquet", r_tbl)
    prof_path = ctx.tmp_dir / "baseline_profile.json"

    res_save = ctx.run_lakediff(
        [
            "check",
            str(lp),
            "--vector-col",
            "emb:f32le",
            "--save-profile",
            str(prof_path),
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    res_check = ctx.run_lakediff(
        [
            "check",
            str(rp),
            "--vector-col",
            "emb:f32le",
            "--baseline",
            str(prof_path),
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res_save.skipped and not res_check.skipped:
        rep = parse_json_report(res_check.stdout)
        assert rep.get("outcome") == "clean"
        vec_drifts = rep.get("vector_drift", [])
        assert len(vec_drifts) == 1, f"rep={rep}"
        sw2 = vec_drifts[0]["sw2"]
        assert sw2["metric_name"] == "sw2_64_rademacher"
        assert sw2["lower_bound"] <= sw2["estimate"] <= sw2["upper_bound"]
        assert sw2["estimate"] > 0.1
        stitch = rep.get("stitching_drift", [])
        assert len(stitch) >= 1 and stitch[0]["cjsd_bits"] > 0.5


@REGISTRY.register(
    "T1-F10-06",
    1,
    "F10",
    "v0.5 canonical Parquet VARIANT unshredded vs shredded and Int vs Decimal",
)
def test_t1_f10_06_variant_canonical_diff(ctx: RunContext) -> None:
    # Empty metadata dict: version=1, dict_size=0, offset0=0
    empty_meta = b"\x01\x00\x00"
    # Metadata dict ["a", "b"]: version=1, size=2, offsets=[0,1,2], bytes="ab"
    ab_meta = b"\x01\x02\x00\x01\x02ab"
    # Object {"a": Int8(1), "b": ShortString("hi")}
    obj_ab = bytes([0x02, 2, 0, 1, 0, 2, 5, 3 << 2, 1, (2 << 2) | 1]) + b"hi"
    # Object {"b": ShortString("hi"), "a": Decimal4(100, scale=2)}
    import struct

    dec_1_00 = bytes([8 << 2, 2]) + struct.pack("<i", 100)
    obj_ba = bytes([0x02, 2, 1, 0, 0, 3, 9, (2 << 2) | 1]) + b"hi" + dec_1_00
    # Mutated object {"a": Int8(2), "b": ShortString("hi")}
    obj_mut = bytes([0x02, 2, 0, 1, 0, 2, 5, 3 << 2, 2, (2 << 2) | 1]) + b"hi"

    var_field = pa.field(
        "doc",
        pa.struct(
            [
                pa.field("metadata", pa.binary(), False),
                pa.field("value", pa.binary(), True),
            ]
        ),
        nullable=True,
        metadata={b"ARROW:extension:name": b"arrow.parquet.variant"},
    )
    shred_field = pa.field(
        "doc",
        pa.struct(
            [
                pa.field("metadata", pa.binary(), False),
                pa.field("value", pa.binary(), True),
                pa.field("typed_value", pa.int64(), True),
            ]
        ),
        nullable=True,
        metadata={b"ARROW:extension:name": b"arrow.parquet.variant"},
    )

    l_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "doc": pa.StructArray.from_arrays(
                [
                    pa.array([ab_meta, empty_meta], type=pa.binary()),
                    pa.array([obj_ab, bytes([3 << 2, 7])], type=pa.binary()),
                ],
                fields=list(var_field.type),
            ),
        },
        schema=pa.schema([pa.field("id", pa.int64(), False), var_field]),
    )
    r_eq_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "doc": pa.StructArray.from_arrays(
                [
                    pa.array([ab_meta, empty_meta], type=pa.binary()),
                    pa.array([obj_ba, None], type=pa.binary()),
                    pa.array([None, 7], type=pa.int64()),
                ],
                fields=list(shred_field.type),
            ),
        },
        schema=pa.schema([pa.field("id", pa.int64(), False), shred_field]),
    )
    r_mut_tbl = pa.table(
        {
            "id": pa.array([1, 2], type=pa.int64()),
            "doc": pa.StructArray.from_arrays(
                [
                    pa.array([ab_meta, empty_meta], type=pa.binary()),
                    pa.array([obj_mut, None], type=pa.binary()),
                    pa.array([None, 7], type=pa.int64()),
                ],
                fields=list(shred_field.type),
            ),
        },
        schema=pa.schema([pa.field("id", pa.int64(), False), shred_field]),
    )
    lp = write_parquet(ctx.tmp_dir / "var_l.parquet", l_tbl)
    rp_eq = write_parquet(ctx.tmp_dir / "var_r_eq.parquet", r_eq_tbl)
    rp_mut = write_parquet(ctx.tmp_dir / "var_r_mut.parquet", r_mut_tbl)

    res_eq = ctx.run_lakediff(
        ["diff", str(lp), str(rp_eq), "--key", "id", "--format", "json"],
        expected_exit=0,
    )
    res_mut = ctx.run_lakediff(
        ["diff", str(lp), str(rp_mut), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res_eq.skipped and not res_mut.skipped:
        assert extract_outcome(parse_json_report(res_eq.stdout)) == "clean"
        assert extract_diff_counts(parse_json_report(res_mut.stdout)) == (0, 0, 1)


@REGISTRY.register(
    "T1-F10-07",
    1,
    "F10",
    "v0.5 Parquet triage pack export with ValToNull and canonical _pk_hash",
)
def test_t1_f10_07_parquet_triage_pack(ctx: RunContext) -> None:
    import pyarrow.parquet as pq

    l_tbl = pa.table(
        {
            "id": pa.array([10, 20], type=pa.int64()),
            "score": pa.array([1.5, 9.0], type=pa.float64()),
        }
    )
    r_tbl = pa.table(
        {
            "id": pa.array([10, 20], type=pa.int64()),
            "score": pa.array([None, 15.0], type=pa.float64()),
        }
    )
    lp = write_parquet(ctx.tmp_dir / "tr_l.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "tr_r.parquet", r_tbl)
    triage_pq = ctx.tmp_dir / "triage.parquet"

    res = ctx.run_lakediff(
        [
            "diff",
            str(lp),
            str(rp),
            "--key",
            "id",
            "--write-triage-pack",
            str(triage_pq),
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        assert rep["triage_pack_rows"] == 2
        t = pq.read_table(triage_pq)
        reasons = set(t["_triage_reason"].to_pylist())
        assert "val_to_null" in reasons
        assert "max_numeric_delta" in reasons


@REGISTRY.register(
    "T1-F10-08",
    1,
    "F10",
    "v0.4 transition_matrix and Tier-0 key_value_metadata diff",
)
def test_t1_f10_08_transition_matrix_and_kv_metadata(ctx: RunContext) -> None:
    l_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "status": pa.array(["pending", "pending", "active"], type=pa.string()),
        },
        schema=pa.schema(
            [pa.field("id", pa.int64(), False), pa.field("status", pa.string(), False)],
            metadata={b"owner": b"data-eng", b"version": b"1"},
        ),
    )
    r_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "status": pa.array(["paid", "paid", "active"], type=pa.string()),
        },
        schema=pa.schema(
            [pa.field("id", pa.int64(), False), pa.field("status", pa.string(), False)],
            metadata={b"owner": b"platform", b"version": b"1"},
        ),
    )
    lp = write_parquet(ctx.tmp_dir / "tm_l.parquet", l_tbl)
    rp = write_parquet(ctx.tmp_dir / "tm_r.parquet", r_tbl)

    res = ctx.run_lakediff(
        ["diff", str(lp), str(rp), "--key", "id", "--format", "json"],
        expected_exit=1,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        tm = rep.get("transition_matrix", [])
        assert len(tm) == 1 and tm[0]["column"] == "status"
        assert tm[0]["pairs"][0]["from_val"] == "pending"
        assert tm[0]["pairs"][0]["to_val"] == "paid"
        assert tm[0]["pairs"][0]["count"] == 2
        kv = rep.get("metadata_diff", [])
        assert any(
            item["key"] == "owner"
            and item["left_values"] == ["data-eng"]
            and item["right_values"] == ["platform"]
            for item in kv
        ), f"kv={kv}"
