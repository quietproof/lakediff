"""Tier 5: lakediff v0.7.0 capabilities (opaque-box, DuckDB/pyarrow oracles)."""

from __future__ import annotations

import decimal
import json
import os
import random
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from e2e_harness import (
    REGISTRY,
    RunContext,
    parse_json_report,
    write_parquet,
)

BIG = 9_007_199_254_740_993  # 2^53 + 1: not representable as f64
DEC_TYPE = pa.decimal128(38, 18)


def _dec(s: str) -> decimal.Decimal:
    return decimal.Decimal(s)


def _rule(rules: list[dict[str, Any]], rule_id: str) -> dict[str, Any]:
    for r in rules:
        if r["rule_id"] == rule_id:
            return r
    raise AssertionError(f"rule {rule_id} not found in {[r['rule_id'] for r in rules]}")


def _keyed_pair(tmp: Path) -> tuple[Path, Path, dict[str, set[tuple[Any, ...]]]]:
    """Composite (Int64 > 2^53, Decimal128(38,18)) key pair with known dirty keys."""
    left_ids = [BIG + i for i in range(10)]
    left_decs = [_dec(f"1.00000000000000000{i}") for i in range(10)]
    left_vals = [f"v{i}" for i in range(10)]
    left_amt = [float(i) for i in range(10)]
    right_ids = list(left_ids)
    right_decs = list(left_decs)
    right_vals = list(left_vals)
    right_amt = list(left_amt)
    # removed: index 0 ; modified: 1 (val), 2 (amt), 3 (val+amt) ; added: two new keys
    for arr in (right_ids, right_decs, right_vals, right_amt):
        del arr[0]
    right_vals[0] = "changed"  # original index 1
    right_amt[1] = 99.5  # original index 2
    right_vals[2] = "changed"  # original index 3
    right_amt[2] = -1.0
    right_ids += [BIG + 100, BIG + 101]
    right_decs += [_dec("2.000000000000000001"), _dec("2.000000000000000002")]
    right_vals += ["new1", "new2"]
    right_amt += [1.0, 2.0]

    def tbl(
        ids: list[int], decs: list[decimal.Decimal], vals: list[str], amt: list[float]
    ) -> pa.Table:
        return pa.table(
            {
                "id": pa.array(ids, pa.int64()),
                "d": pa.array(decs, DEC_TYPE),
                "val": pa.array(vals, pa.string()),
                "amt": pa.array(amt, pa.float64()),
            }
        )

    left = write_parquet(
        tmp / "left.parquet", tbl(left_ids, left_decs, left_vals, left_amt)
    )
    right = write_parquet(
        tmp / "right.parquet", tbl(right_ids, right_decs, right_vals, right_amt)
    )
    expected = {
        "removed": {(left_ids[0], left_decs[0])},
        "added": {
            (BIG + 100, _dec("2.000000000000000001")),
            (BIG + 101, _dec("2.000000000000000002")),
        },
        "modified": {(left_ids[i], left_decs[i]) for i in (1, 2, 3)},
    }
    return left, right, expected


def _duckdb_dirty_keys(
    left: Path, right: Path, keys: list[str], values: list[str]
) -> dict[str, set[tuple[Any, ...]]]:
    """Independent DuckDB oracle of added/removed/modified key tuples."""
    con = duckdb.connect(":memory:")
    try:
        on = " AND ".join(f"l.{k} = r.{k}" for k in keys)
        lk = ", ".join(f"l.{k}" for k in keys)
        rk = ", ".join(f"r.{k}" for k in keys)
        differs = " OR ".join(f"l.{v} IS DISTINCT FROM r.{v}" for v in values)
        lsrc = f"read_parquet('{left}')"
        rsrc = f"read_parquet('{right}')"
        added = con.execute(
            f"SELECT {rk} FROM {rsrc} r ANTI JOIN {lsrc} l ON {on}"
        ).fetchall()
        removed = con.execute(
            f"SELECT {lk} FROM {lsrc} l ANTI JOIN {rsrc} r ON {on}"
        ).fetchall()
        modified = con.execute(
            f"SELECT {rk} FROM {lsrc} l JOIN {rsrc} r ON {on} WHERE {differs}"
        ).fetchall()
    finally:
        con.close()
    return {
        "added": {tuple(r) for r in added},
        "removed": {tuple(r) for r in removed},
        "modified": {tuple(r) for r in modified},
    }


@REGISTRY.register(
    "T5-01",
    5,
    "DirtyKeys",
    "diff --write-dirty-keys .parquet: exact Int64>2^53 + Decimal128(38,18) keys, kinds, changed_columns",
)
def test_t5_01_dirty_keys_parquet(ctx: RunContext) -> None:
    left, right, expected = _keyed_pair(ctx.tmp_dir)
    oracle = _duckdb_dirty_keys(left, right, ["id", "d"], ["val", "amt"])
    assert oracle == expected, f"oracle self-check failed: {oracle}"
    out = ctx.tmp_dir / "dirty.parquet"
    res = ctx.run_lakediff(
        [
            "diff",
            str(left),
            str(right),
            "--key",
            "id,d",
            "--write-dirty-keys",
            str(out),
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    assert rep["dirty_keys_path"] == str(out)
    assert rep["dirty_key_count"] == 6
    tbl = pq.read_table(out)
    assert tbl.schema.field("id").type == pa.int64()
    assert tbl.schema.field("d").type == DEC_TYPE
    assert tbl.schema.field("change_kind").type == pa.string()
    assert tbl.schema.field("changed_columns").type == pa.list_(pa.string())
    got: dict[str, set[tuple[Any, ...]]] = {
        "added": set(),
        "removed": set(),
        "modified": set(),
    }
    changed: dict[tuple[Any, ...], list[str] | None] = {}
    for row in tbl.to_pylist():
        key = (row["id"], row["d"])
        got[row["change_kind"]].add(key)
        changed[key] = row["changed_columns"]
        assert row["pk_hash"] is None
    assert got == expected, got
    assert changed[(BIG + 1, _dec("1.000000000000000001"))] == ["val"]
    assert changed[(BIG + 2, _dec("1.000000000000000002"))] == ["amt"]
    assert changed[(BIG + 3, _dec("1.000000000000000003"))] == ["amt", "val"]
    for k in expected["added"] | expected["removed"]:
        assert changed[k] is None


@REGISTRY.register(
    "T5-02",
    5,
    "DirtyKeys",
    "diff --write-dirty-keys .ndjson: exact integer literals and decimal strings per line",
)
def test_t5_02_dirty_keys_ndjson(ctx: RunContext) -> None:
    left, right, expected = _keyed_pair(ctx.tmp_dir)
    out = ctx.tmp_dir / "dirty.ndjson"
    res = ctx.run_lakediff(
        [
            "diff",
            str(left),
            str(right),
            "--key",
            "id,d",
            "--write-dirty-keys",
            str(out),
        ],
        expected_exit=1,
    )
    if res.skipped:
        return
    raw = out.read_text(encoding="utf-8")
    assert '"id":9007199254740993' in raw, raw[:300]
    lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(lines) == 6
    got: dict[str, set[tuple[Any, ...]]] = {
        "added": set(),
        "removed": set(),
        "modified": set(),
    }
    for obj in lines:
        assert list(obj)[:3] == ["id", "d", "change_kind"], list(obj)
        assert isinstance(obj["id"], int)
        assert isinstance(obj["d"], str)
        got[obj["change_kind"]].add((obj["id"], _dec(obj["d"])))
        if obj["change_kind"] == "modified":
            assert isinstance(obj["changed_columns"], list) and obj["changed_columns"]
        else:
            assert obj["changed_columns"] is None
    assert got == expected


@REGISTRY.register(
    "T5-03",
    5,
    "DirtyKeys",
    "--write-dirty-keys fails fast (exit 2) with --keyless, --meta-only, or an unknown extension",
)
def test_t5_03_dirty_keys_fail_fast(ctx: RunContext) -> None:
    left, right, _ = _keyed_pair(ctx.tmp_dir)
    for extra in (["--keyless"], ["--meta-only", "--key", "id"], ["--key", "id"]):
        target = ctx.tmp_dir / ("x.csv" if extra == ["--key", "id"] else "x.parquet")
        res = ctx.run_lakediff(
            ["diff", str(left), str(right), *extra, "--write-dirty-keys", str(target)],
            expected_exit=2,
        )
        if not res.skipped:
            assert "write-dirty-keys" in res.stderr, res.stderr
            assert not target.exists()


def _wide_pair(tmp: Path, n: int, seed: int = 7) -> tuple[Path, Path]:
    rng = random.Random(seed)
    ids = list(range(n))
    vals = [rng.randrange(1_000_000) for _ in ids]
    left = pa.table({"id": pa.array(ids, pa.int64()), "v": pa.array(vals, pa.int64())})
    r_ids, r_vals = [], []
    for i, v in zip(ids, vals, strict=True):
        if i % 10 == 0:
            continue  # removed
        r_ids.append(i)
        r_vals.append(v + 1 if i % 10 == 1 else v)  # modified
    r_ids += list(range(n, n + n // 20))  # added
    r_vals += [0] * (n // 20)
    right = pa.table(
        {"id": pa.array(r_ids, pa.int64()), "v": pa.array(r_vals, pa.int64())}
    )
    return (
        write_parquet(tmp / "wl.parquet", left, row_group_size=50_000),
        write_parquet(tmp / "wr.parquet", right, row_group_size=50_000),
    )


@REGISTRY.register(
    "T5-04",
    5,
    "DirtyKeys",
    "dirty-key export streams 300k rows at --memory-limit 32MiB with no spill leaks outside --spill-dir",
)
def test_t5_04_dirty_keys_bounded_spill(ctx: RunContext) -> None:
    n = 300_000
    left, right = _wide_pair(ctx.tmp_dir, n)
    spill = ctx.tmp_dir / "spill"
    spill.mkdir()
    tmp_guard = ctx.tmp_dir / "tmpdir_guard"
    tmp_guard.mkdir()
    out = ctx.tmp_dir / "dk.parquet"
    env_before = os.environ.get("TMPDIR")
    os.environ["TMPDIR"] = str(tmp_guard)
    try:
        res = ctx.run_lakediff(
            [
                "diff",
                str(left),
                str(right),
                "--key",
                "id",
                "--memory-limit",
                "32MiB",
                "--spill-dir",
                str(spill),
                "--write-dirty-keys",
                str(out),
                "--format",
                "json",
            ],
            expected_exit=1,
        )
    finally:
        if env_before is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = env_before
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    expected_total = n // 10 + n // 10 + n // 20
    assert rep["added"] + rep["removed"] + rep["modified"] == expected_total
    assert rep["dirty_key_count"] == expected_total
    con = duckdb.connect(":memory:")
    try:
        counts = dict(
            con.execute(
                f"SELECT change_kind, count(*) FROM read_parquet('{out}') GROUP BY 1"
            ).fetchall()
        )
        dupes = con.execute(
            f"SELECT count(*) - count(DISTINCT id) FROM read_parquet('{out}')"
        ).fetchone()
    finally:
        con.close()
    assert counts == {"removed": n // 10, "modified": n // 10, "added": n // 20}, counts
    assert dupes == (0,)
    leftovers = [p for p in spill.rglob("*") if p.is_file()]
    assert not leftovers, f"spill files leaked in --spill-dir: {leftovers[:5]}"
    assert not any(tmp_guard.iterdir()), "files written outside --spill-dir (TMPDIR)"


@REGISTRY.register(
    "T5-05",
    5,
    "Duplicates",
    "diff --on-dup warn reports exact top-N duplicate key samples and excess vs participating rows",
)
def test_t5_05_diff_duplicate_samples(ctx: RunContext) -> None:
    ids = [BIG, BIG, BIG, BIG + 1, BIG + 1, BIG + 2, BIG + 3]
    tbl = pa.table(
        {"id": pa.array(ids, pa.int64()), "v": pa.array(range(len(ids)), pa.int64())}
    )
    left = write_parquet(ctx.tmp_dir / "l.parquet", tbl.slice(5))
    right = write_parquet(ctx.tmp_dir / "r.parquet", tbl)
    res = ctx.run_lakediff(
        [
            "diff",
            str(left),
            str(right),
            "--key",
            "id",
            "--on-dup",
            "warn",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if res.skipped:
        return
    assert '"id": 9007199254740993' in res.stdout
    rep = parse_json_report(res.stdout)
    assert rep["right_duplicate_pk_count"] == 3
    stats = rep["right_duplicate_stats"]
    assert stats["duplicate_pk_rows"] == 3
    assert stats["participating_rows"] == 5
    assert stats["distinct_duplicate_keys"] == 2
    samples = rep["right_duplicate_pk_samples"]
    assert samples[0] == {"key": {"id": BIG}, "count": 3}, samples
    assert samples[1] == {"key": {"id": BIG + 1}, "count": 2}, samples


@REGISTRY.register(
    "T5-06",
    5,
    "Duplicates",
    "check [table].primary_key + max_duplicate_key_pct ratchet passes/fails with exact samples",
)
def test_t5_06_check_duplicate_ratchet(ctx: RunContext) -> None:
    ids = list(range(98)) + [BIG, BIG]  # 1 excess row in 100 = 1.0 %
    decs = [_dec("0.000000000000000001")] * 100
    tbl = pa.table({"id": pa.array(ids, pa.int64()), "d": pa.array(decs, DEC_TYPE)})
    data = write_parquet(ctx.tmp_dir / "t.parquet", tbl, row_group_size=10)
    for pct, exit_code in (("2.5", 0), ("0.5", 1)):
        contract = ctx.tmp_dir / f"c_{pct}.toml"
        contract.write_text(
            f'[table]\nprimary_key = ["id", "d"]\nmax_duplicate_key_pct = {pct}\n',
            encoding="utf-8",
        )
        res = ctx.run_lakediff(
            ["check", str(data), "--contract", str(contract), "--format", "json"],
            expected_exit=exit_code,
        )
        if res.skipped:
            continue
        rep = parse_json_report(res.stdout)
        rule = _rule(rep["rules"], "contract.primary_key")
        assert rule["duplicate_stats"]["duplicate_pk_rows"] == 1
        assert rule["duplicate_stats"]["participating_rows"] == 2
        assert abs(rule["duplicate_stats"]["observed_pct"] - 1.0) < 1e-9
        assert rule["duplicate_key_samples"] == [
            {"key": {"id": BIG, "d": "0.000000000000000001"}, "count": 2}
        ], rule["duplicate_key_samples"]
        assert "9007199254740993" in res.stdout


def _suite_tree(root: Path) -> tuple[Path, Path]:
    left_dir = root / "left"
    right_dir = root / "right"
    for side, delta in ((left_dir, 0), (right_dir, 1)):
        for name in ("a", "b", "c", "d", "e", "f"):
            n = 50 + ord(name)
            ids = list(range(n))
            v = [i + (delta if (name in "ace" and i % 7 == 0) else 0) for i in ids]
            write_parquet(
                side / name / "part-0.parquet",
                pa.table(
                    {"id": pa.array(ids, pa.int64()), "v": pa.array(v, pa.int64())}
                ),
            )
    return left_dir, right_dir


@REGISTRY.register(
    "T5-07",
    5,
    "Suite",
    "suite left_files/right_files scan only listed files (orphan files ignored); exclusivity errors exit 2",
)
def test_t5_07_suite_explicit_files(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    # orphan with a different schema in the same folder: globbing it would break the diff
    write_parquet(
        right_dir / "a" / "orphan.parquet", pa.table({"zzz": pa.array(["x"])})
    )
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        '[[tables]]\nname = "a"\nkey = ["id"]\nleft_files = ["a/part-0.parquet"]\n'
        'right_files = ["a/part-0.parquet"]\nmax_diff = "100%"\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if not res.skipped:
        rep = parse_json_report(res.stdout)
        t = rep["tables"][0]
        assert t["status"] == "clean", t
        assert t["modified"] > 0
        assert t["diff_report"]["right_files"] == 1
    bad = ctx.tmp_dir / "bad.toml"
    bad.write_text(
        '[[tables]]\nname = "a"\nkey = ["id"]\nleft_files = ["a/part-0.parquet"]\n'
        'left_path = "a"\nright_path = "a"\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        ["suite", str(left_dir), str(right_dir), "--config", str(bad)], expected_exit=2
    )
    if not res.skipped:
        assert "mutually exclusive" in res.stderr


@REGISTRY.register(
    "T5-08",
    5,
    "ExplicitFiles",
    "diff --left-file/--right-file, @filelist.txt, and check/hash --file pin exact file sets",
)
def test_t5_08_cli_explicit_files(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    write_parquet(
        right_dir / "a" / "orphan.parquet", pa.table({"zzz": pa.array(["x"])})
    )
    lf = str(left_dir / "a" / "part-0.parquet")
    rf = str(right_dir / "a" / "part-0.parquet")
    lst = ctx.tmp_dir / "lists" / "right_files.txt"
    lst.parent.mkdir()
    lst.write_text(f"# pinned manifest\n\n{rf}\n", encoding="utf-8")
    for args in (
        [
            "diff",
            "--left-file",
            lf,
            "--right-file",
            rf,
            "--key",
            "id",
            "--format",
            "json",
        ],
        ["diff", lf, f"@{lst}", "--key", "id", "--format", "json"],
    ):
        res = ctx.run_lakediff(args, expected_exit=1)
        if res.skipped:
            return
        rep = parse_json_report(res.stdout)
        assert rep["right_files"] == 1 and rep["modified"] > 0, rep["right_files"]
    res = ctx.run_lakediff(["check", "--file", rf, "--format", "json"], expected_exit=0)
    assert parse_json_report(res.stdout)["total_files"] == 1
    res = ctx.run_lakediff(["hash", "--file", rf, "--format", "json"], expected_exit=0)
    assert parse_json_report(res.stdout)["files_hashed"] == 1
    ctx.run_lakediff(["check", str(right_dir / "a"), "--file", rf], expected_exit=2)
    missing = ctx.run_lakediff(
        ["check", "--file", str(right_dir / "a" / "nope.parquet")], expected_exit=2
    )
    assert "missing" in missing.stderr
    dup = ctx.run_lakediff(["check", "--file", rf, "--file", rf], expected_exit=2)
    assert "more than once" in dup.stderr


@REGISTRY.register(
    "T5-09",
    5,
    "Suite",
    "skip_if_same_inputs emits skipped_identical without scanning; sha256 match; check_skipped runs contract",
)
def test_t5_09_skip_identical(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    shared = ctx.tmp_dir / "shared" / "b.parquet"
    write_parquet(shared, pa.table({"id": pa.array([1, 2], pa.int64())}))
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text("[table]\nrow_count_min = 5\n", encoding="utf-8")
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        "[defaults]\nskip_if_same_inputs = true\n\n"
        f'[[tables]]\nname = "same_files"\nkey = ["id"]\nleft_files = ["{shared}"]\nright_files = ["{shared}"]\n\n'
        '[[tables]]\nname = "same_hash"\nkey = ["id"]\npath = "a"\n'
        'left_sha256 = "ABCDEF01"\nright_sha256 = "abcdef01"\n\n'
        f'[[tables]]\nname = "checked"\nkey = ["id"]\nleft_files = ["{shared}"]\nright_files = ["{shared}"]\n'
        f'check_skipped = true\ncontract = "{contract}"\n\n'
        '[[tables]]\nname = "different"\nkey = ["id"]\npath = "b"\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    st = {t["name"]: t for t in rep["tables"]}
    assert st["same_files"]["status"] == "skipped_identical"
    assert st["same_files"]["diff_report"] is None
    assert st["same_hash"]["status"] == "skipped_identical"
    assert st["checked"]["status"] == "finding"
    assert st["checked"]["contract_passed"] is False
    assert st["different"]["status"] == "clean"
    assert rep["tables_skipped"] == 2


def _byte_identical_suite_cfg(root: Path) -> Path:
    contract = root / "c.toml"
    contract.write_text("[table]\nrow_count_min = 1000\n", encoding="utf-8")
    cfg = root / "suite.toml"
    body = ""
    for name in ("a", "b", "c", "d", "e", "f"):
        body += f'[[tables]]\nname = "{name}"\npath = "{name}"\nkey = ["id"]\n'
        if name in "bd":
            body += f'contract = "{contract}"\n'
        body += "\n"
    body += '[[tables]]\nname = "missing"\npath = "zz"\nkey = ["id"]\n'
    cfg.write_text(body, encoding="utf-8")
    return cfg


@REGISTRY.register(
    "T5-10",
    5,
    "Suite",
    "suite --jobs 1 vs --jobs 4 produce byte-identical JSON in declaration order",
)
def test_t5_10_jobs_byte_identical(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    cfg = _byte_identical_suite_cfg(ctx.tmp_dir)
    outputs = []
    for jobs in ("1", "4", "auto"):
        report = ctx.tmp_dir / f"suite_{jobs}.json"
        res = ctx.run_lakediff(
            [
                "suite",
                str(left_dir),
                str(right_dir),
                "--config",
                str(cfg),
                "--jobs",
                jobs,
                "--memory-limit",
                "256MiB",
                "--per-table-memory-limit",
                "64MiB",
                "--format",
                "json",
                "--report",
                str(report),
            ],
            expected_exit=1,
        )
        if res.skipped:
            return
        outputs.append(report.read_bytes())
    assert outputs[0] == outputs[1] == outputs[2], "suite JSON differs across --jobs"
    rep = json.loads(outputs[1])
    assert [t["name"] for t in rep["tables"]] == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "missing",
    ]
    kinds = [(f["table"], f["kind"]) for f in rep["failures"]]
    assert kinds[-1] == ("missing", "missing"), kinds
    assert ("b", "contract") in kinds and ("a", "diff") in kinds
    assert [k for k, _ in kinds] == sorted(
        [k for k, _ in kinds], key="abcdefmissing".index
    )
    ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--jobs",
            "4",
            "--memory-limit",
            "64MiB",
            "--per-table-memory-limit",
            "128MiB",
        ],
        expected_exit=2,
    )
    bad = ctx.run_lakediff(
        ["suite", str(left_dir), str(right_dir), "--config", str(cfg), "--jobs", "0"],
        expected_exit=2,
    )
    if not bad.skipped:
        assert "--jobs" in bad.stderr


@REGISTRY.register(
    "T5-11",
    5,
    "Suite",
    "suite left_snapshot diffs against an LKDFSNAP baseline with dirty keys (hash-only removed)",
)
def test_t5_11_left_snapshot(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    snap = ctx.tmp_dir / "snaps" / "a.lkdfsnap"
    snap.parent.mkdir()
    res = ctx.run_lakediff(
        ["snapshot", str(left_dir / "a"), "--key", "id", "-o", str(snap)],
        expected_exit=0,
    )
    if res.skipped:
        return
    live = ctx.run_lakediff(
        [
            "diff",
            str(left_dir / "a"),
            str(right_dir / "a"),
            "--key",
            "id",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    live_rep = parse_json_report(live.stdout)
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        f'[[tables]]\nname = "a"\npath = "a"\nkey = ["id"]\nleft_snapshot = "{snap}"\n',
        encoding="utf-8",
    )
    dk_dir = ctx.tmp_dir / "dk"
    res = ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--write-dirty-keys-dir",
            str(dk_dir),
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    rep = parse_json_report(res.stdout)
    t = rep["tables"][0]
    assert (t["added"], t["removed"], t["modified"]) == (
        live_rep["added"],
        live_rep["removed"],
        live_rep["modified"],
    )
    assert t["diff_report"]["against_snap"] == str(snap)
    assert t["dirty_key_count"] == t["modified"]
    rows = pq.read_table(t["dirty_keys_path"]).to_pylist()
    assert all(
        r["change_kind"] == "modified" and r["changed_columns"] is None for r in rows
    )


@REGISTRY.register(
    "T5-12",
    5,
    "Suite",
    "suite --write-dirty-keys-dir writes slugified per-table files; keyless/meta-only/right-only skipped",
)
def test_t5_12_suite_dirty_keys_dir(ctx: RunContext) -> None:
    left_dir, right_dir = _suite_tree(ctx.tmp_dir)
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text("[table]\nrow_count_min = 1\n", encoding="utf-8")
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        '[[tables]]\nname = "units/a"\npath = "a"\nkey = ["id"]\n\n'
        '[[tables]]\nname = "units_a"\npath = "c"\nkey = ["id"]\n\n'
        '[[tables]]\nname = "kl"\npath = "e"\nkeyless = true\n\n'
        '[[tables]]\nname = "meta"\npath = "f"\nmeta_only = true\n\n'
        f'[[tables]]\nname = "genesis"\nright_path = "b"\ncontract = "{contract}"\n\n'
        '[[tables]]\nname = "off"\npath = "d"\nkey = ["id"]\nwrite_dirty_keys = false\n',
        encoding="utf-8",
    )
    dk_dir = ctx.tmp_dir / "dk"
    res = ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--write-dirty-keys-dir",
            str(dk_dir),
            "--dirty-keys-format",
            "ndjson",
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    st = {t["name"]: t for t in rep["tables"]}
    assert st["units/a"]["dirty_keys_path"] == str(dk_dir / "units_a.dirty_keys.ndjson")
    assert st["units_a"]["dirty_keys_path"] == str(
        dk_dir / "units_a-2.dirty_keys.ndjson"
    )
    for name in ("units/a", "units_a"):
        n_lines = len(Path(st[name]["dirty_keys_path"]).read_text().splitlines())
        assert n_lines == st[name]["dirty_key_count"] == st[name]["modified"] > 0
    for name in ("kl", "meta", "genesis", "off"):
        assert (
            st[name]["dirty_keys_path"] is None and st[name]["dirty_key_count"] is None
        )
    assert sorted(p.name for p in dk_dir.iterdir()) == [
        "units_a-2.dirty_keys.ndjson",
        "units_a.dirty_keys.ndjson",
    ]


@REGISTRY.register(
    "T5-13",
    5,
    "Hash",
    "lakediff hash: row order / row-group / compression / file-split invariant; duplicates never cancel",
)
def test_t5_13_hash(ctx: RunContext) -> None:
    rows = [(BIG + i, f"s{i % 3}", float(i) / 3) for i in range(200)]
    random.Random(1).shuffle(rows)

    def tbl(rs: list[tuple[int, str, float]]) -> pa.Table:
        return pa.table(
            {
                "id": pa.array([r[0] for r in rs], pa.int64()),
                "s": pa.array([r[1] for r in rs], pa.string()),
                "f": pa.array([r[2] for r in rs], pa.float64()),
            }
        )

    base = write_parquet(ctx.tmp_dir / "base.parquet", tbl(rows))
    shuffled = list(rows)
    random.Random(2).shuffle(shuffled)
    perm = ctx.tmp_dir / "perm.parquet"
    pq.write_table(tbl(shuffled), perm, row_group_size=7, compression="zstd")
    split_dir = ctx.tmp_dir / "split"
    split_dir.mkdir()
    pq.write_table(tbl(rows[:120]), split_dir / "p0.parquet", compression="snappy")
    pq.write_table(tbl(rows[120:]), split_dir / "p1.parquet", compression="none")
    dup = write_parquet(ctx.tmp_dir / "dup.parquet", tbl(rows + rows[:1] + rows[:1]))
    dup1 = write_parquet(ctx.tmp_dir / "dup1.parquet", tbl(rows + rows[:1]))
    changed = list(rows)
    changed[0] = (changed[0][0], changed[0][1], changed[0][2] + 1e-12)
    chg = write_parquet(ctx.tmp_dir / "chg.parquet", tbl(changed))

    digests = {}
    for label, path in (
        ("base", base),
        ("perm", perm),
        ("split", split_dir),
        ("dup", dup),
        ("dup1", dup1),
        ("chg", chg),
    ):
        res = ctx.run_lakediff(["hash", str(path), "--format", "json"], expected_exit=0)
        if res.skipped:
            return
        rep = parse_json_report(res.stdout)
        assert rep["format_version"] == "lkdf-multiset-v1"
        assert len(rep["digest_blake3"]) == 64
        digests[label] = rep["digest_blake3"]
        if label == "split":
            assert rep["files_hashed"] == 2
    assert digests["base"] == digests["perm"] == digests["split"]
    assert len({digests["base"], digests["dup"], digests["dup1"], digests["chg"]}) == 4


def _write_rules_fixture(tmp: Path) -> Path:
    tbl = pa.table(
        {
            "email": pa.array(["ok", "alice@example.com", None, "fine"], pa.string()),
            "label": pa.array(["PUBLIC", "PUBLIC", "PRIVATE", "PUBLIC"], pa.string()),
            "dob_day": pa.array([None, 3, 4, None], pa.int32()),
            "q_lo": pa.array([BIG, 1, 1, BIG + 1], pa.int64()),
            "q_hi": pa.array([BIG - 1, 2, None, BIG + 1], pa.int64()),
            "ts": pa.array([1_700_000_000_000_000] * 4, pa.timestamp("us", tz="UTC")),
            "seq": pa.array([1, 2, 3, 4], pa.int64()),
        }
    )
    return write_parquet(tmp / "rules.parquet", tbl, row_group_size=2)


@REGISTRY.register(
    "T5-14",
    5,
    "Contract",
    "forbid_regex + redact_samples never leaks matched cell text in JSON, term, or SARIF",
)
def test_t5_14_forbid_regex_redaction(ctx: RunContext) -> None:
    data = _write_rules_fixture(ctx.tmp_dir)
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text(
        '[columns.email]\nforbid_regex = ["[a-z]+@[a-z]+\\\\.com"]\nredact_samples = true\n',
        encoding="utf-8",
    )
    for fmt in ("json", "term", "sarif", "markdown", "agent-brief"):
        res = ctx.run_lakediff(
            ["check", str(data), "--contract", str(contract), "--format", fmt],
            expected_exit=1,
        )
        if res.skipped:
            return
        assert "alice" not in res.stdout and "example" not in res.stdout, fmt
        assert "alice" not in res.stderr
    res = ctx.run_lakediff(
        ["check", str(data), "--contract", str(contract), "--format", "json"],
        expected_exit=1,
    )
    rep = parse_json_report(res.stdout)
    rule = _rule(rep["rules"], "contract.forbid_regex")
    assert rule["failed_count"] == 1 and rule["redacted"] is True
    assert rule["violation_samples"][0]["row"] == 1
    assert "value" not in rule["violation_samples"][0]
    # Positive control: without redaction, which formats print the matched value at all? The
    # redaction assertions above are only meaningful for those; if another renderer starts
    # printing violation values, this fails so its redaction gets checked too.
    open_contract = ctx.tmp_dir / "open.toml"
    open_contract.write_text(
        '[columns.email]\nforbid_regex = "[a-z]+@[a-z]+\\\\.com"\n', encoding="utf-8"
    )
    shows_value = set()
    for fmt in ("json", "term", "sarif", "markdown", "agent-brief"):
        res = ctx.run_lakediff(
            ["check", str(data), "--contract", str(open_contract), "--format", fmt],
            expected_exit=1,
        )
        if res.skipped:
            return
        if "alice@example.com" in res.stdout:
            shows_value.add(fmt)
    assert shows_value == {"json"}, shows_value


@REGISTRY.register(
    "T5-15",
    5,
    "Contract",
    "max_age_days / forbid_future fail closed (exit 2) without --as-of in check and suite; pass/fail with it",
)
def test_t5_15_freshness(ctx: RunContext) -> None:
    data = _write_rules_fixture(ctx.tmp_dir)  # ts = 2023-11-14T22:13:20Z
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text(
        "[columns.ts]\nmax_age_days = 30\nforbid_future = true\n", encoding="utf-8"
    )
    res = ctx.run_lakediff(
        ["check", str(data), "--contract", str(contract)], expected_exit=2
    )
    if res.skipped:
        return
    assert "--as-of" in res.stderr
    ctx.run_lakediff(
        [
            "check",
            str(data),
            "--contract",
            str(contract),
            "--as-of",
            "2023-12-01T00:00:00Z",
        ],
        expected_exit=0,
    )
    ctx.run_lakediff(
        [
            "check",
            str(data),
            "--contract",
            str(contract),
            "--as-of",
            "2024-06-01T00:00:00Z",
        ],
        expected_exit=1,
    )
    ctx.run_lakediff(
        [
            "check",
            str(data),
            "--contract",
            str(contract),
            "--as-of",
            "2023-11-01T00:00:00Z",
        ],
        expected_exit=1,
    )
    ctx.run_lakediff(
        ["check", str(data), "--contract", str(contract), "--as-of", "next tuesday"],
        expected_exit=2,
    )
    root = ctx.tmp_dir / "r"
    write_parquet(root / "t" / "x.parquet", pq.read_table(data))
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        f'[[tables]]\nname = "t"\nright_path = "t"\ncontract = "{contract}"\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        ["suite", str(root), str(root), "--config", str(cfg)], expected_exit=2
    )
    assert "--as-of" in res.stderr
    res = ctx.run_lakediff(
        [
            "suite",
            str(root),
            str(root),
            "--config",
            str(cfg),
            "--as-of",
            "2023-12-01T00:00:00Z",
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    assert parse_json_report(res.stdout)["as_of"] == "2023-12-01T00:00:00Z"


@REGISTRY.register(
    "T5-16",
    5,
    "Contract",
    "column_comparisons compare Int64 > 2^53 exactly; conditional_rules; sorted_by",
)
def test_t5_16_comparisons_conditional_sorted(ctx: RunContext) -> None:
    data = _write_rules_fixture(ctx.tmp_dir)
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text(
        '[table]\nsorted_by = ["seq"]\n\n'
        '[[column_comparisons]]\nleft = "q_lo"\nop = "lte"\nright = "q_hi"\n\n'
        "[[conditional_rules]]\n"
        'name = "public_rows_no_dob"\nwhen_column = "label"\nwhen_eq = "PUBLIC"\n'
        'target_column = "dob_day"\nmust_be_null = true\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        ["check", str(data), "--contract", str(contract), "--format", "json"],
        expected_exit=1,
    )
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    by_id = {r["rule_id"]: r for r in rep["rules"]}
    # row 0: BIG <= BIG-1 is false (f64 would say equal); row 2 has null q_hi (allowed)
    assert by_id["contract.column_comparison"]["failed_count"] == 1
    assert by_id["contract.conditional.must_be_null"]["failed_count"] == 1
    assert by_id["contract.sorted_by"]["passed"] is True
    unsorted = write_parquet(
        ctx.tmp_dir / "unsorted.parquet",
        pq.read_table(data).take([0, 1, 3, 2]),
        row_group_size=2,
    )
    sorted_only = ctx.tmp_dir / "s.toml"
    sorted_only.write_text('[table]\nsorted_by = ["seq"]\n', encoding="utf-8")
    res = ctx.run_lakediff(
        ["check", str(unsorted), "--contract", str(sorted_only), "--format", "json"],
        expected_exit=1,
    )
    rule = _rule(parse_json_report(res.stdout)["rules"], "contract.sorted_by")
    assert rule["failed_count"] == 1


@REGISTRY.register(
    "T5-17",
    5,
    "Suite",
    "suite reuses the keyed diff duplicate pass for a matching primary_key (no second spill pass)",
)
def test_t5_17_suite_duplicate_reuse(ctx: RunContext) -> None:
    left_dir = ctx.tmp_dir / "l"
    right_dir = ctx.tmp_dir / "r"
    ids = list(range(50)) + [BIG, BIG, BIG]
    write_parquet(
        left_dir / "t" / "x.parquet",
        pa.table({"id": pa.array(list(range(50)), pa.int64())}),
    )
    write_parquet(
        right_dir / "t" / "x.parquet", pa.table({"id": pa.array(ids, pa.int64())})
    )
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text(
        '[table]\nprimary_key = ["id"]\nmax_duplicate_key_pct = 5.0\n', encoding="utf-8"
    )
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        f'[[tables]]\nname = "t"\npath = "t"\nkey = ["id"]\non_dup = "warn"\nmax_diff = "100%"\ncontract = "{contract}"\n',
        encoding="utf-8",
    )
    res = ctx.run_lakediff(
        [
            "suite",
            str(left_dir),
            str(right_dir),
            "--config",
            str(cfg),
            "--format",
            "json",
        ],
        expected_exit=0,
    )
    if res.skipped:
        return
    rep = parse_json_report(res.stdout)
    rule = _rule(rep["tables"][0]["check_report"]["rules"], "contract.primary_key")
    stats = rule["duplicate_stats"]
    assert stats["reused_from_diff"] is True
    assert stats["duplicate_pk_rows"] == 2 and stats["participating_rows"] == 3
    assert rule["duplicate_key_samples"] == [{"key": {"id": BIG}, "count": 3}]
    assert rep["tables"][0]["check_report"]["unique_spill_triggered"] is False


@REGISTRY.register(
    "T5-18",
    5,
    "Suite",
    "same --write-diff-dir/--write-dirty-keys-dir never clobber; renamed redact_samples column never leaks",
)
def test_t5_18_suite_outputs_and_renamed_redaction(ctx: RunContext) -> None:
    left_dir = ctx.tmp_dir / "l"
    right_dir = ctx.tmp_dir / "r"
    ids = list(range(20))
    write_parquet(
        left_dir / "t" / "x.parquet",
        pa.table(
            {
                "id": pa.array(ids, pa.int64()),
                "ssn": pa.array([f"secret-left-{i}" for i in ids]),
            }
        ),
    )
    write_parquet(
        right_dir / "t" / "x.parquet",
        pa.table(
            {
                "id": pa.array(ids, pa.int64()),
                "ssn_v2": pa.array([f"secret-right-{i}" for i in ids]),
            }
        ),
    )
    contract = ctx.tmp_dir / "c.toml"
    contract.write_text(
        '[columns.ssn_v2]\nforbid_regex = "^nomatch$"\nredact_samples = true\n',
        encoding="utf-8",
    )
    cfg = ctx.tmp_dir / "suite.toml"
    cfg.write_text(
        f'[[tables]]\nname = "t"\npath = "t"\nkey = ["id"]\ncontract = "{contract}"\n'
        '[tables.rename]\nssn_v2 = "ssn"\n',
        encoding="utf-8",
    )
    out = ctx.tmp_dir / "out"
    for fmt in ("json", "term", "markdown", "sarif"):
        res = ctx.run_lakediff(
            [
                "suite",
                str(left_dir),
                str(right_dir),
                "--config",
                str(cfg),
                "--write-diff-dir",
                str(out),
                "--write-dirty-keys-dir",
                str(out),
                "--format",
                fmt,
            ],
            expected_exit=1,
        )
        if res.skipped:
            return
        assert "secret-" not in res.stdout, f"redacted values leaked in {fmt}"
    diff_tbl = pq.read_table(out / "t.parquet")
    dk_tbl = pq.read_table(out / "t.dirty_keys.parquet")
    assert diff_tbl.num_rows == 20 and "_diff_kind" in diff_tbl.column_names
    assert dk_tbl.num_rows == 20 and "change_kind" in dk_tbl.column_names


@REGISTRY.register(
    "T5-19",
    5,
    "Safety",
    "no output flag can overwrite or truncate an input (incl. missing/.. paths, symlinks, --report); outputs beside the data still work",
)
def test_t5_19_outputs_never_overwrite_inputs(ctx: RunContext) -> None:
    left = ctx.tmp_dir / "l.parquet"
    right_dir = ctx.tmp_dir / "right"
    ids = list(range(50))
    write_parquet(left, pa.table({"id": pa.array(ids, pa.int64()), "v": ids}))
    write_parquet(
        right_dir / "part-0.parquet",
        pa.table({"id": pa.array(ids, pa.int64()), "v": [i * 2 for i in ids]}),
    )
    inputs = [left, right_dir / "part-0.parquet"]
    before = {p: p.read_bytes() for p in inputs}
    link = ctx.tmp_dir / "link.parquet"
    link.symlink_to(left)
    sneaky = ctx.tmp_dir / "nosuch" / ".." / "l.parquet"
    diff = ["diff", str(left), str(right_dir), "--key", "id"]
    for flag, target in [
        ("--write-diff", left),
        ("--write-diff", sneaky),
        ("--write-dirty-keys", right_dir / "part-0.parquet"),
        ("--write-dirty-keys", right_dir / "new.parquet"),
        ("--write-triage-pack", sneaky),
        ("--report", sneaky),
        ("--report", link),
    ]:
        res = ctx.run_lakediff([*diff, flag, str(target)], expected_exit=2)
        if res.skipped:
            return
        assert "input" in res.stderr, (flag, target, res.stderr)
    res = ctx.run_lakediff(
        ["snapshot", str(left), "--key", "id", "-o", str(sneaky)], expected_exit=2
    )
    assert {p: p.read_bytes() for p in inputs} == before, "an input was modified"
    assert sorted(x.name for x in right_dir.iterdir()) == ["part-0.parquet"]
    assert not (ctx.tmp_dir / "nosuch").exists()
    # Positive control: outputs beside (not inside) the inputs are written.
    out = ctx.tmp_dir / "out"
    res = ctx.run_lakediff(
        [
            *diff,
            "--write-dirty-keys",
            str(out / "dk.parquet"),
            "--report",
            str(right_dir / "report.json"),
            "--format",
            "json",
        ],
        expected_exit=1,
    )
    assert (out / "dk.parquet").exists()
    assert parse_json_report((right_dir / "report.json").read_text())["modified"] == 49
