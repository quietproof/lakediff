from __future__ import annotations

import argparse
import dataclasses
import decimal
import json
import math
import os
import random
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SARIF_SCHEMA_URL = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/"
    "Schemata/sarif-schema-2.1.0.json"
)
VALID_SUBCOMMANDS = frozenset(
    {"inspect", "diff", "check", "snapshot", "suite", "init", "import-odcs", "hash"}
)
VALID_OUTCOMES = frozenset({"clean", "finding", "error"})


@dataclasses.dataclass(frozen=True)
class OracleDiff:
    added: int
    removed: int
    modified: int
    left_rows: int
    right_rows: int
    col_mod_counts: dict[str, int] = dataclasses.field(default_factory=dict)

    @property
    def total_diffs(self) -> int:
        return self.added + self.removed + self.modified

    @property
    def counts(self) -> tuple[int, int, int]:
        return (self.added, self.removed, self.modified)


@dataclasses.dataclass(frozen=True)
class LakediffResult:
    returncode: int
    stdout: str
    stderr: str
    args: list[str]
    skipped: bool = False


@dataclasses.dataclass
class RunContext:
    dry_run: bool
    lakediff_bin: str | None
    tmp_dir: Path

    def run_lakediff(
        self,
        args: list[str],
        *,
        expected_exit: int | tuple[int, ...] | None = None,
    ) -> LakediffResult:
        validate_cli_args(args)
        if self.dry_run:
            code = (
                expected_exit[0]
                if isinstance(expected_exit, tuple)
                else (expected_exit if expected_exit is not None else 0)
            )
            return LakediffResult(
                returncode=code,
                stdout="",
                stderr="",
                args=list(args),
                skipped=True,
            )

        if not self.lakediff_bin:
            raise RuntimeError("lakediff binary not configured for live execution")

        proc = subprocess.run(
            [self.lakediff_bin, *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if "panicked at" in proc.stderr or "RUST_BACKTRACE" in proc.stderr:
            raise AssertionError(f"lakediff panicked for args={args!r}:\n{proc.stderr}")

        if expected_exit is not None:
            allowed = (
                expected_exit if isinstance(expected_exit, tuple) else (expected_exit,)
            )
            if proc.returncode not in allowed:
                raise AssertionError(
                    f"unexpected exit code {proc.returncode} (expected {allowed}) "
                    f"for args={args!r}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
        return LakediffResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            args=list(args),
            skipped=False,
        )


@dataclasses.dataclass(frozen=True)
class TestCase:
    test_id: str
    tier: int
    area: str
    description: str
    fn: Callable[[RunContext], None]


class TestRegistry:
    def __init__(self) -> None:
        self._tests: list[TestCase] = []
        self._ids: set[str] = set()

    def register(
        self,
        test_id: str,
        tier: int,
        area: str,
        description: str,
    ) -> Callable[[Callable[[RunContext], None]], Callable[[RunContext], None]]:
        def decorator(
            fn: Callable[[RunContext], None],
        ) -> Callable[[RunContext], None]:
            if test_id in self._ids:
                raise ValueError(f"Duplicate test_id registered: {test_id}")
            self._ids.add(test_id)
            self._tests.append(
                TestCase(
                    test_id=test_id,
                    tier=tier,
                    area=area,
                    description=description,
                    fn=fn,
                )
            )
            return fn

        return decorator

    def all_tests(self) -> list[TestCase]:
        return list(self._tests)

    def select(self, tier: str, filter_substr: str = "") -> list[TestCase]:
        out: list[TestCase] = []
        needle = filter_substr.lower()
        for tc in self._tests:
            if tier != "all" and str(tc.tier) != tier:
                continue
            if needle and (
                needle not in tc.test_id.lower()
                and needle not in tc.description.lower()
                and needle not in tc.area.lower()
            ):
                continue
            out.append(tc)
        return out


REGISTRY = TestRegistry()


def validate_cli_args(args: list[str]) -> None:
    if not args or not isinstance(args, list):
        raise ValueError(f"CLI args must be a non-empty list, got {args!r}")
    for item in args:
        if not isinstance(item, str):
            raise TypeError(f"CLI arg must be str, got {type(item).__name__}")
    if args[0] not in VALID_SUBCOMMANDS:
        raise ValueError(
            f"First CLI arg must be a valid lakediff subcommand {sorted(VALID_SUBCOMMANDS)}, "
            f"got {args[0]!r}"
        )


def resolve_lakediff_bin() -> str | None:
    env_bin = os.environ.get("LAKEDIFF_BIN", "")
    if env_bin:
        p = Path(env_bin)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise RuntimeError(
                f"LAKEDIFF_BIN='{env_bin}' does not exist or is not executable"
            )
        return str(p)

    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        repo_root / "target" / "release" / "lakediff",
        repo_root / "target" / "debug" / "lakediff",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Report Parsing & Resilient Contract Verification Helpers
# ---------------------------------------------------------------------------


def parse_json_report(source: str | Path) -> dict[str, Any]:
    raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    data = json.loads(raw)
    assert isinstance(data, dict), (
        f"Expected JSON object report, got {type(data).__name__}"
    )
    return data


def extract_outcome(report: dict[str, Any]) -> str:
    outcome = report.get("outcome")
    if not isinstance(outcome, str) or outcome not in VALID_OUTCOMES:
        raise AssertionError(
            f"Missing or invalid 'outcome' field in JSON report: {outcome!r}"
        )
    return outcome


def _find_int_key(obj: dict[str, Any], candidates: tuple[str, ...]) -> int | None:
    for key in candidates:
        val = obj.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def extract_diff_counts(report: dict[str, Any]) -> tuple[int, int, int]:
    containers: list[dict[str, Any]] = [report]
    for subkey in ("summary", "counts", "diff_summary", "stats", "result"):
        sub = report.get(subkey)
        if isinstance(sub, dict):
            containers.append(sub)

    for container in containers:
        added = _find_int_key(
            container, ("added", "added_rows", "added_count", "inserts")
        )
        removed = _find_int_key(
            container, ("removed", "removed_rows", "removed_count", "deletes")
        )
        modified = _find_int_key(
            container,
            ("modified", "modified_rows", "modified_count", "updates"),
        )
        if added is not None and removed is not None and modified is not None:
            return (added, removed, modified)

    raise AssertionError(
        f"Could not extract (added, removed, modified) counts from JSON report keys: "
        f"{sorted(report.keys())}"
    )


def extract_attribution_mode(report: dict[str, Any]) -> str:
    mode = report.get("attribution_mode")
    if mode is None:
        for subkey in ("summary", "attribution", "diff_summary"):
            sub = report.get(subkey)
            if isinstance(sub, dict):
                mode = sub.get("attribution_mode") or sub.get("mode")
                if mode is not None:
                    break
    if mode not in ("exact", "sampled"):
        raise AssertionError(
            f"Expected attribution_mode 'exact' or 'sampled', got {mode!r}"
        )
    return str(mode)


def extract_samples(report: dict[str, Any]) -> list[Any]:
    samples = report.get("samples")
    if isinstance(samples, list):
        return samples
    if isinstance(samples, dict):
        combined: list[Any] = []
        for k in ("added", "removed", "modified"):
            v = samples.get(k)
            if isinstance(v, list):
                combined.extend(v)
        return combined

    combined_top: list[Any] = []
    found_any = False
    for k in ("added_samples", "removed_samples", "modified_samples"):
        v = report.get(k)
        if isinstance(v, list):
            found_any = True
            combined_top.extend(v)
    if found_any:
        return combined_top
    return []


def has_removed_sample(report: dict[str, Any]) -> bool:
    samples = report.get("samples")
    if isinstance(samples, dict):
        removed_list = samples.get("removed")
        if isinstance(removed_list, list) and len(removed_list) > 0:
            return True
    top_removed = report.get("removed_samples")
    if isinstance(top_removed, list) and len(top_removed) > 0:
        return True
    for entry in extract_samples(report):
        if isinstance(entry, dict):
            kind = (
                entry.get("kind")
                or entry.get("status")
                or entry.get("change")
                or entry.get("change_type")
                or entry.get("type")
            )
            if isinstance(kind, str) and kind.lower() in (
                "removed",
                "delete",
                "deleted",
            ):
                return True
    return False


def extract_column_attribution(report: dict[str, Any]) -> dict[str, int]:
    for key in (
        "column_attribution",
        "attribution",
        "modified_columns",
        "column_changes",
    ):
        val = report.get(key)
        if isinstance(val, dict):
            counts = val.get("columns") if "columns" in val else val
            if isinstance(counts, dict):
                return {
                    str(k): int(v)
                    for k, v in counts.items()
                    if isinstance(v, int) and not isinstance(v, bool)
                }
        if isinstance(val, list):
            out: dict[str, int] = {}
            for item in val:
                if not isinstance(item, dict):
                    continue
                name = item.get("column") or item.get("name")
                cnt = _find_int_key(
                    item, ("count", "modified_count", "changes", "changed")
                )
                if isinstance(name, str) and cnt is not None:
                    out[name] = cnt
            if out:
                return out
    return {}


def extract_canonicalized_float_count(report: dict[str, Any]) -> int | None:
    containers: list[dict[str, Any]] = [report]
    for subkey in ("summary", "stats", "counts", "diff_summary", "metrics"):
        sub = report.get(subkey)
        if isinstance(sub, dict):
            containers.append(sub)
    for container in containers:
        val = _find_int_key(
            container, ("canonicalized_float_count", "canonicalized_floats")
        )
        if val is not None:
            return val
    return None


def assert_snap_hash_only_removed(
    raw_text: str,
    report: dict[str, Any] | None = None,
    *,
    require_samples: bool = False,
) -> None:
    if report is not None and require_samples:
        samples = extract_samples(report)
        if not samples:
            raise AssertionError(
                "Expected >= 1 sample for --against baseline.snap with removed > 0, got []"
            )
    has_hash = bool(re.search(r"hash:0x[0-9a-fA-F]+", raw_text))
    lower = raw_text.lower()
    has_label = any(tok in lower for tok in ("snapshot hash", "hash-only", "hash only"))
    if not (has_hash and has_label):
        raise AssertionError(
            "Expected explicit hash-only removed-row display "
            "(matching 'hash:0x...' and 'snapshot hash'/'hash-only'/'hash only') "
            f"in output:\n{raw_text[:600]}"
        )


def validate_sarif_2_1_0(
    data: dict[str, Any], *, require_results: bool | None = None
) -> None:
    assert data.get("$schema") == SARIF_SCHEMA_URL, (
        f"Unexpected SARIF $schema: {data.get('$schema')!r}"
    )
    assert data.get("version") == "2.1.0", (
        f"Unexpected SARIF version: {data.get('version')!r}"
    )
    runs = data.get("runs")
    assert isinstance(runs, list) and runs, "SARIF runs must be a non-empty list"
    run0 = runs[0]
    assert isinstance(run0, dict), "SARIF runs[0] must be an object"

    driver = run0.get("tool", {}).get("driver", {})
    assert driver.get("name") == "lakediff", (
        f"SARIF driver.name expected 'lakediff', got {driver.get('name')!r}"
    )
    rules = driver.get("rules")
    assert isinstance(rules, list), "SARIF driver.rules must be a list"
    for rule in rules:
        assert isinstance(rule, dict) and isinstance(rule.get("id"), str), (
            f"Invalid SARIF rule entry: {rule!r}"
        )

    results = run0.get("results")
    assert isinstance(results, list), "SARIF runs[0].results must be a list"
    if require_results is True:
        assert results, "Expected non-empty SARIF results"
    if require_results is False:
        assert not results, f"Expected empty SARIF results, got {len(results)}"

    for res in results:
        assert isinstance(res, dict), f"Invalid SARIF result: {res!r}"
        assert isinstance(res.get("ruleId"), str), (
            f"SARIF result missing ruleId: {res!r}"
        )
        assert res.get("level") in ("error", "warning", "note"), (
            f"Invalid SARIF level: {res.get('level')!r}"
        )
        msg = res.get("message")
        assert isinstance(msg, dict) and isinstance(msg.get("text"), str), (
            f"Invalid SARIF message: {msg!r}"
        )
        locs = res.get("locations")
        assert isinstance(locs, list) and locs, (
            f"SARIF result missing locations: {res!r}"
        )


def assert_markdown_table(text: str) -> None:
    if not text.strip():
        raise AssertionError("Markdown output is empty")
    if "#" not in text:
        raise AssertionError("Markdown output missing heading (#)")
    has_pipe_row = any(line.strip().startswith("|") for line in text.splitlines())
    has_sep = bool(re.search(r"\|\s*-{2,}", text))
    if not (has_pipe_row and has_sep):
        raise AssertionError("Markdown output missing GFM pipe table")


def assert_markdown_summary(text: str) -> None:
    if not text.strip():
        raise AssertionError("Markdown output is empty")
    lines = text.splitlines()
    if not any(line.lstrip().startswith("#") for line in lines):
        raise AssertionError("Markdown output missing heading (#)")
    non_heading = [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not non_heading:
        raise AssertionError("Markdown output missing summary metadata")


def assert_term_output(text: str) -> None:
    if not text.strip():
        raise AssertionError("Term output is empty")
    if not any(
        tok in text.lower()
        for tok in ("clean", "finding", "added", "removed", "modified", "diff")
    ):
        raise AssertionError(
            f"Term output missing expected summary terms: {text[:300]!r}"
        )


def assert_lkdfsnap_header(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise AssertionError(f"Snapshot file does not exist: {path}")
    data = path.read_bytes()
    min_size = 64 + 256 * 16
    if len(data) < min_size:
        raise AssertionError(
            f"Snapshot file {path} too small ({len(data)} < {min_size})"
        )
    if data[:8] != b"LKDFSNAP":
        raise AssertionError(f"Invalid LKDFSNAP magic in {path}: {data[:8]!r}")
    version, _flags, row_count = struct.unpack("<IIQ", data[8:24])
    if version != 1:
        raise AssertionError(f"Expected LKDFSNAP version 1, got {version}")
    return (version, row_count)


# ---------------------------------------------------------------------------
# Parquet & Encrypted Fixture Builders
# ---------------------------------------------------------------------------


def write_parquet(
    path: Path, table: pa.Table, *, row_group_size: int | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


def write_multi_parquet(
    dir_path: Path,
    tables: list[pa.Table],
    *,
    prefix: str = "part",
    row_group_size: int | None = None,
) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    for idx, tbl in enumerate(tables):
        pq.write_table(
            tbl,
            dir_path / f"{prefix}-{idx:02d}.parquet",
            row_group_size=row_group_size,
        )
    return dir_path


def make_pk_tables(
    n_base: int,
    *,
    n_added: int = 0,
    n_removed: int = 0,
    n_modified: int = 0,
    n_dups: int = 0,
    seed: int = 42,
    extra_col: bool = False,
) -> tuple[pa.Table, pa.Table]:
    """Build deterministic left & right tables with known adds, removes, mods, and dups."""
    rng = random.Random(seed)
    left_ids = list(range(1, n_base + 1))
    left_vals = [rng.randint(1, 1_000_000) for _ in range(n_base)]
    left_tags = [f"t{i % 17}" for i in range(n_base)]

    # Duplicate PKs appended to both sides identically so diff counts stay exact
    if n_dups > 0:
        dup_ids = [1] * n_dups
        dup_vals = [left_vals[0]] * n_dups
        dup_tags = [left_tags[0]] * n_dups
        left_ids.extend(dup_ids)
        left_vals.extend(dup_vals)
        left_tags.extend(dup_tags)

    # Right side removes the first `n_removed` unique keys (after id=1 if n_dups>0)
    start_rem = 1 if n_dups > 0 else 0
    removed_set = set(range(1 + start_rem, 1 + start_rem + n_removed))
    mod_start = 1 + start_rem + n_removed
    mod_set = set(range(mod_start, mod_start + n_modified))

    right_ids: list[int] = []
    right_vals: list[int] = []
    right_tags: list[str] = []
    for k, v, t in zip(left_ids, left_vals, left_tags, strict=True):
        if k in removed_set:
            continue
        if k in mod_set:
            right_ids.append(k)
            right_vals.append(v + 1)
            right_tags.append(f"{t}_mod")
        else:
            right_ids.append(k)
            right_vals.append(v)
            right_tags.append(t)

    # Added rows
    for offset in range(1, n_added + 1):
        right_ids.append(n_base + offset)
        right_vals.append(rng.randint(1, 1_000_000))
        right_tags.append(f"new_{offset % 7}")

    left_data: dict[str, pa.Array] = {
        "id": pa.array(left_ids, type=pa.int64()),
        "val": pa.array(left_vals, type=pa.int64()),
        "tag": pa.array(left_tags, type=pa.string()),
    }
    right_data: dict[str, pa.Array] = {
        "id": pa.array(right_ids, type=pa.int64()),
        "val": pa.array(right_vals, type=pa.int64()),
        "tag": pa.array(right_tags, type=pa.string()),
    }
    if extra_col:
        left_data["aux"] = pa.array(
            [i % 5 for i in range(len(left_ids))], type=pa.int32()
        )
        right_data["aux"] = pa.array(
            [i % 5 for i in range(len(right_ids))], type=pa.int32()
        )

    return pa.table(left_data), pa.table(right_data)


def write_encrypted_parquet_pare(path: Path, n_rows: int = 5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        con.execute("PRAGMA add_parquet_key('k1', '0123456789112345');")
        esc = str(path).replace("'", "''")
        con.execute(
            f"COPY (SELECT i AS id, 'secret_' || i AS name "
            f"FROM range(1, {n_rows + 1}) t(i)) TO '{esc}' "
            f"(ENCRYPTION_CONFIG {{footer_key: 'k1'}});"
        )
    finally:
        con.close()
    return path


# ---------------------------------------------------------------------------
# DuckLake 1.0 & 1.1 Fixture Builders
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DuckLakeFixture:
    catalog_path: Path
    data_dir: Path
    uri_prefix: str
    attach_uri: str
    snaps: dict[str, int]
    snap_times: dict[int, str]

    def snap_uri(self, snap: int | str | None = None) -> str:
        if snap is None:
            return self.uri_prefix
        return f"{self.uri_prefix}@{snap}"


def open_ducklake_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC';")
    con.execute("LOAD ducklake;")
    return con


def current_snap(con: duckdb.DuckDBPyConnection, alias: str = "dl") -> tuple[int, str]:
    row = con.execute(
        f"SELECT snapshot_id, snapshot_time::VARCHAR "
        f"FROM ducklake_snapshots('{alias}') "
        f"ORDER BY snapshot_id DESC LIMIT 1;"
    ).fetchone()
    assert row is not None
    return int(row[0]), str(row[1])


def build_ducklake_1_1_lifecycle(base_dir: Path) -> DuckLakeFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "lake.sqlite"
    attach_uri = f"ducklake:sqlite:{catalog_path}"
    uri_prefix = f"ducklake:sqlite:{catalog_path}"

    snaps: dict[str, int] = {}
    snap_times: dict[int, str] = {}

    def record(con: duckdb.DuckDBPyConnection, label: str) -> int:
        sid, ts = current_snap(con, "dl")
        snaps[label] = sid
        snap_times[sid] = ts
        return sid

    ext_parquet = base_dir / "external_no_field_id.parquet"
    write_parquet(
        ext_parquet,
        pa.table(
            {
                "id": pa.array([101, 102, 103], type=pa.int64()),
                "item_name": pa.array(["ext_a", "ext_b", "ext_c"], type=pa.string()),
                "price": pa.array(
                    [
                        decimal.Decimal("11.10"),
                        decimal.Decimal("22.20"),
                        decimal.Decimal("33.30"),
                    ],
                    type=pa.decimal128(10, 2),
                ),
                "tags": pa.array([[1, 2], [3], [4, 5]], type=pa.list_(pa.int32())),
                "active": pa.array([True, False, True], type=pa.bool_()),
            }
        ),
    )

    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_attach}' AS dl "
            f"(DATA_PATH '{esc_data}', DATA_INLINING_ROW_LIMIT 10);"
        )

        # Create table
        con.execute(
            "CREATE TABLE dl.items "
            "(id BIGINT, name VARCHAR, price DECIMAL(10, 2), tags INT[]);"
        )
        record(con, "created")

        # Inlined insert (3 <= 10)
        con.execute(
            "INSERT INTO dl.items VALUES "
            "(1, 'alpha', 10.50, [1, 2]), "
            "(2, 'beta', 20.00, [3]), "
            "(3, 'gamma', 30.25, [4, 5]);"
        )
        record(con, "inlined_insert")

        # Parquet insert (35 > 10) -> data_file_id=1
        con.execute(
            "INSERT INTO dl.items "
            "SELECT i, 'item_' || i, (i * 1.25)::DECIMAL(10, 2), [i::INT] "
            "FROM range(4, 39) t(i);"
        )
        record(con, "parquet_insert")

        # Update inlined row + delete 1 Parquet row (writes ducklake_inlined_delete_1)
        con.execute("UPDATE dl.items SET price = 25.00 WHERE id = 2;")
        record(con, "inlined_update")

        con.execute("DELETE FROM dl.items WHERE id = 5;")
        record(con, "inlined_delete")

        # Schema evolution: ADD COLUMN DEFAULT + RENAME COLUMN
        con.execute("ALTER TABLE dl.items ADD COLUMN active BOOLEAN DEFAULT true;")
        record(con, "add_col")

        con.execute("ALTER TABLE dl.items RENAME COLUMN name TO item_name;")
        record(con, "rename_col")

        # Second Parquet insert after schema evolution
        con.execute(
            "INSERT INTO dl.items "
            "SELECT i, 'post_' || i, (i * 2.00)::DECIMAL(10, 2), [i::INT], false "
            "FROM range(39, 54) t(i);"
        )
        record(con, "post_ddl_insert")

        # Puffin bare DV (footer_size = 0) on data_file_id=1: delete 12 rows (> inlining limit 10)
        con.execute("CALL dl.set_option('write_deletion_vectors', true);")
        con.execute("DELETE FROM dl.items WHERE id BETWEEN 6 AND 17;")
        record(con, "bare_puffin")

        # Cumulative PFA1 Puffin DV (footer_size > 0, partial_max set) on data_file_id=1
        con.execute("DELETE FROM dl.items WHERE id BETWEEN 18 AND 29;")
        record(con, "pfa1_puffin")

        # Bare Puffin DV (footer_size = 0) on data_file_id=2 so both bare & PFA1 exist
        con.execute("DELETE FROM dl.items WHERE id BETWEEN 39 AND 50;")
        record(con, "bare_puffin_file2")

        # Three clean Parquet batches followed by merge_adjacent_files (partial_max > S)
        con.execute("CALL dl.set_option('data_inlining_row_limit', 0);")
        con.execute(
            "INSERT INTO dl.items "
            "SELECT i, 'b1_' || i, 1.00, [1], true FROM range(54, 66) t(i);"
        )
        record(con, "merge_batch1")

        con.execute(
            "INSERT INTO dl.items "
            "SELECT i, 'b2_' || i, 2.00, [2], true FROM range(66, 78) t(i);"
        )
        record(con, "merge_batch2")

        con.execute(
            "INSERT INTO dl.items "
            "SELECT i, 'b3_' || i, 3.00, [3], false FROM range(78, 90) t(i);"
        )
        record(con, "merge_batch3")

        con.execute("CALL ducklake_merge_adjacent_files('dl');")
        record(con, "merged")

        # Add external Parquet file without PARQUET:field_id -> mapping_id
        esc_ext = str(ext_parquet).replace("'", "''")
        con.execute(f"CALL ducklake_add_data_files('dl', 'items', '{esc_ext}');")
        record(con, "added_external")

        con.execute("DETACH dl;")
    finally:
        con.close()

    return DuckLakeFixture(
        catalog_path=catalog_path,
        data_dir=data_dir,
        uri_prefix=uri_prefix,
        attach_uri=attach_uri,
        snaps=snaps,
        snap_times=snap_times,
    )


def build_native_ducklake_catalog(base_dir: Path) -> Path:
    """Create an authentic DUCK-magic .ducklake catalog via live duckdb v2.0.1."""
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "native.ducklake"
    attach_uri = f"ducklake:{catalog_path}"

    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(f"ATTACH '{esc_attach}' AS dl (DATA_PATH '{esc_data}');")
        con.execute("CREATE TABLE dl.items (id BIGINT, val INT);")
        con.execute("INSERT INTO dl.items VALUES (1, 10), (2, 20);")
        con.execute("DETACH dl;")
    finally:
        con.close()

    header = catalog_path.read_bytes()[:16]
    assert len(header) >= 12 and header[8:12] == b"DUCK", (
        f"Expected DUCK magic at bytes [8:12] in {catalog_path}, got {header!r}"
    )
    return catalog_path


def build_ducklake_parquet_delete_fixture(base_dir: Path) -> DuckLakeFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "pq_del.sqlite"
    attach_uri = f"ducklake:sqlite:{catalog_path}"
    snaps: dict[str, int] = {}
    snap_times: dict[int, str] = {}

    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_attach}' AS dl "
            f"(DATA_PATH '{esc_data}', DATA_INLINING_ROW_LIMIT 0);"
        )
        con.execute("CALL dl.set_option('write_deletion_vectors', false);")
        con.execute("CREATE TABLE dl.items (id BIGINT, name VARCHAR);")
        snaps["created"], _ = current_snap(con, "dl")

        con.execute(
            "INSERT INTO dl.items SELECT i, 'row_' || i FROM range(1, 21) t(i);"
        )
        sid2, ts2 = current_snap(con, "dl")
        snaps["inserted"] = sid2
        snap_times[sid2] = ts2

        con.execute("DELETE FROM dl.items WHERE id IN (3, 7, 11, 15);")
        sid3, ts3 = current_snap(con, "dl")
        snaps["deleted"] = sid3
        snap_times[sid3] = ts3
        con.execute("DETACH dl;")
    finally:
        con.close()

    return DuckLakeFixture(
        catalog_path=catalog_path,
        data_dir=data_dir,
        uri_prefix=attach_uri,
        attach_uri=attach_uri,
        snaps=snaps,
        snap_times=snap_times,
    )


def build_ducklake_1_0_sqlite_fixture(base_dir: Path) -> DuckLakeFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "v10.sqlite"
    attach_uri = f"ducklake:sqlite:{catalog_path}"
    snaps: dict[str, int] = {}
    snap_times: dict[int, str] = {}

    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_attach}' AS dl "
            f"(DATA_PATH '{esc_data}', DATA_INLINING_ROW_LIMIT 10);"
        )
        con.execute("CREATE TABLE dl.items (id BIGINT, val INT, label VARCHAR);")
        snaps["created"], _ = current_snap(con, "dl")

        con.execute("INSERT INTO dl.items VALUES (1, 10, 'one'), (2, 20, 'two');")
        sid2, ts2 = current_snap(con, "dl")
        snaps["inlined"] = sid2
        snap_times[sid2] = ts2

        con.execute(
            "INSERT INTO dl.items SELECT i, i * 10, 'p_' || i FROM range(3, 21) t(i);"
        )
        sid3, ts3 = current_snap(con, "dl")
        snaps["parquet"] = sid3
        snap_times[sid3] = ts3

        con.execute("UPDATE dl.items SET val = 200 WHERE id = 2;")
        con.execute("DELETE FROM dl.items WHERE id IN (5, 6);")
        sid4, ts4 = current_snap(con, "dl")
        snaps["updated_deleted"] = sid4
        snap_times[sid4] = ts4

        con.execute("DETACH dl;")
    finally:
        con.close()

    # Verified DuckLake 1.0 downgrade recipe readable by DuckDB v2.0.1 (READ_ONLY)
    sq = sqlite3.connect(catalog_path)
    try:
        sq.executescript(
            """
            UPDATE ducklake_metadata SET value = '1.0' WHERE key = 'version';
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_row_id TO row_id;
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_begin_snapshot TO begin_snapshot;
            ALTER TABLE ducklake_inlined_data_1_1 RENAME COLUMN _ducklake_end_snapshot TO end_snapshot;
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

    return DuckLakeFixture(
        catalog_path=catalog_path,
        data_dir=data_dir,
        uri_prefix=attach_uri,
        attach_uri=attach_uri,
        snaps=snaps,
        snap_times=snap_times,
    )


def build_ducklake_encrypted_fixture(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "enc.sqlite"
    attach_uri = f"ducklake:sqlite:{catalog_path}"
    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_attach}' AS enc (DATA_PATH '{esc_data}', ENCRYPTED);"
        )
        con.execute("CREATE TABLE enc.items (id BIGINT, secret VARCHAR);")
        con.execute("INSERT INTO enc.items SELECT i, 's' || i FROM range(1, 20) t(i);")
        con.execute("DETACH enc;")
    finally:
        con.close()
    return catalog_path


def build_ducklake_keyless_fixture(base_dir: Path) -> DuckLakeFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = base_dir / "keyless.sqlite"
    attach_uri = f"ducklake:sqlite:{catalog_path}"
    snaps: dict[str, int] = {}
    snap_times: dict[int, str] = {}

    con = open_ducklake_con()
    try:
        esc_attach = attach_uri.replace("'", "''")
        esc_data = f"{data_dir}/".replace("'", "''")
        con.execute(
            f"ATTACH '{esc_attach}' AS dl "
            f"(DATA_PATH '{esc_data}', DATA_INLINING_ROW_LIMIT 10);"
        )
        con.execute("CREATE TABLE dl.events (event_type VARCHAR, payload DOUBLE);")
        snaps["created"], _ = current_snap(con, "dl")

        con.execute(
            "INSERT INTO dl.events VALUES ('click', 1.0), ('view', 2.0), ('buy', 9.5);"
        )
        sid2, ts2 = current_snap(con, "dl")
        snaps["v1"] = sid2
        snap_times[sid2] = ts2

        # Update row with payload = 2.0 -> 2.5 (same _ducklake_row_id, modified value!)
        con.execute("UPDATE dl.events SET payload = 2.5 WHERE event_type = 'view';")
        con.execute("INSERT INTO dl.events VALUES ('refund', -1.0);")
        sid3, ts3 = current_snap(con, "dl")
        snaps["v2"] = sid3
        snap_times[sid3] = ts3

        # Add larger batch + delete + compact
        con.execute(
            "INSERT INTO dl.events "
            "SELECT 'ev_' || (i % 5), i::DOUBLE FROM range(1, 20) t(i);"
        )
        sid4, ts4 = current_snap(con, "dl")
        snaps["v3"] = sid4
        snap_times[sid4] = ts4

        con.execute("DELETE FROM dl.events WHERE payload = 5.0;")
        con.execute("CALL ducklake_merge_adjacent_files('dl');")
        sid5, ts5 = current_snap(con, "dl")
        snaps["v4"] = sid5
        snap_times[sid5] = ts5

        con.execute("DETACH dl;")
    finally:
        con.close()

    return DuckLakeFixture(
        catalog_path=catalog_path,
        data_dir=data_dir,
        uri_prefix=attach_uri,
        attach_uri=attach_uri,
        snaps=snaps,
        snap_times=snap_times,
    )


# ---------------------------------------------------------------------------
# DuckDB SQL Differential Oracles
# ---------------------------------------------------------------------------


def _q_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _parquet_relation_sql(path: Path) -> str:
    if path.is_dir():
        glob_str = str(path / "*.parquet").replace("'", "''")
    else:
        glob_str = str(path).replace("'", "''")
    return f"read_parquet('{glob_str}')"


def _describe_relation(con: duckdb.DuckDBPyConnection, rel_sql: str) -> dict[str, str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {rel_sql}").fetchall()
    return {str(r[0]): str(r[1]) for r in rows}


def _norm_expr(
    col_sql: str,
    this_type: str | None,
    other_type: str | None,
    *,
    coerce_naive_utc: bool = False,
) -> str:
    t_this = (this_type or "").upper()
    t_other = (other_type or "").upper()
    t_any = t_this or t_other
    if t_any.startswith("MAP("):
        return f"list_sort(map_entries({col_sql}))"
    if t_any in ("FLOAT", "REAL"):
        return f"({col_sql} + 0.0::FLOAT)"
    if t_any == "DOUBLE":
        return f"({col_sql} + 0.0::DOUBLE)"
    if coerce_naive_utc and t_this == "TIMESTAMP" and "WITH TIME ZONE" in t_other:
        return f"({col_sql})::TIMESTAMPTZ"
    return col_sql


def _run_differential_sql(
    con: duckdb.DuckDBPyConnection,
    left_rel_sql: str,
    right_rel_sql: str,
    keys: list[str],
    *,
    ignore_columns: set[str] | None = None,
    renames: dict[str, str] | None = None,
    schema_mode: str = "evolve",
    coerce_naive_utc: bool = False,
    left_defaults: dict[str, str] | None = None,
    right_defaults: dict[str, str] | None = None,
    left_col_ids: dict[str, int] | None = None,
    right_col_ids: dict[str, int] | None = None,
) -> OracleDiff:
    ignore = set(ignore_columns or ())
    rename_map = dict(renames or {})  # right_col -> left_col
    l_def = dict(left_defaults or {})
    r_def = dict(right_defaults or {})

    l_cols_raw = _describe_relation(con, left_rel_sql)
    r_cols_raw = _describe_relation(con, right_rel_sql)

    l_active = {k: v for k, v in l_cols_raw.items() if k not in ignore}
    r_active = [
        (r_name, r_type)
        for r_name, r_type in r_cols_raw.items()
        if r_name not in ignore and rename_map.get(r_name, r_name) not in ignore
    ]

    l_name_by_id: dict[int, str] = {}
    if left_col_ids:
        for l_name, cid in left_col_ids.items():
            if l_name in l_active:
                l_name_by_id[cid] = l_name

    matched_left: set[str] = set()
    matched_right: set[str] = set()
    # Each matched entry: [canon_name, l_name, l_type, r_name, r_type]
    matched_pairs: list[list[str]] = []
    right_only: list[tuple[str, str, str]] = []

    # Phase 1: Explicit --rename overrides take precedence over column_id.
    for r_name, r_type in r_active:
        if r_name not in rename_map:
            continue
        mapped = rename_map[r_name]
        if mapped in l_active and mapped not in matched_left:
            matched_left.add(mapped)
            matched_right.add(r_name)
            matched_pairs.append([mapped, mapped, l_active[mapped], r_name, r_type])

    # Phase 2: column_id / field_id matching for remaining unmatched right columns.
    for r_name, r_type in r_active:
        if r_name in matched_right or r_name in rename_map:
            continue
        cid = right_col_ids.get(r_name) if right_col_ids else None
        l_match = l_name_by_id.get(cid) if cid is not None else None
        if l_match is not None and l_match not in matched_left:
            matched_left.add(l_match)
            matched_right.add(r_name)
            matched_pairs.append([l_match, l_match, l_active[l_match], r_name, r_type])

    # Phase 3: Exact name matching for remaining unmatched right columns.
    for r_name, r_type in r_active:
        if r_name in matched_right:
            continue
        mapped = rename_map.get(r_name, r_name)
        if mapped in l_active and mapped not in matched_left:
            matched_left.add(mapped)
            matched_right.add(r_name)
            matched_pairs.append([mapped, mapped, l_active[mapped], r_name, r_type])
        else:
            right_only.append((mapped, r_name, r_type))

    # Disambiguate canon_name collisions (e.g. RENAME name -> old_name; ADD COLUMN name).
    right_only_names = {c for c, _, _ in right_only}
    used_names = set(right_only_names)
    for pair in matched_pairs:
        if not (pair[1] != pair[3] and pair[0] in right_only_names):
            used_names.add(pair[0])
    for pair in matched_pairs:
        if pair[1] != pair[3] and pair[0] in right_only_names:
            base = f"{pair[1]}->{pair[3]}"
            cand = base
            suffix = 2
            while cand in used_names or cand in l_active:
                cand = f"{base}#{suffix}"
                suffix += 1
            used_names.add(cand)
            pair[0] = cand

    left_only = [
        (l_name, l_name, l_type)
        for l_name, l_type in l_active.items()
        if l_name not in matched_left
    ]

    key_set = set(keys)
    matched_by_key: dict[str, list[str]] = {}
    for pair in matched_pairs:
        matched_by_key[pair[1]] = pair
        matched_by_key[pair[0]] = pair

    l_select_parts = ["1 AS __ld_l_present"]
    r_select_parts = ["1 AS __ld_r_present"]

    key_aliases: list[str] = []
    val_entries: list[tuple[str, str]] = []

    for idx, k in enumerate(keys):
        alias = f"__ld_k_{idx}"
        key_aliases.append(alias)
        pair = matched_by_key.get(k)
        if pair is not None:
            _, l_name, lt_k, r_name, rt_k = pair
            l_k_expr = _norm_expr(
                _q_ident(l_name), lt_k, rt_k, coerce_naive_utc=coerce_naive_utc
            )
            r_k_expr = _norm_expr(
                _q_ident(r_name), rt_k, lt_k, coerce_naive_utc=coerce_naive_utc
            )
        else:
            qk = _q_ident(k)
            lt_k = l_active.get(k)
            rt_k = r_cols_raw.get(k)
            l_k_expr = (
                _norm_expr(qk, lt_k, rt_k, coerce_naive_utc=coerce_naive_utc)
                if k in l_active
                else qk
            )
            r_k_expr = (
                _norm_expr(qk, rt_k, lt_k, coerce_naive_utc=coerce_naive_utc)
                if k in r_cols_raw
                else qk
            )
        l_select_parts.append(f"{l_k_expr} AS {alias}")
        r_select_parts.append(f"{r_k_expr} AS {alias}")

    val_idx = 0
    for canon, l_name, lt, r_name, rt in matched_pairs:
        if l_name in key_set or canon in key_set:
            continue
        alias = f"__ld_v_{val_idx}"
        val_idx += 1
        val_entries.append((alias, canon))
        l_base = _norm_expr(_q_ident(l_name), lt, rt, coerce_naive_utc=coerce_naive_utc)
        r_base = _norm_expr(_q_ident(r_name), rt, lt, coerce_naive_utc=coerce_naive_utc)
        l_select_parts.append(f"{l_base} AS {alias}")
        r_select_parts.append(f"{r_base} AS {alias}")

    if schema_mode != "intersect":
        for canon, r_name, rt in right_only:
            if canon in key_set and canon not in matched_by_key:
                continue
            alias = f"__ld_v_{val_idx}"
            val_idx += 1
            val_entries.append((alias, canon))
            default_expr = l_def.get(r_name, l_def.get(canon, "NULL"))
            l_base = f"CAST({default_expr} AS {rt})" if rt else default_expr
            l_base = _norm_expr(l_base, rt, rt, coerce_naive_utc=coerce_naive_utc)
            r_base = _norm_expr(
                _q_ident(r_name), rt, None, coerce_naive_utc=coerce_naive_utc
            )
            l_select_parts.append(f"{l_base} AS {alias}")
            r_select_parts.append(f"{r_base} AS {alias}")

        for canon, l_name, lt in left_only:
            if canon in key_set and canon not in matched_by_key:
                continue
            alias = f"__ld_v_{val_idx}"
            val_idx += 1
            val_entries.append((alias, canon))
            l_base = _norm_expr(
                _q_ident(l_name), lt, None, coerce_naive_utc=coerce_naive_utc
            )
            default_expr = r_def.get(l_name, r_def.get(canon, "NULL"))
            r_base = f"CAST({default_expr} AS {lt})" if lt else default_expr
            r_base = _norm_expr(r_base, lt, lt, coerce_naive_utc=coerce_naive_utc)
            l_select_parts.append(f"{l_base} AS {alias}")
            r_select_parts.append(f"{r_base} AS {alias}")

    val_aliases = [alias for alias, _ in val_entries]
    all_aliases = [*key_aliases, *val_aliases]
    all_cols_sql = ", ".join(all_aliases)
    key_part_sql = ", ".join(key_aliases)
    order_rem_sql = (
        ", ".join(f"{a} ASC NULLS FIRST" for a in val_aliases) if val_aliases else "1"
    )

    exact_join_conds = [f"l.{a} IS NOT DISTINCT FROM r.{a}" for a in all_aliases]
    exact_join_conds.append("l.__ld_exact_occ = r.__ld_exact_occ")
    exact_join_sql = " AND ".join(exact_join_conds)

    unmatched_proj = [
        "l.__ld_l_present AS __ld_l_present",
        "r.__ld_r_present AS __ld_r_present",
    ]
    l_rem_proj = ["1 AS __ld_l_present"]
    r_rem_proj = ["1 AS __ld_r_present"]
    for idx, alias in enumerate(all_aliases):
        la = f"__ld_l_{idx}"
        ra = f"__ld_r_{idx}"
        unmatched_proj.append(f"l.{alias} AS {la}")
        unmatched_proj.append(f"r.{alias} AS {ra}")
        l_rem_proj.append(f"{la} AS {alias}")
        r_rem_proj.append(f"{ra} AS {alias}")

    join_conds = [f"l.{ak} IS NOT DISTINCT FROM r.{ak}" for ak in key_aliases]
    join_conds.append("l.__ld_occ = r.__ld_occ")
    join_sql = " AND ".join(join_conds)

    if val_aliases:
        diff_preds = [f"(l.{a} IS DISTINCT FROM r.{a})" for a in val_aliases]
        any_diff_sql = " OR ".join(diff_preds)
    else:
        any_diff_sql = "FALSE"

    col_mod_selects = [
        f"count(*) FILTER (WHERE l.__ld_l_present IS NOT NULL AND r.__ld_r_present IS NOT NULL "
        f"AND (l.{a} IS DISTINCT FROM r.{a}))"
        for a in val_aliases
    ]
    extra_cols_sql = (", " + ", ".join(col_mod_selects)) if col_mod_selects else ""

    query = f"""
    WITH
      l_norm AS (SELECT {", ".join(l_select_parts)} FROM {left_rel_sql}),
      r_norm AS (SELECT {", ".join(r_select_parts)} FROM {right_rel_sql}),
      l_exact AS (
        SELECT *, row_number() OVER (PARTITION BY {all_cols_sql} ORDER BY 1) AS __ld_exact_occ
        FROM l_norm
      ),
      r_exact AS (
        SELECT *, row_number() OVER (PARTITION BY {all_cols_sql} ORDER BY 1) AS __ld_exact_occ
        FROM r_norm
      ),
      exact_unmatched AS (
        SELECT {", ".join(unmatched_proj)}
        FROM l_exact l
        FULL OUTER JOIN r_exact r ON {exact_join_sql}
        WHERE l.__ld_l_present IS NULL OR r.__ld_r_present IS NULL
      ),
      l_rem AS (
        SELECT {", ".join(l_rem_proj)},
          row_number() OVER (PARTITION BY {key_part_sql} ORDER BY {order_rem_sql}) AS __ld_occ
        FROM exact_unmatched
        WHERE __ld_l_present IS NOT NULL
      ),
      r_rem AS (
        SELECT {", ".join(r_rem_proj)},
          row_number() OVER (PARTITION BY {key_part_sql} ORDER BY {order_rem_sql}) AS __ld_occ
        FROM exact_unmatched
        WHERE __ld_r_present IS NOT NULL
      )
    SELECT
      count(*) FILTER (WHERE l.__ld_l_present IS NULL AND r.__ld_r_present IS NOT NULL) AS added,
      count(*) FILTER (WHERE r.__ld_r_present IS NULL AND l.__ld_l_present IS NOT NULL) AS removed,
      count(*) FILTER (WHERE l.__ld_l_present IS NOT NULL AND r.__ld_r_present IS NOT NULL AND ({any_diff_sql})) AS modified,
      (SELECT count(*) FROM l_norm) AS left_rows,
      (SELECT count(*) FROM r_norm) AS right_rows
      {extra_cols_sql}
    FROM l_rem l
    FULL OUTER JOIN r_rem r ON {join_sql};
    """
    row = con.execute(query).fetchone()
    assert row is not None
    col_mods = {
        canon: int(row[5 + idx])
        for idx, (_, canon) in enumerate(val_entries)
        if int(row[5 + idx]) > 0
    }
    return OracleDiff(
        added=int(row[0]),
        removed=int(row[1]),
        modified=int(row[2]),
        left_rows=int(row[3]),
        right_rows=int(row[4]),
        col_mod_counts=col_mods,
    )


def compute_parquet_oracle(
    left_path: Path,
    right_path: Path,
    keys: list[str],
    *,
    ignore_columns: set[str] | None = None,
    renames: dict[str, str] | None = None,
    schema_mode: str = "evolve",
    coerce_naive_utc: bool = False,
) -> OracleDiff:
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC';")
        return _run_differential_sql(
            con,
            _parquet_relation_sql(left_path),
            _parquet_relation_sql(right_path),
            keys,
            ignore_columns=ignore_columns,
            renames=renames,
            schema_mode=schema_mode,
            coerce_naive_utc=coerce_naive_utc,
        )
    finally:
        con.close()


def _format_initial_default_sql(val: str, col_type: str) -> str:
    t = col_type.lower()
    if t in ("boolean", "bool"):
        return "TRUE" if val.lower() in ("true", "1", "t") else "FALSE"
    if any(
        k in t
        for k in ("int", "bigint", "smallint", "tinyint", "decimal", "float", "double")
    ):
        return val
    escaped = val.replace("'", "''")
    return f"'{escaped}'"


def _sqlite_path_from_uri(attach_uri: str) -> str:
    if attach_uri.startswith("ducklake:sqlite:"):
        return attach_uri.removeprefix("ducklake:sqlite:")
    if attach_uri.startswith("sqlite:"):
        return attach_uri.removeprefix("sqlite:")
    if attach_uri.endswith((".sqlite", ".sqlite3", ".db")):
        return attach_uri
    raise ValueError(
        f"Unsupported non-SQLite DuckLake URI for oracle defaults: {attach_uri!r}"
    )


def _split_ducklake_table_name(table_name: str) -> tuple[str, str]:
    if "." in table_name:
        schema_name, tbl_name = table_name.split(".", 1)
        return schema_name, tbl_name
    return "main", table_name


def _resolve_ducklake_snap_id(
    con: duckdb.DuckDBPyConnection, snap: int | str | None
) -> int:
    if isinstance(snap, int):
        return snap
    if snap is None:
        row = con.execute(
            "SELECT snapshot_id FROM ducklake_snapshots('dl') "
            "ORDER BY snapshot_id DESC LIMIT 1;"
        ).fetchone()
    else:
        esc_ts = snap.replace("'", "''")
        row = con.execute(
            f"SELECT snapshot_id FROM ducklake_snapshots('dl') "
            f"WHERE snapshot_time <= TIMESTAMPTZ '{esc_ts}' "
            f"ORDER BY snapshot_id DESC LIMIT 1;"
        ).fetchone()
    if row is None:
        raise ValueError(f"Could not resolve DuckLake snapshot: {snap!r}")
    return int(row[0])


def _extract_ducklake_columns_by_id(
    attach_uri: str, snap_id: int, table_name: str
) -> dict[int, str]:
    sqlite_path = _sqlite_path_from_uri(attach_uri)
    schema_name, tbl_name = _split_ducklake_table_name(table_name)
    sq = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        cur = sq.execute(
            "SELECT c.column_id, c.column_name "
            "FROM ducklake_column c "
            "JOIN ducklake_table t ON c.table_id = t.table_id "
            "JOIN ducklake_schema s ON t.schema_id = s.schema_id "
            "WHERE s.schema_name = ? AND t.table_name = ? "
            "AND s.begin_snapshot <= ? AND (s.end_snapshot IS NULL OR s.end_snapshot > ?) "
            "AND t.begin_snapshot <= ? AND (t.end_snapshot IS NULL OR t.end_snapshot > ?) "
            "AND c.begin_snapshot <= ? AND (c.end_snapshot IS NULL OR c.end_snapshot > ?) "
            "AND c.parent_column IS NULL;",
            (
                schema_name,
                tbl_name,
                snap_id,
                snap_id,
                snap_id,
                snap_id,
                snap_id,
                snap_id,
            ),
        )
        return {int(col_id): str(name) for col_id, name in cur.fetchall()}
    finally:
        sq.close()


def _extract_ducklake_initial_defaults(
    attach_uri: str, snap_id: int | None, *, table_name: str | None = None
) -> dict[str, str]:
    """Read column initial_defaults from SQLite DuckLake catalog for schema-evolve parity."""
    defaults: dict[str, str] = {}
    sqlite_path = _sqlite_path_from_uri(attach_uri)

    sq = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        if table_name is not None:
            schema_name, tbl_name = _split_ducklake_table_name(table_name)
            if snap_id is None:
                cur = sq.execute(
                    "SELECT c.column_name, c.column_type, c.initial_default "
                    "FROM ducklake_column c "
                    "JOIN ducklake_table t ON c.table_id = t.table_id "
                    "JOIN ducklake_schema s ON t.schema_id = s.schema_id "
                    "WHERE s.schema_name = ? AND t.table_name = ? "
                    "AND s.end_snapshot IS NULL AND t.end_snapshot IS NULL "
                    "AND c.end_snapshot IS NULL "
                    "AND c.parent_column IS NULL "
                    "AND c.initial_default IS NOT NULL;",
                    (schema_name, tbl_name),
                )
            else:
                cur = sq.execute(
                    "SELECT c.column_name, c.column_type, c.initial_default "
                    "FROM ducklake_column c "
                    "JOIN ducklake_table t ON c.table_id = t.table_id "
                    "JOIN ducklake_schema s ON t.schema_id = s.schema_id "
                    "WHERE s.schema_name = ? AND t.table_name = ? "
                    "AND s.begin_snapshot <= ? AND (s.end_snapshot IS NULL OR s.end_snapshot > ?) "
                    "AND t.begin_snapshot <= ? AND (t.end_snapshot IS NULL OR t.end_snapshot > ?) "
                    "AND c.begin_snapshot <= ? AND (c.end_snapshot IS NULL OR c.end_snapshot > ?) "
                    "AND c.parent_column IS NULL "
                    "AND c.initial_default IS NOT NULL;",
                    (
                        schema_name,
                        tbl_name,
                        snap_id,
                        snap_id,
                        snap_id,
                        snap_id,
                        snap_id,
                        snap_id,
                    ),
                )
        elif snap_id is None:
            cur = sq.execute(
                "SELECT column_name, column_type, initial_default "
                "FROM ducklake_column WHERE end_snapshot IS NULL "
                "AND parent_column IS NULL "
                "AND initial_default IS NOT NULL;"
            )
        else:
            cur = sq.execute(
                "SELECT column_name, column_type, initial_default "
                "FROM ducklake_column "
                "WHERE begin_snapshot <= ? AND (end_snapshot IS NULL OR end_snapshot > ?) "
                "AND parent_column IS NULL "
                "AND initial_default IS NOT NULL;",
                (snap_id, snap_id),
            )
        for name, ctype, idef in cur.fetchall():
            defaults[str(name)] = _format_initial_default_sql(str(idef), str(ctype))
    finally:
        sq.close()
    return defaults


def _ducklake_rel_sql(
    table_name: str,
    snap: int | str | None,
    *,
    include_rowid: bool = False,
) -> str:
    at_clause = ""
    if isinstance(snap, int):
        at_clause = f" AT (VERSION => {snap})"
    elif isinstance(snap, str):
        esc_ts = snap.replace("'", "''")
        at_clause = f" AT (TIMESTAMP => TIMESTAMPTZ '{esc_ts}')"

    tbl_sql = ".".join(_q_ident(part) for part in table_name.split("."))
    cols = "rowid AS _ducklake_row_id, *" if include_rowid else "*"
    return f"(SELECT {cols} FROM dl.{tbl_sql}{at_clause})"


def compute_ducklake_oracle(
    attach_uri: str,
    left_snap: int | str | None,
    right_snap: int | str | None,
    *,
    table_name: str = "items",
    keys: list[str],
    ignore_columns: set[str] | None = None,
    renames: dict[str, str] | None = None,
    schema_mode: str = "evolve",
    coerce_naive_utc: bool = False,
) -> OracleDiff:
    ignore = set(ignore_columns or ())
    con = open_ducklake_con()
    try:
        esc = attach_uri.replace("'", "''")
        con.execute(f"ATTACH '{esc}' AS dl (READ_ONLY);")

        l_snap_id = _resolve_ducklake_snap_id(con, left_snap)
        r_snap_id = _resolve_ducklake_snap_id(con, right_snap)

        l_cols_by_id = _extract_ducklake_columns_by_id(
            attach_uri, l_snap_id, table_name
        )
        r_cols_by_id = _extract_ducklake_columns_by_id(
            attach_uri, r_snap_id, table_name
        )
        left_col_ids = {
            l_name: col_id
            for col_id, l_name in l_cols_by_id.items()
            if l_name not in ignore
        }
        right_col_ids = {
            r_name: col_id
            for col_id, r_name in r_cols_by_id.items()
            if r_name not in ignore
        }

        if schema_mode == "evolve":
            l_defaults = _extract_ducklake_initial_defaults(
                attach_uri, r_snap_id, table_name=table_name
            )
            r_defaults = _extract_ducklake_initial_defaults(
                attach_uri, l_snap_id, table_name=table_name
            )
        else:
            l_defaults = {}
            r_defaults = {}

        left_rel = _ducklake_rel_sql(table_name, left_snap)
        right_rel = _ducklake_rel_sql(table_name, right_snap)
        return _run_differential_sql(
            con,
            left_rel,
            right_rel,
            keys,
            ignore_columns=ignore_columns,
            renames=renames,
            schema_mode=schema_mode,
            coerce_naive_utc=coerce_naive_utc,
            left_defaults=l_defaults,
            right_defaults=r_defaults,
            left_col_ids=left_col_ids,
            right_col_ids=right_col_ids,
        )
    finally:
        con.close()


def compute_keyless_ducklake_oracle(
    attach_uri: str,
    left_snap: int | str | None,
    right_snap: int | str | None,
    *,
    table_name: str = "events",
    schema_mode: str = "evolve",
) -> OracleDiff:
    con = open_ducklake_con()
    try:
        esc = attach_uri.replace("'", "''")
        con.execute(f"ATTACH '{esc}' AS dl (READ_ONLY);")
        left_rel = _ducklake_rel_sql(table_name, left_snap, include_rowid=True)
        right_rel = _ducklake_rel_sql(table_name, right_snap, include_rowid=True)
        return _run_differential_sql(
            con,
            left_rel,
            right_rel,
            ["_ducklake_row_id"],
            schema_mode=schema_mode,
        )
    finally:
        con.close()


def compute_ducklake_vs_parquet_oracle(
    attach_uri: str,
    snap: int | str | None,
    parquet_path: Path,
    *,
    table_name: str = "items",
    keys: list[str],
    schema_mode: str = "evolve",
) -> OracleDiff:
    con = open_ducklake_con()
    try:
        esc = attach_uri.replace("'", "''")
        con.execute(f"ATTACH '{esc}' AS dl (READ_ONLY);")
        left_rel = _ducklake_rel_sql(table_name, snap)
        right_rel = _parquet_relation_sql(parquet_path)
        return _run_differential_sql(
            con, left_rel, right_rel, keys, schema_mode=schema_mode
        )
    finally:
        con.close()


def _oracle_norm_val(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val):
            return ("__nan__",)
        return 0.0 if val == 0.0 else val
    if isinstance(val, decimal.Decimal) and val.is_nan():
        return ("__nan__",)
    if isinstance(val, list):
        return [_oracle_norm_val(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_oracle_norm_val(x) for x in val)
    if isinstance(val, dict):
        return {k: _oracle_norm_val(v) for k, v in val.items()}
    return val


def _oracle_row_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(_oracle_norm_val(v) for v in row)


def compute_ducklake_table_changes_oracle(
    attach_uri: str,
    left_snap: int,
    right_snap: int,
    *,
    schema_name: str = "main",
    table_name: str = "items",
) -> tuple[int, int, int]:
    """Cross-check net (added, removed, modified) counts via DuckDB ducklake_table_changes."""
    if right_snap <= left_snap:
        return (0, 0, 0)
    con = open_ducklake_con()
    try:
        esc = attach_uri.replace("'", "''")
        con.execute(f"ATTACH '{esc}' AS dl (READ_ONLY);")
        rows = con.execute(
            "SELECT snapshot_id, rowid, change_type, * EXCLUDE (snapshot_id, rowid, change_type) "
            "FROM ducklake_table_changes('dl', ?, ?, ?, ?) "
            "ORDER BY snapshot_id, rowid;",
            [schema_name, table_name, left_snap + 1, right_snap],
        ).fetchall()
    finally:
        con.close()

    by_rowid: dict[int, list[tuple[str, tuple[Any, ...]]]] = {}
    for row in rows:
        rid = int(row[1])
        ctype = str(row[2])
        vals = tuple(row[3:])
        by_rowid.setdefault(rid, []).append((ctype, vals))

    added = 0
    removed = 0
    modified = 0
    for events in by_rowid.values():
        has_insert = any(ct == "insert" for ct, _ in events)
        has_delete = any(ct == "delete" for ct, _ in events)
        if has_insert and has_delete:
            continue
        if has_insert:
            added += 1
        elif has_delete:
            removed += 1
        else:
            preimages = [vals for ct, vals in events if ct == "update_preimage"]
            postimages = [vals for ct, vals in events if ct == "update_postimage"]
            if (
                preimages
                and postimages
                and _oracle_row_key(preimages[0]) != _oracle_row_key(postimages[-1])
            ):
                modified += 1
    return (added, removed, modified)


# ---------------------------------------------------------------------------
# Self-Test & Test Suite Runner
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="lakediff_e2e_") as td:
        root = Path(td)

        # 1. Parquet & DuckDB oracle sanity (including -0.0, NaN, Map)
        l_tbl, r_tbl = make_pk_tables(
            100, n_added=5, n_removed=4, n_modified=6, n_dups=2
        )
        lp = write_parquet(root / "l.parquet", l_tbl)
        rp = write_parquet(root / "r.parquet", r_tbl)
        od = compute_parquet_oracle(lp, rp, ["id"])
        assert od.counts == (5, 4, 6), f"Unexpected oracle counts: {od}"

        # 1b. Duplicate-PK multiset cancellation (['b','c'] vs ['a','b'] -> modified=1) & zero val_cols
        l_dup = write_parquet(
            root / "l_dup.parquet",
            pa.table(
                {
                    "id": pa.array([1, 1], type=pa.int64()),
                    "val": pa.array(["b", "c"], type=pa.string()),
                }
            ),
        )
        r_dup = write_parquet(
            root / "r_dup.parquet",
            pa.table(
                {
                    "id": pa.array([1, 1], type=pa.int64()),
                    "val": pa.array(["a", "b"], type=pa.string()),
                }
            ),
        )
        od_dup = compute_parquet_oracle(l_dup, r_dup, ["id"])
        assert od_dup.counts == (0, 0, 1), f"Unexpected dup oracle counts: {od_dup}"

        l_konly = write_parquet(
            root / "l_konly.parquet",
            pa.table({"id": pa.array([1, 1, 2], type=pa.int64())}),
        )
        r_konly = write_parquet(
            root / "r_konly.parquet",
            pa.table({"id": pa.array([1, 2, 2], type=pa.int64())}),
        )
        od_konly = compute_parquet_oracle(l_konly, r_konly, ["id"])
        assert od_konly.counts == (1, 1, 0), (
            f"Unexpected key-only oracle counts: {od_konly}"
        )

        # 2. PARE encrypted Parquet verification
        pare_p = write_encrypted_parquet_pare(root / "pare.parquet")
        assert pare_p.read_bytes()[:4] == b"PARE"

        # 3. DuckLake 1.1 .sqlite lifecycle, real DVs & oracle checks
        dl11 = build_ducklake_1_1_lifecycle(root / "dl11_sqlite")
        sq = sqlite3.connect(dl11.catalog_path)
        try:
            ver = sq.execute(
                "SELECT value FROM ducklake_metadata WHERE key = 'version';"
            ).fetchone()
            assert ver == ("1.1",), f"Unexpected DuckLake version: {ver}"
            dels = sq.execute(
                "SELECT format, footer_size, partial_max FROM ducklake_delete_file;"
            ).fetchall()
            assert any(r[0] == "puffin" and r[1] == 0 for r in dels), (
                f"Expected bare Puffin DV (footer_size=0), got {dels}"
            )
            assert any(r[0] == "puffin" and r[1] > 0 for r in dels), (
                f"Expected PFA1 Puffin DV (footer_size>0), got {dels}"
            )
            inlined_dels = sq.execute(
                "SELECT count(*) FROM ducklake_inlined_delete_1;"
            ).fetchone()
            assert inlined_dels and inlined_dels[0] >= 1
            merged = sq.execute(
                "SELECT count(*) FROM ducklake_data_file WHERE partial_max IS NOT NULL;"
            ).fetchone()
            assert merged and merged[0] >= 1
            mapped = sq.execute(
                "SELECT count(*) FROM ducklake_data_file WHERE mapping_id IS NOT NULL;"
            ).fetchone()
            assert mapped and mapped[0] >= 1
        finally:
            sq.close()

        od_dl = compute_ducklake_oracle(
            dl11.attach_uri,
            dl11.snaps["inlined_delete"],
            dl11.snaps["added_external"],
            keys=["id"],
        )
        assert od_dl.added > 0

        for left_lbl, right_lbl in (
            ("inlined_insert", "parquet_insert"),
            ("inlined_insert", "inlined_delete"),
            ("bare_puffin", "pfa1_puffin"),
            ("pfa1_puffin", "bare_puffin_file2"),
            ("merge_batch1", "merge_batch3"),
        ):
            sa = dl11.snaps[left_lbl]
            sb = dl11.snaps[right_lbl]
            od_pair = compute_ducklake_oracle(dl11.attach_uri, sa, sb, keys=["id"])
            tc_pair = compute_ducklake_table_changes_oracle(dl11.attach_uri, sa, sb)
            assert tc_pair == od_pair.counts, (
                f"ducklake_table_changes mismatch for {left_lbl}->{right_lbl}: "
                f"{tc_pair} != {od_pair.counts}"
            )

        # 4. Native DUCK-magic .ducklake builder (negative Unsupported fixture)
        nat_cat = build_native_ducklake_catalog(root / "dl11_native")
        assert nat_cat.read_bytes()[8:12] == b"DUCK"

        # 4b. Helper smoke tests (.snap hash-only & canonicalized_float_count)
        synth = {
            "summary": {"canonicalized_float_count": 3},
            "samples": [
                {
                    "kind": "removed",
                    "key": "hash:0xdeadbeef (snapshot hashes only; baseline file unavailable)",
                }
            ],
        }
        assert extract_canonicalized_float_count(synth) == 3
        assert has_removed_sample(synth)
        assert _oracle_row_key((1, float("nan"), -0.0)) == _oracle_row_key(
            (1, float("nan"), 0.0)
        )
        assert_snap_hash_only_removed(json.dumps(synth), synth, require_samples=True)

        # 5. Parquet delete file check
        pq_del = build_ducklake_parquet_delete_fixture(root / "dl_pq_del")
        od_pq_del = compute_ducklake_oracle(
            pq_del.attach_uri,
            pq_del.snaps["inserted"],
            pq_del.snaps["deleted"],
            keys=["id"],
        )
        assert od_pq_del.counts == (0, 4, 0)

        # 6. DuckLake 1.0 READ_ONLY attachable check
        dl10 = build_ducklake_1_0_sqlite_fixture(root / "dl10")
        od_v10 = compute_ducklake_oracle(
            dl10.attach_uri,
            dl10.snaps["inlined"],
            dl10.snaps["updated_deleted"],
            keys=["id"],
        )
        assert od_v10.counts == (16, 0, 1)

        # 7. Encrypted DuckLake check
        enc_db = build_ducklake_encrypted_fixture(root / "dl_enc")
        sq_enc = sqlite3.connect(enc_db)
        try:
            ev = sq_enc.execute(
                "SELECT value FROM ducklake_metadata WHERE key = 'encrypted';"
            ).fetchone()
            assert ev == ("true",)
        finally:
            sq_enc.close()

        # 8. Keyless DuckLake check
        kl = build_ducklake_keyless_fixture(root / "dl_keyless")
        od_kl = compute_keyless_ducklake_oracle(
            kl.attach_uri, kl.snaps["v1"], kl.snaps["v2"]
        )
        assert od_kl.counts == (1, 0, 1), f"Keyless oracle mismatch: {od_kl}"

        # 9. RENAME + ADD freed-name reuse oracle check (C1)
        reuse_dir = root / "dl_reuse"
        reuse_dir.mkdir(parents=True, exist_ok=True)
        reuse_data = reuse_dir / "data"
        reuse_data.mkdir()
        reuse_db = reuse_dir / "reuse.sqlite"
        reuse_uri = f"ducklake:sqlite:{reuse_db}"
        r_con = open_ducklake_con()
        try:
            r_con.execute(
                f"ATTACH '{reuse_uri}' AS dl (DATA_PATH '{reuse_data}/', DATA_INLINING_ROW_LIMIT 10);"
            )
            r_con.execute("CREATE TABLE dl.items (id BIGINT, name VARCHAR);")
            r_con.execute(
                "INSERT INTO dl.items SELECT i, 'n_' || i FROM range(1, 6) t(i);"
            )
            s_before, _ = current_snap(r_con, "dl")
            r_con.execute("ALTER TABLE dl.items RENAME COLUMN name TO old_name;")
            r_con.execute(
                "ALTER TABLE dl.items ADD COLUMN name VARCHAR DEFAULT 'fresh';"
            )
            r_con.execute("UPDATE dl.items SET name = 'changed' WHERE id = 1;")
            s_after, _ = current_snap(r_con, "dl")
            r_con.execute("DETACH dl;")
        finally:
            r_con.close()
        od_reuse = compute_ducklake_oracle(reuse_uri, s_before, s_after, keys=["id"])
        assert od_reuse.counts == (0, 0, 1), f"C1 reuse oracle mismatch: {od_reuse}"
        assert od_reuse.col_mod_counts == {"name": 1}, (
            f"C1 reuse col_mod_counts mismatch: {od_reuse}"
        )
        od_reuse_name_key = compute_ducklake_oracle(
            reuse_uri, s_before, s_after, keys=["name"]
        )
        assert od_reuse_name_key.counts == (0, 0, 1), (
            f"C1 reuse --key name oracle mismatch: {od_reuse_name_key}"
        )
        assert od_reuse_name_key.col_mod_counts == {"name": 1}, (
            f"C1 reuse --key name col_mod_counts mismatch: {od_reuse_name_key}"
        )
        od_reuse_compound = compute_ducklake_oracle(
            reuse_uri, s_before, s_after, keys=["id", "name"]
        )
        assert od_reuse_compound.counts == (0, 0, 1), (
            f"C1 reuse --key id,name oracle mismatch: {od_reuse_compound}"
        )
        assert od_reuse_compound.col_mod_counts == {"name": 1}, (
            f"C1 reuse --key id,name col_mod_counts mismatch: {od_reuse_compound}"
        )

    print(
        "e2e_harness self-test: PASS (all fixture builders & DuckDB SQL oracles verified)"
    )


def _load_tier_modules() -> None:
    if __name__ == "__main__":
        sys.modules.setdefault("e2e_harness", sys.modules[__name__])
    import test_tier1_features  # noqa: F401
    import test_tier2_boundaries  # noqa: F401
    import test_tier3_pairwise  # noqa: F401
    import test_tier4_scenarios  # noqa: F401
    import test_tier5_v07  # noqa: F401


def run_suite(tier: str, dry_run: bool, filter_substr: str = "") -> int:
    _load_tier_modules()

    if tier == "all" and not filter_substr:
        all_t = REGISTRY.all_tests()
        counts = {t: sum(1 for tc in all_t if tc.tier == t) for t in (1, 2, 3, 4, 5)}
        if counts != {1: 54, 2: 43, 3: 12, 4: 6, 5: 17}:
            raise AssertionError(
                f"Expected tier counts {{1: 54, 2: 43, 3: 12, 4: 6, 5: 17}}, got {counts}"
            )

    selected = REGISTRY.select(tier, filter_substr)
    if not selected:
        print(
            f"No tests matched tier={tier!r} filter={filter_substr!r}",
            file=sys.stderr,
        )
        return 1

    lakediff_bin = None if dry_run else resolve_lakediff_bin()
    if not dry_run and not lakediff_bin:
        print("error: lakediff binary not found", file=sys.stderr)
        return 2

    passed = 0
    failed = 0
    t_start = time.monotonic()

    for tc in selected:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="lakediff_e2e_") as td:
            ctx = RunContext(
                dry_run=dry_run,
                lakediff_bin=lakediff_bin,
                tmp_dir=Path(td),
            )
            try:
                tc.fn(ctx)
            except (
                AssertionError,
                ValueError,
                TypeError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
                duckdb.Error,
                pa.ArrowException,
                sqlite3.Error,
                json.JSONDecodeError,
            ) as exc:
                failed += 1
                dt = time.monotonic() - t0
                print(
                    f"[FAIL] {tc.test_id} ({tc.area}, {dt:.2f}s): {tc.description}\n"
                    f"       {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            else:
                passed += 1
                dt = time.monotonic() - t0
                mode_tag = "DRY-RUN" if dry_run else "PASS"
                print(
                    f"[{mode_tag}] {tc.test_id} ({tc.area}, {dt:.2f}s): {tc.description}"
                )

    total_dt = time.monotonic() - t_start
    print(
        f"\nSummary: {passed}/{len(selected)} passed, {failed} failed "
        f"(tier={tier}, dry_run={dry_run}, elapsed={total_dt:.2f}s)"
    )
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="lakediff E2E test harness")
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "5", "all"),
        default="all",
        help="Tier to execute",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build fixtures and execute DuckDB oracles without running lakediff",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Substring filter for test_id / area / description",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify fixture builders and DuckDB SQL oracles",
    )
    ns = parser.parse_args(argv)

    if ns.self_test:
        run_self_test()
        return 0

    return run_suite(ns.tier, ns.dry_run, ns.filter)


if __name__ == "__main__":
    raise SystemExit(main())
