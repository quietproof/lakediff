#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pyarrow>=18.0.0",
# ]
# ///
"""Deterministic 15-column Parquet diff fixture generator for lakediff M5 benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SCALES: dict[str, int] = {
    "1m": 1_000_000,
    "2.2m": 2_200_000,
    "2.45m": 2_450_000,
    "2.6m": 2_600_000,
    "10m": 10_000_000,
    "100m": 100_000_000,
}

DEFAULT_SCALES: tuple[str, ...] = ("1m", "2.2m", "2.45m", "2.6m", "10m")
DEFAULT_FILES_PER_SIDE = 4
DEFAULT_ROW_GROUP_SIZE = 100_000
DEFAULT_CHUNK_SIZE = 100_000
DEFAULT_SEED = 20261204

SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("tenant_id", pa.int32(), nullable=False),
        pa.field("event_seq", pa.int64(), nullable=False),
        pa.field("flag_code", pa.int16(), nullable=False),
        pa.field("score", pa.float64(), nullable=True),
        pa.field("ratio", pa.float32(), nullable=False),
        pa.field("amount", pa.decimal128(18, 2), nullable=False),
        pa.field("is_active", pa.bool_(), nullable=False),
        pa.field("created_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("updated_at", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("region", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("currency", pa.string(), nullable=False),
        pa.field("payload_tag", pa.string(), nullable=True),
    ]
)

REGIONS = pa.array(["us-east", "us-west", "eu-central", "ap-south"], type=pa.string())
STATUSES = pa.array(["ok", "pending", "retry", "failed"], type=pa.string())
CATEGORIES = pa.array(["compute", "storage", "network", "auth"], type=pa.string())
CURRENCIES = pa.array(["USD", "EUR", "GBP", "JPY"], type=pa.string())
PAYLOAD_TAGS = pa.array([f"tag-{i:03d}" for i in range(1000)], type=pa.string())

# Base epoch: 2024-01-01T00:00:00Z in microseconds
BASE_TS_US = 1_704_067_200_000_000
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class DiffExpectation:
    left_rows: int
    right_rows: int
    expected_added: int
    expected_removed: int
    expected_modified: int


def default_out_dir() -> Path:
    tmp_root = os.environ.get("TMPDIR") or "/tmp"
    return Path(tmp_root) / "lakediff_benches"


def normalize_scales(raw_scales: list[str]) -> list[str]:
    resolved: list[str] = []
    for item in raw_scales:
        for token in item.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key not in SCALES:
                valid = ", ".join(SCALES.keys())
                raise ValueError(f"Unknown scale '{token}'. Valid scales: {valid}")
            if key not in resolved:
                resolved.append(key)
    if not resolved:
        raise ValueError("At least one scale must be specified.")
    return resolved


def compute_expectation(total_rows: int) -> DiffExpectation:
    # Deterministic diff profile per 200-row block:
    # - id % 200 == 0 -> removed from right, replaced by added id = id + total_rows (~0.5%)
    # - id % 200 in {1, 2} -> modified in right (~1.0%)
    removed = (total_rows + 199) // 200
    added = removed
    modified = 0
    for rem in (1, 2):
        if total_rows > rem:
            modified += ((total_rows - 1 - rem) // 200) + 1
    return DiffExpectation(
        left_rows=total_rows,
        right_rows=total_rows,
        expected_added=added,
        expected_removed=removed,
        expected_modified=modified,
    )


def _cf(name: str, *args: Any) -> pa.Array:
    return pc.call_function(name, list(args))


def _u64_mix(ids_u64: pa.Array, seed: int) -> pa.Array:
    c1 = pa.scalar((6364136223846793005 ^ seed) & MASK64 | 1, pa.uint64())
    c2 = pa.scalar((1442695040888963407 + seed) & MASK64, pa.uint64())
    h = _cf("bit_wise_xor", _cf("multiply", ids_u64, c1), c2)
    h = _cf("bit_wise_xor", h, _cf("shift_right", h, pa.scalar(30, pa.uint64())))
    h = _cf("multiply", h, pa.scalar(0xBF58476D1CE4E5B9, pa.uint64()))
    h = _cf("bit_wise_xor", h, _cf("shift_right", h, pa.scalar(27, pa.uint64())))
    return h


def _build_side_batch(
    orig_ids: pa.Array,
    *,
    is_right: bool,
    total_rows: int,
    seed: int,
) -> pa.RecordBatch:
    if is_right:
        mod200 = _cf("remainder", orig_ids, pa.scalar(200, pa.int64()))
        is_removed = _cf("equal", mod200, pa.scalar(0, pa.int64()))
        is_modified = _cf(
            "or",
            _cf("equal", mod200, pa.scalar(1, pa.int64())),
            _cf("equal", mod200, pa.scalar(2, pa.int64())),
        )
        row_ids = _cf(
            "if_else",
            is_removed,
            _cf("add", orig_ids, pa.scalar(total_rows, pa.int64())),
            orig_ids,
        )
    else:
        is_modified = None
        row_ids = orig_ids

    ids_u64 = pc.cast(row_ids, pa.uint64())
    h1 = _u64_mix(ids_u64, seed)
    h2 = _u64_mix(ids_u64, seed + 0x9E3779B9)

    tenant_id = pc.cast(
        _cf(
            "add",
            _cf("remainder", h1, pa.scalar(5000, pa.uint64())),
            pa.scalar(1, pa.uint64()),
        ),
        pa.int32(),
    )
    base_seq = pc.cast(
        _cf(
            "add",
            _cf("multiply", pc.cast(row_ids, pa.int64()), pa.scalar(3, pa.int64())),
            pc.cast(_cf("remainder", h1, pa.scalar(97, pa.uint64())), pa.int64()),
        ),
        pa.int64(),
    )
    flag_code = pc.cast(_cf("remainder", h2, pa.scalar(32000, pa.uint64())), pa.int16())

    score_raw = _cf(
        "divide",
        pc.cast(_cf("remainder", h1, pa.scalar(1_000_000, pa.uint64())), pa.float64()),
        pa.scalar(1000.0, pa.float64()),
    )
    score_null_mask = _cf(
        "equal",
        _cf("remainder", h2, pa.scalar(20, pa.uint64())),
        pa.scalar(0, pa.uint64()),
    )
    score = _cf("if_else", score_null_mask, pa.scalar(None, pa.float64()), score_raw)

    ratio_raw = _cf(
        "divide",
        pc.cast(_cf("remainder", h2, pa.scalar(10_000, pa.uint64())), pa.float32()),
        pa.scalar(10000.0, pa.float32()),
    )

    amount_base = pc.cast(
        _cf(
            "divide",
            pc.cast(
                _cf("remainder", h1, pa.scalar(10_000_000, pa.uint64())), pa.float64()
            ),
            pa.scalar(100.0, pa.float64()),
        ),
        pa.decimal128(18, 2),
    )

    is_active = _cf(
        "equal",
        _cf("remainder", h2, pa.scalar(2, pa.uint64())),
        pa.scalar(1, pa.uint64()),
    )

    created_offset_us = _cf(
        "multiply",
        pc.cast(_cf("remainder", h1, pa.scalar(31_536_000, pa.uint64())), pa.int64()),
        pa.scalar(1_000_000, pa.int64()),
    )
    created_at = pc.cast(
        _cf("add", pa.scalar(BASE_TS_US, pa.int64()), created_offset_us),
        pa.timestamp("us", tz="UTC"),
    )

    updated_delta_us = _cf(
        "multiply",
        pc.cast(_cf("remainder", h2, pa.scalar(86_400, pa.uint64())), pa.int64()),
        pa.scalar(1_000_000, pa.int64()),
    )
    updated_raw = pc.cast(
        _cf("add", pc.cast(created_at, pa.int64()), updated_delta_us),
        pa.timestamp("us", tz="UTC"),
    )
    updated_null_mask = _cf(
        "equal",
        _cf("remainder", h1, pa.scalar(50, pa.uint64())),
        pa.scalar(0, pa.uint64()),
    )
    updated_at = _cf(
        "if_else",
        updated_null_mask,
        pa.scalar(None, pa.timestamp("us", tz="UTC")),
        updated_raw,
    )

    reg_idx = _cf("remainder", h1, pa.scalar(4, pa.uint64()))
    stat_idx = _cf(
        "remainder",
        _cf("shift_right", h1, pa.scalar(8, pa.uint64())),
        pa.scalar(4, pa.uint64()),
    )
    cat_idx = _cf("remainder", h2, pa.scalar(4, pa.uint64()))
    cur_idx = _cf(
        "remainder",
        _cf("shift_right", h2, pa.scalar(8, pa.uint64())),
        pa.scalar(4, pa.uint64()),
    )
    tag_idx = _cf("remainder", h2, pa.scalar(1000, pa.uint64()))

    region = pc.take(REGIONS, reg_idx)
    status = pc.take(STATUSES, stat_idx)
    category = pc.take(CATEGORIES, cat_idx)
    currency = pc.take(CURRENCIES, cur_idx)
    tag_raw = pc.take(PAYLOAD_TAGS, tag_idx)
    tag_null_mask = _cf(
        "equal",
        _cf("remainder", h1, pa.scalar(20, pa.uint64())),
        pa.scalar(1, pa.uint64()),
    )
    payload_tag = _cf("if_else", tag_null_mask, pa.scalar(None, pa.string()), tag_raw)

    event_seq = base_seq
    ratio = ratio_raw
    amount = amount_base

    if is_right and is_modified is not None:
        # Guaranteed non-no-op mutation on modified rows across multiple column types
        event_seq = _cf(
            "if_else",
            is_modified,
            _cf("add", base_seq, pa.scalar(1, pa.int64())),
            base_seq,
        )
        score_mod = _cf(
            "if_else",
            _cf("is_null", score),
            pa.scalar(42.5, pa.float64()),
            _cf("add", score, pa.scalar(1.25, pa.float64())),
        )
        score = _cf("if_else", is_modified, score_mod, score)
        ratio = _cf(
            "if_else",
            is_modified,
            _cf("add", ratio_raw, pa.scalar(0.125, pa.float32())),
            ratio_raw,
        )
        amount_mod = pc.cast(
            _cf(
                "divide",
                pc.cast(
                    _cf(
                        "add",
                        _cf("remainder", h1, pa.scalar(10_000_000, pa.uint64())),
                        pa.scalar(150, pa.uint64()),
                    ),
                    pa.float64(),
                ),
                pa.scalar(100.0, pa.float64()),
            ),
            pa.decimal128(18, 2),
        )
        amount = _cf("if_else", is_modified, amount_mod, amount_base)
        is_active = _cf("if_else", is_modified, _cf("invert", is_active), is_active)
        stat_mod = pc.take(
            STATUSES,
            _cf(
                "remainder",
                _cf("add", stat_idx, pa.scalar(1, pa.uint64())),
                pa.scalar(4, pa.uint64()),
            ),
        )
        status = _cf("if_else", is_modified, stat_mod, status)

    columns: list[pa.Array] = [
        pc.cast(row_ids, pa.int64(), safe=False),
        tenant_id,
        event_seq,
        flag_code,
        score,
        ratio,
        amount,
        is_active,
        created_at,
        updated_at,
        region,
        status,
        category,
        currency,
        payload_tag,
    ]
    return pa.RecordBatch.from_arrays(columns, schema=SCHEMA)


def _schema_columns_metadata() -> list[dict[str, str]]:
    return [{"name": field.name, "type": str(field.type)} for field in SCHEMA]


def _manifest_matches(
    scale_dir: Path,
    scale_name: str,
    expectation: DiffExpectation,
    files_per_side: int,
    row_group_size: int,
    seed: int,
) -> bool:
    manifest_path = scale_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    expected_meta: dict[str, Any] = {
        "scale": scale_name,
        "left_rows": expectation.left_rows,
        "right_rows": expectation.right_rows,
        "expected_added": expectation.expected_added,
        "expected_removed": expectation.expected_removed,
        "expected_modified": expectation.expected_modified,
        "files_per_side": files_per_side,
        "row_group_size": row_group_size,
        "seed": seed,
        "columns": _schema_columns_metadata(),
    }
    for key, val in expected_meta.items():
        if data.get(key) != val:
            return False

    for side in ("left", "right"):
        side_dir = scale_dir / side
        for part_idx in range(files_per_side):
            part_file = side_dir / f"part-{part_idx:03d}.parquet"
            if not part_file.is_file() or part_file.stat().st_size == 0:
                return False
    return True


def _write_side(
    side_dir: Path,
    total_rows: int,
    files_per_side: int,
    row_group_size: int,
    chunk_size: int,
    seed: int,
    *,
    is_right: bool,
) -> None:
    if side_dir.exists():
        shutil.rmtree(side_dir)
    side_dir.mkdir(parents=True, exist_ok=True)

    base_per_file, remainder = divmod(total_rows, files_per_side)
    cursor = 0
    for part_idx in range(files_per_side):
        part_rows = base_per_file + (1 if part_idx < remainder else 0)
        part_start = cursor
        part_end = cursor + part_rows
        cursor = part_end
        out_path = side_dir / f"part-{part_idx:03d}.parquet"

        writer = pq.ParquetWriter(
            out_path,
            SCHEMA,
            compression="zstd",
            use_dictionary=True,
            write_statistics=True,
            write_page_index=True,
        )
        try:
            pos = part_start
            while pos < part_end:
                end = min(pos + chunk_size, part_end)
                orig_ids = pa.array(range(pos, end), type=pa.int64())
                batch = _build_side_batch(
                    orig_ids,
                    is_right=is_right,
                    total_rows=total_rows,
                    seed=seed,
                )
                writer.write_batch(batch, row_group_size=row_group_size)
                pos = end
        finally:
            writer.close()


def generate_scale(
    out_dir: Path,
    scale_name: str,
    files_per_side: int,
    row_group_size: int,
    chunk_size: int,
    seed: int,
    *,
    force: bool,
) -> dict[str, Any]:
    total_rows = SCALES[scale_name]
    expectation = compute_expectation(total_rows)
    scale_dir = out_dir / scale_name

    if not force and _manifest_matches(
        scale_dir,
        scale_name,
        expectation,
        files_per_side,
        row_group_size,
        seed,
    ):
        print(f"[fixtures] {scale_name}: up-to-date in {scale_dir} (skipping)")
        return json.loads((scale_dir / "manifest.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    scale_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = scale_dir / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    _write_side(
        scale_dir / "left",
        total_rows,
        files_per_side,
        row_group_size,
        chunk_size,
        seed,
        is_right=False,
    )
    _write_side(
        scale_dir / "right",
        total_rows,
        files_per_side,
        row_group_size,
        chunk_size,
        seed,
        is_right=True,
    )

    manifest: dict[str, Any] = {
        "scale": scale_name,
        "left_rows": expectation.left_rows,
        "right_rows": expectation.right_rows,
        "expected_added": expectation.expected_added,
        "expected_removed": expectation.expected_removed,
        "expected_modified": expectation.expected_modified,
        "files_per_side": files_per_side,
        "row_group_size": row_group_size,
        "seed": seed,
        "columns": _schema_columns_metadata(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(
        f"[fixtures] {scale_name}: generated {total_rows:,}x{len(SCHEMA)} "
        f"(+{expectation.expected_added:,}/-{expectation.expected_removed:,}/~{expectation.expected_modified:,}) "
        f"in {elapsed:.2f}s -> {scale_dir}"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic 15-column Parquet diff fixtures for lakediff benchmarks."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir(),
        help="Output directory for generated Parquet fixtures (default: ${TMPDIR:-/tmp}/lakediff_benches).",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        default=list(DEFAULT_SCALES),
        help="Scales to generate (1m, 2.2m, 2.45m, 2.6m, 10m; space or comma separated).",
    )
    parser.add_argument(
        "--files-per-side",
        type=int,
        default=DEFAULT_FILES_PER_SIDE,
        help=f"Parquet part files per side (default: {DEFAULT_FILES_PER_SIDE}).",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=DEFAULT_ROW_GROUP_SIZE,
        help=f"Parquet row group size (default: {DEFAULT_ROW_GROUP_SIZE}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Streaming batch size during generation (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate fixtures even if manifest.json and part files already match.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.files_per_side < 1:
        print("error: --files-per-side must be >= 1", file=sys.stderr)
        return 2
    if args.row_group_size < 1 or args.chunk_size < 1:
        print("error: --row-group-size and --chunk-size must be >= 1", file=sys.stderr)
        return 2

    try:
        scales = normalize_scales(args.scales)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for scale_name in scales:
        generate_scale(
            args.out_dir,
            scale_name,
            args.files_per_side,
            args.row_group_size,
            args.chunk_size,
            args.seed,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
