#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pyarrow>=18.0.0",
# ]
# ///
"""Deterministic wide-blob, copied-dir, and 1-of-4-modified fixtures for lakediff M5 benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEFAULT_README_CACHE = Path(
    "/Volumes/Developer Drive/repo-radar/data/lake/releases/2026-12-03-owners-221755-2c2334/readme_cache.parquet"
)
WIDE_BLOB_ROWS = 3_000
WIDE_BLOB_BYTES_PER_ROW = 48_234  # ~138 MiB across 3,000 rows
MUTATE_INDICES = tuple(range(0, WIDE_BLOB_ROWS, WIDE_BLOB_ROWS // 10))[:10]


def default_out_dir() -> Path:
    tmp_root = os.environ.get("TMPDIR") or "/tmp"
    return Path(tmp_root) / "lakediff_benches"


def _make_blob_payload(row_idx: int, salt: str) -> str:
    digest = hashlib.blake2b(f"{salt}:{row_idx}".encode("utf-8"), digest_size=32).hexdigest()
    prefix = f"row={row_idx:05d};salt={salt};sha={digest};"
    # Tile pseudo-random ASCII chunk so each row is distinct (~48.2 KiB) and realistic.
    chunk = (
        f"[{digest[:16]}:{row_idx % 97:02d}] "
        "lakediff-wide-blob-streaming-benchmark-payload-segment-"
        f"{digest[16:48]}\n"
    )
    repeats = (WIDE_BLOB_BYTES_PER_ROW - len(prefix)) // len(chunk) + 1
    return (prefix + chunk * repeats)[:WIDE_BLOB_BYTES_PER_ROW]


def generate_wide_blob_pair(out_dir: Path) -> tuple[Path, Path]:
    wb_dir = out_dir / "wide_blob"
    wb_dir.mkdir(parents=True, exist_ok=True)
    base_path = wb_dir / "wide_blob_base.parquet"
    mut_path = wb_dir / "wide_blob_mut.parquet"

    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("category", pa.string(), nullable=False),
            pa.field("score", pa.float64(), nullable=True),
            pa.field("blob_text", pa.string(), nullable=False),
        ]
    )
    categories = ["alpha", "beta", "gamma", "delta"]
    ids = list(range(WIDE_BLOB_ROWS))
    cats = [categories[i % len(categories)] for i in ids]
    scores = [None if i % 17 == 0 else float(i) * 0.25 for i in ids]
    base_blobs = [_make_blob_payload(i, "base") for i in ids]

    base_table = pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "category": pa.array(cats, type=pa.string()),
            "score": pa.array(scores, type=pa.float64()),
            "blob_text": pa.array(base_blobs, type=pa.string()),
        },
        schema=schema,
    )

    mut_scores = list(scores)
    mut_blobs = list(base_blobs)
    for idx in MUTATE_INDICES:
        mut_scores[idx] = -999.5 if mut_scores[idx] is None else mut_scores[idx] + 10.5
        mut_blobs[idx] = _make_blob_payload(idx, "mutated")

    mut_table = pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "category": pa.array(cats, type=pa.string()),
            "score": pa.array(mut_scores, type=pa.float64()),
            "blob_text": pa.array(mut_blobs, type=pa.string()),
        },
        schema=schema,
    )

    for path, table in ((base_path, base_table), (mut_path, mut_table)):
        pq.write_table(
            table,
            path,
            row_group_size=WIDE_BLOB_ROWS,
            compression="zstd",
            use_dictionary=["id", "category", "score"],
            write_statistics=True,
            write_page_index=True,
        )

    return base_path, mut_path


def generate_readme_cache_mut(src_path: Path, out_dir: Path) -> Path | None:
    if not src_path.is_file():
        print(f"Skipping readme_cache_mut.parquet (source missing: {src_path})")
        return None

    out_path = out_dir / "readme_cache_mut.parquet"
    pf = pq.ParquetFile(src_path)
    schema = pf.schema_arrow
    writer = pq.ParquetWriter(
        out_path,
        schema,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
        write_page_index=True,
    )
    mutated_total = 0
    try:
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx)
            if rg_idx == 0 and tbl.num_rows > 0:
                target_rows = list(range(0, min(tbl.num_rows, 100), 10))[:10]
                col_idx = schema.get_field_index("readme_struct_score")
                scores = tbl.column(col_idx).to_pylist()
                md_idx = schema.get_field_index("sanitized_markdown")
                mds = tbl.column(md_idx).to_pylist()
                for r in target_rows:
                    scores[r] = float(scores[r]) + 1.0
                    mds[r] = f"{mds[r]}\n<!-- lakediff-mut-{r} -->"
                    mutated_total += 1
                tbl = tbl.set_column(
                    col_idx,
                    schema.field(col_idx),
                    pa.array(scores, type=schema.field(col_idx).type),
                )
                tbl = tbl.set_column(
                    md_idx,
                    schema.field(md_idx),
                    pa.array(mds, type=schema.field(md_idx).type),
                )
            writer.write_table(tbl, row_group_size=tbl.num_rows)
    finally:
        writer.close()

    print(f"Generated {out_path} ({mutated_total} rows mutated)")
    return out_path


def generate_10m_variants(out_dir: Path) -> None:
    scale_dir = out_dir / "10m"
    left_dir = scale_dir / "left"
    if not left_dir.is_dir():
        raise FileNotFoundError(
            f"10m/left directory missing at {left_dir}; run benches/generate_fixtures.py --scales 10m first"
        )

    left_copy = scale_dir / "left_copy"
    if left_copy.exists():
        shutil.rmtree(left_copy)
    shutil.copytree(left_dir, left_copy)
    print(f"Generated {left_copy} (distinct inodes copy of left)")

    mod_dir = scale_dir / "one_of_four_mod"
    if mod_dir.exists():
        shutil.rmtree(mod_dir)
    mod_dir.mkdir(parents=True, exist_ok=True)

    for part_idx in (1, 2, 3):
        name = f"part-{part_idx:03d}.parquet"
        shutil.copy2(left_dir / name, mod_dir / name)

    src_part0 = left_dir / "part-000.parquet"
    dst_part0 = mod_dir / "part-000.parquet"
    pf = pq.ParquetFile(src_part0)
    schema = pf.schema_arrow
    writer = pq.ParquetWriter(
        dst_part0,
        schema,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
        write_page_index=True,
    )
    try:
        seq_idx = schema.get_field_index("event_seq")
        id_idx = schema.get_field_index("id")
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx)
            if rg_idx == 0 and tbl.num_rows > 0:
                is_row0 = pc.equal(tbl.column(id_idx), pa.scalar(0, pa.int64()))
                new_seq = pc.if_else(
                    is_row0,
                    pc.add(tbl.column(seq_idx), pa.scalar(1, pa.int64())),
                    tbl.column(seq_idx),
                )
                tbl = tbl.set_column(seq_idx, schema.field(seq_idx), new_seq)
            writer.write_table(tbl, row_group_size=tbl.num_rows)
    finally:
        writer.close()

    print(f"Generated {mod_dir} (part-001..003 copied, part-000 id=0 modified)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic wide-blob and 10m pruning fixtures for lakediff M5 benchmarks."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir(),
        help="Output benchmark root directory (default: $TMPDIR/lakediff_benches or /tmp/lakediff_benches)",
    )
    parser.add_argument(
        "--readme-cache",
        type=Path,
        default=DEFAULT_README_CACHE,
        help="Optional path to repo-radar readme_cache.parquet",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_path, mut_path = generate_wide_blob_pair(out_dir)
    print(f"Generated {base_path} & {mut_path}")
    generate_readme_cache_mut(args.readme_cache, out_dir)
    generate_10m_variants(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
