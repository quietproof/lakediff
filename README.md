# lakediff

`lakediff` is a single-binary Rust CLI for out-of-core Parquet diffing, DuckLake snapshot verification, ODCS data contracts, and embedding drift checks under a `128 MiB` memory cap.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/peak-rss-10m-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/peak-rss-10m-light.svg">
    <img alt="Peak RSS comparison on a 10M x 15 Parquet diff (log scale)" src="docs/assets/peak-rss-10m-light.svg">
  </picture>
</p>

See [BENCHMARKS.md](BENCHMARKS.md) for the full 5-run benchmark table, cold-start latency (`4.01 ms` median `--help`), threshold-boundary Peak RSS gates, hardware details, and tradeoffs.

## What it does

- **Bounded memory (`256MiB` default, `128MiB` CI-verified):** Enforces a 3-pool `MemoryBudget` (`25%` scan, `62.5%` state, `12.5%` headroom) using dense `32 B/row` `InFlightRecord` arrays, 1-bit visited bitsets, tiered batch sizing, and CRC-framed 256-way external radix spill with L2 sub-partitioning.
- **Tier 0 metadata and pruning:** Aligns schemas (`evolve`, `intersect`, `strict`, `PARQUET:field_id`, `--rename`, `Null + T` widening, `LossyNumeric` detection), checks `key_value_metadata` and `page_rss_hazard`, skips unchanged files and row groups via 4-gate content-verified pruning, skips unchanged pages via byte-exact `OffsetIndex` and `Sbbf` Bloom probing, and detects `PARE` encrypted files.
- **Tier 1 contracts and distribution drift:** Validates `contract.toml` and ODCS v3.2 YAML contracts (`not_null`, `unique`, `composite_unique`, `min`, `max`, `allowed_values`, `regex`, `row_count_min`, `row_count_max`, `max_null_rate`), profiles numeric and categorical drift via Welford, Apache DataSketches `KLL` (`PSI`, `KS`, `W1/sigma`), and `CPC` (`ndv` drift), and computes `sw2_64_rademacher` Sliced Wasserstein and 6-bit SimHash stitching drift (`cJSD`, `MI_corr`) for embedding columns.
- **Tier 2 primary-key and keyless diffs:** Computes 128-bit `XXH3` hashes with canonical normalization across encodings, timestamps, decimals, floats, and Parquet `VARIANT` (both unshredded and shredded), runs `--keyless` multiset diffs using an `80 KiB` IBLT fast path with exact spill fallback, evaluates `--vector-col` cosine and norm tolerances, writes bounded `.jsonl` or ZSTD `.parquet` triage packs, exports ZSTD diff Parquet files, and computes exact midpoint Shapley attribution and Top-25 transition matrices.
- **Snapshots, suites, CI outputs, and MCP:** Saves `24 B/row` `LKDFSNAP` `.snap` baselines for streaming `--against` diffs, scaffolds `suite.toml` and contracts with `lakediff init`, imports ODCS YAML with `lakediff import-odcs`, emits `term`, `json`, `markdown`, `agent-brief` (`<= 4096` bytes), and SARIF `2.1.0`, and exposes read-only tools over stdio via `lakediff mcp`.

## Architecture

```mermaid
flowchart LR
    Src["Parquet / Remote URI / DuckLake SQLite"] --> T0["Tier 0: Schema Alignment, KV Metadata, Pruning & OffsetIndex"]
    T0 --> T1["Tier 1: ODCS / TOML Contracts, KLL, CPC & SW2 Drift"]
    T0 --> T2["Tier 2: Canonical XXH3 Hashing & Out-of-Core Diff"]
    T2 --> Mem{"MemoryBudget: Scan 25% / State 62.5% / Headroom 12.5%"}
    Mem -- "Fits in State Pool" --> InMem["In-Memory Probe / 80 KiB IBLT"]
    Mem -- "Exceeds State Pool" --> Spill["256-Way CRC Radix Spill + L2"]
    InMem --> Hydrate["Phase 2 Sparse Hydration: Attribution, Shapley, Vector & Triage"]
    Spill --> Hydrate
    T1 --> Out["Outputs: Term, JSON, Markdown, SARIF 2.1.0, Agent Brief, Triage Pack & MCP"]
    Hydrate --> Out
```

## Benchmarks summary (`2026-12-07`, Apple M5 Pro, `10M x 15` Parquet diff, 5 runs)

| Engine | Median wall time (`min..max`) | Peak RSS | Status |
| :--- | :---: | :---: | :---: |
| `lakediff` (`--memory-limit 128MiB`) | `1.808 s` (`1.794..1.821 s`) | `70.34 MiB` (`66.61..70.34`) | `PASS` |
| `duckdb` (`128MB`, `4T`) | `OOM / FAIL (exit 1)` | `229.12 MiB` | `FAIL` |
| `duckdb` (default) | `0.346 s` (`0.342..0.346 s`) | `2,753.52 MiB` | `PASS` |
| `pyarrow` | `1.163 s` (`1.146..1.170 s`) | `9,652.80 MiB` | `PASS` |

Default DuckDB is faster when given gigabytes of RAM. `lakediff` keeps Peak RSS under `128 MiB` in constrained CI runners (scaling to `100M x 15` rows at `107.97..109.34 MiB` Peak RSS in `20.88..21.02 s`, measured `2026-12-06`). At `128 MiB` it uses at most 2 concurrent Parquet readers, trading some speed for staying under the limit when the machine is busy while bundling contract checks, drift sketches, and SARIF reporting in one binary. On a real lakehouse release, v0.7.2 exports 25.5M dirty keys across 74 keyed tables in `23 s` (v0.7.1: `610 s`); see [BENCHMARKS.md](BENCHMARKS.md#real-lakehouse-data-v071-vs-v072-2026-12-08), including a known suite memory gap. Full 5-scale gate results (`1m`, `2.2m`, `2.45m`, `2.6m`, `10m`, plus `100m`) and methodology live in [BENCHMARKS.md](BENCHMARKS.md).

## Build and verify

```bash
cargo build --release -p lakediff-cli --bin lakediff
just verify                      # fmt, taplo, clippy -D warnings, nextest, doctests, deny, shear
./tests/e2e/run_e2e.sh --tier all # opaque-box E2E tests
```

## Quickstart

### Inspect Parquet and DuckLake metadata

```bash
lakediff inspect data/orders.parquet
lakediff inspect s3://my-bucket/orders/ --format json
lakediff inspect "ducklake:sqlite:catalog.sqlite@3"
```

Supported URIs: local paths and `file://`, `s3://`, `r2://` (`R2_ACCOUNT_ID` or `R2_ENDPOINT`), `gs://`, `az://`, `http://`, `https://`, and `ducklake:sqlite:<path>[@snapshot]`.

### Diff Parquet tables, DuckLake snapshots, and embeddings

```bash
# Tier 0 zero-scan metadata and schema diff
lakediff diff left.parquet right.parquet --meta-only --schema-mode strict

# Tier 2 out-of-core primary-key diff with Shapley attribution and agent brief
lakediff diff left.parquet right.parquet --key id --shapley --format agent-brief

# Keyless multiset diff with IBLT fast path and triage pack export
lakediff diff left.parquet right.parquet --keyless --write-triage-pack triage.parquet

# Embedding cosine similarity and L2 norm check
lakediff diff left.parquet right.parquet --key id --vector-col emb:f32le --min-cosine 0.9 --norm-tol 0.05

# SQLite DuckLake snapshot diff (automatically uses _ducklake_row_id)
lakediff diff "ducklake:sqlite:lake.sqlite@1" "ducklake:sqlite:lake.sqlite@2" --format markdown
```

### Stream diffs against `.snap` baselines

```bash
lakediff snapshot baseline.parquet --key id -o baseline.snap
lakediff diff current.parquet --against baseline.snap --key id --max-diff 1%
```

`.snap` files store `(pk_hash, val_hash)` hashes without raw primary keys. Removed rows detected without the baseline Parquet file report `hash:0x... (snapshot hashes only; baseline file unavailable)`.

### Check ODCS contracts, distribution drift, and SARIF

```bash
# Import an ODCS v3.2 YAML contract to TOML
lakediff import-odcs contract.odcs.yaml -o contract.toml

# Save a KLL, CPC, Welford, and SW2 baseline profile
lakediff check baseline.parquet --vector-col emb:f32le --save-profile baseline.profile.json

# Validate contract rules and drift thresholds with SARIF 2.1.0 output
lakediff check current.parquet \
  --contract examples/contract.toml \
  --baseline baseline.profile.json \
  --vector-col emb:f32le \
  --format sarif \
  --report lakediff.sarif
```

See [examples/contract.toml](examples/contract.toml) and [examples/github-action.yml](examples/github-action.yml).

### Run multi-table suites and stdio MCP tools

```bash
lakediff init data/v1/ -o suite.toml
lakediff suite data/v1 data/v2 --config suite.toml --write-diff-dir out/diffs --format markdown
lakediff mcp --allow-root data/   # read-only; defaults to the current directory
```

### Release gates

```bash
# Stream every added/removed/modified primary key (exact native key types) for incremental packers
lakediff diff old/unit_42 new/unit_42 --key unit_id,period --write-dirty-keys out/unit_42.parquet

# Parallel, manifest-pinned suite with dirty keys, deterministic freshness, and LKDFSNAP baselines
lakediff suite releases/v41 releases/v42 --config suite.toml --jobs auto \
  --per-table-memory-limit 64MiB --write-dirty-keys-dir out/dirty --as-of 2026-12-06T00:00:00Z

# Canonical order-independent, duplicate-preserving dataset digest
lakediff hash @manifests/unit_42.files.txt --format json
```

`suite.toml` tables accept `left_files` / `right_files`, `left_snapshot`, `skip_if_same_inputs`, and
`write_dirty_keys`; contracts accept `primary_key` + `max_duplicate_key_pct`, `forbid_regex` +
`redact_samples`, `[[conditional_rules]]`, `[[column_comparisons]]`, `max_age_days`,
`forbid_future`, `min_date` / `max_date`, and `sorted_by`. See
[docs/release-gates.md](docs/release-gates.md) for exact semantics and JSON fields.

## Exit codes

| Code | Meaning |
| :---: | :--- |
| `0` | Clean. Zero diffs (or within `--max-diff`), all contracts passed, and drift stayed within thresholds. |
| `1` | Finding. Data or schema diff detected, contract assertion failed, or drift threshold exceeded. |
| `2` | Operational error. Invalid CLI or TOML, unreachable URI, encrypted `PARE` file, duplicate PK under `--on-dup error`, or `Unknown`/`LossyNumeric`/`TimezoneMismatch` under `--strict`. |

## Scope

- **Supported in `0.7.2`:** Local and remote Apache Parquet (`file`, `s3`, `r2`, `gs`, `az`, `http`, explicit file lists), Delta Lake (`delta://`), SQLite-backed DuckLake `1.0` and `1.1` (inlined tables and deletes, `partial_max`, `initial_default`, `mapping_id`, bare and `PFA1` Puffin deletion vectors), Tier 0/1/2 diffs, dirty-key export, `.snap` baselines, TOML and ODCS v3.2 contracts, `KLL`/`CPC`/`SW2` drift, `triage-pack`, `suite` (`--jobs`), `hash`, `init`, `mcp`, and `term`/`json`/`markdown`/`agent-brief`/`sarif` outputs.
- **Deferred:** Native `.ducklake` (`DUCK` magic) and `postgres://` DuckLake backends return `Unsupported`. Apache Iceberg is not supported. Out of scope for `0.7.x`: WKB geometry semantic diffs, keyed IBLT, `posix_fadvise`, implicit Hive snapshot discovery, and new Shapley cause heuristics.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [AGENTS.md](AGENTS.md), and [AI_POLICY.md](AI_POLICY.md).
