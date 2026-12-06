# Changelog

## 0.6.1

- Wired baseline row-count (`BaselineInput::RowCount`, zero extra RSS/scan) and full drift/schema baseline (`BaselineInput::Source`) into `lakediff suite` contract checks so `max_row_count_drop_pct`, `max_psi`, `max_w1_sigma`, and `max_ndv_change_pct` evaluate properly against the left source.
- Added right-only `[[tables]]` contract checks, `MissingLeft` with `allow_missing = true` contract evaluation, and `Option<bool>` `keyless` inheritance so per-table `keyless = false` can override `defaults.keyless = true`.
- Split `duplicate_pk_count` in `DiffReport` into `left_duplicate_pk_count` and `right_duplicate_pk_count` while preserving `duplicate_pk_count` as their sum.
- Added `null_requires_non_null` cross-column contract rule and exact `NumericBound` comparisons for `Int64`/`UInt64` (> 2^53) and `Decimal32`/`64`/`128`/`256` without `f64` precision loss.
- Switched `.github/workflows/release.yml` to publish non-draft releases (`draft: false`) with `SHA256SUMS.txt`.

## 0.6.0

- Added Delta Lake `O(Δ)` source via `delta_kernel 0.31.0` (`delta://` URIs and `_delta_log` auto-detection, Deletion Vectors, V2 checkpoints + sidecars, strict `columnMapping` `name`/`id` binding, and fail-closed `readerFeatures` & corrupt JSON handling).
- Added bounded-RAM Zipfian L2 multi-pass external k-way loser-tree merge (`MAX_KWAY_FAN_IN = 32`), CRC32 `LKSP`-framed `SpillableLocQueue`, fail-closed `try_file_len`, and Path B / Path A wide-table RSS containment.
- Added Linux `tmpfs` spill guard + global `--spill-dir` / `LAKEDIFF_TMPDIR`.
- Added Phase 1→2 TOCTOU snapshot pinning (`GetOptions::if_match` + local `fstat` `(dev, ino, len, mtime)` -> `SnapshotMutated`) and MCP `@version` symlink-escape guard.
- Added `forbid_blank` / `forbid_values` contract rules, `append_only` / `max_abs_sum_delta` diff expectations, asymmetric `suite` (`left_path` / `right_path`), `suite` `shapley = false` default, ISO-8601 temporal sample formatting, `ARROW:schema` `metadata_diff` filtering, and clean exit `0` on `init` `info`-only findings.

## 0.5.1

- Hardened E2E verification (`--select`, ODCS rules, asymmetric `--keyless`, `--on-dup` page-skip interaction, Linux/macOS MCP `< 128 MiB` RSS + symlink escape bounds, and exact attribution checks) and proptest schema evolution coverage.
- Added cross-platform Peak RSS measurement (`macOS`, `Linux`, and Python `getrusage` fallback) and `median (min..max)` variance reporting in [BENCHMARKS.md](BENCHMARKS.md) and [benches/run_benchmarks.sh](benches/run_benchmarks.sh).
- Added `windows-latest` (`cargo clippy`, DuckDB `v2.0.1` + `duckdb_oracle`, and `cargo test --workspace --all-features`) to GitHub Actions CI.
- Fixed Linux download targets (`*-unknown-linux-gnu.tar.gz`) in [packaging/homebrew/lakediff.rb](packaging/homebrew/lakediff.rb) and automated Homebrew formula SHA-256 updates in the release workflow.

## 0.5.0

- Added streaming vector diff (`--vector-col`, `--min-cosine`, `--norm-tol`) for `f16le`, `f32le`, `f64le` binary embeddings and Arrow float lists.
- Added `sw2_64_rademacher` Sliced Wasserstein distribution drift with triangle-inequality bounds and 6-bit SimHash cross-modal stitching (`cJSD`, `MI_corr`).
- Added `--write-triage-pack` exporting bounded `.jsonl` and ZSTD `.parquet` triage packs with canonical PK hashes.
- Added `--keyless` multiset diff using an 80 KiB checksummed IBLT fast path with automatic exact radix-spill fallback.
- Added byte-exact Parquet `OffsetIndex` page skipping, built-in `Sbbf` Bloom probing, and canonical Parquet `VARIANT` hashing across unshredded and shredded layouts.
- Added Shewchuk exact floating-point expansion sums (`ExactFloatSum`) for permutation-invariant Shapley and `max_sum_delta_pct` checks.
- Fixed MCP suite path traversal validation, `agent-brief` DuckDB shell quoting, ODCS YAML 1.2 alias-bomb bounds, and 128 MiB Peak RSS concurrency caps.

## 0.4.0

- Raised default `--memory-limit` to `256MiB` while preserving the `128MiB` CI RSS gate.
- Added `--select` column allowlist and `--expect` diff-time assertions (`forbid_changes_on`, `max_val_to_null_pct`, `max_sum_delta_pct`, `key_multiplicity_max`).
- Added zero-dependency ODCS v3.2 YAML parser and `lakediff import-odcs` command.
- Added `lakediff init` directory/table/PK scaffolder.
- Added exact midpoint slice decomposition (`--shapley`), Top-25 transition matrix, Tier-0 `key_value_metadata` diff, `page_rss_hazard`, `--format agent-brief` (<= 4096 bytes), and dual-era `lakediff mcp` server.

## 0.3.0

- Added multi-table `lakediff suite` runner.
- Added streaming ZSTD `--write-diff` Parquet export.
- Added `--float-tol` and `--rel-tol` floating-point tolerance modes.

## 0.2.0

- Added column-major hashing, Path B one-column streaming projection, and 4-gate content-verified short-circuiting.
- Added `--memory-limit auto` and hybrid `Magic -> CRC -> Version` `.snap` decoding.

## 0.1.0

- Initial release with Tier 0 metadata inspection, Tier 1 contracts and KLL/CPC drift, Tier 2 out-of-core 128-bit PK diff, `LKDFSNAP` baselines, SQLite DuckLake 1.0/1.1 support, and SARIF 2.1.0 output.
