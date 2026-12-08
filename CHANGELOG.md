# Changelog

## 0.7.2

Determinism and performance release. The same inputs and flags now give the same diff results and byte-identical export files on every run, whatever the `--memory-limit`, worker count or spill path. Exports, text rules on dictionary-encoded columns, and keyed diffs where one side is much larger are much faster. Report values that used to depend on thread scheduling (samples, sampled statistics, `mean_delta`) change once with this release and then stay fixed. No CLI flags, TOML keys or JSON fields were added, removed or renamed.

Measured with the published binaries on a real lakehouse release (median of 3, identical counts):

| Workload | v0.7.1 | v0.7.2 |
| :--- | :---: | :---: |
| Keyed suite with dirty-key export (74 tables, 25.5M keys) | 609.5 s | 23.1 s |
| Keyed diff, 5.1M vs 11.4M rows at `256MiB` | 4.01 s, 208 MiB | 0.70 s, 85 MiB |
| Diff + contract suite, 76 tables, `--jobs 4` | 6.18 s | 4.49 s |

Known gap, in both versions: a whole `suite` run can peak above `--memory-limit` (about 540 MiB at `256MiB` on this data). Single diffs stay under it. See [BENCHMARKS.md](BENCHMARKS.md).

- **Dependencies:** `serde_json` 1.0.154 -> 1.0.157 for RUSTSEC-2026-0649 and RUSTSEC-2026-0650 (published 6 Dec 2026). lakediff's own code does not use `RawValue`, and the advisory's stack-overflow input did not crash 0.7.1's `lakediff mcp`: its 1 MiB request limit rejects the full payload, and the largest one under the limit was answered with a normal error.
- **Fix:** `--write-diff` and `--write-dirty-keys` Parquet files now use fixed-size row groups (8,192 rows, fewer for wide diff rows) instead of following the budget-sized hydration chunks, so the same inputs and flags write byte-identical files at any `--memory-limit`. Previously runs at 256 MiB and 4 MiB wrote the same rows in different row groups.
- **Fix:** keyed `diff --on-dup warn|match` is reproducible when identical copies of a row sit in different files on the probe side of the in-memory diff. Whichever copy the parallel probe read first claimed the match, so repeated runs, and in-memory vs spilled runs, could disagree on samples, `transition_matrix`, `column_attribution_details` and export bytes. When the probe side holds more copies of a row than the build side, the in-memory diff now rereads the probe side and pairs every copy by location, as the spilled merge does. Diffs without such duplicates are unaffected; on the 2.45M benchmark with 1,000 extra probe-side copies, wall time 0.71 s -> 1.14 s and peak RSS 111 -> 117 MiB at `--memory-limit 128MiB`.
- **Fix:** the `diff --keyless` fast path (IBLT) reports the same rows as the spilled keyless diff when a row is duplicated across files: it keeps the highest-located unpaired copies instead of whichever copy a parallel scan returned first, so samples and `--write-diff` no longer change between identical runs.
- **Fix:** `diff --against <snapshot>` gives each removed copy of a duplicated key its own sample priority. All copies used to tie, so one key with 25 copies took 9 of 19 removed samples.
- **Fix (memory):** the sorted row sequences behind exports and exact attribution now reserve their buffers from the `--memory-limit` state pool (at most 1/16 of it, split across workers, at least 1,024 rows) and merge their runs through budget-aware merges, instead of buffering up to 65,536 rows each outside the budget. `column_attribution_details.mean_delta` is now summed exactly, so it no longer depends on summation order or loses small deltas next to huge ones (deltas 1e16, 1, -1e16 now give 1/3, not 0).
- **Fix:** `--write-dirty-keys`, `--write-diff` and exact attribution now read changed rows in source row order (file, then row; an external sort in bounded memory) instead of the order spill workers happened to finish, so the same inputs and flags give byte-identical export files and report whatever `--memory-limit`, worker count or spill path. Reading rows in file order also lets hydration decode each row group about once: on the 10M x 15 benchmark at `--memory-limit 128MiB`, `--write-dirty-keys` 6.7 s -> 2.6 s and `--write-diff` 14.8 s -> 3.6 s (same rows, interleaved runs, machine load ~15).
- **Fix:** `diff` samples and sampled statistics no longer depend on thread scheduling. Added/removed/modified samples, the `--attribution-samples` pairs behind `column_attribution_details` / `transition_matrix`, and triage-pack candidates now all keep the rows with the smallest per-row priority, a hash of the key hash and row location (a uniform sample of rows, so one heavily duplicated key cannot fill the samples), so spilled multi-worker runs give the same JSON every time and the same samples and sampled statistics as an in-memory run. Samples are listed in priority order. Previously 4 runs of the 10M benchmark at `--memory-limit 128MiB` gave 4 different reports.
- **Perf:** row hydration for exports is sized by the memory budget (up to 16,384 rows per request) instead of a fixed 1,024-row cap and a 64 B/column floor. Each request decodes every row group its rows touch, so the old cap re-read most of a file per 1,024 scattered rows. Measured (median of 3, interleaved with v0.7.1, same output): `--write-dirty-keys` 68.0 s -> 6.7 s on the 10M x 15 benchmark and 36.1 s -> 8.5 s on a real 43M-row pair (3.1M dirty keys, 175 MiB at `--memory-limit 256MiB`); `--write-diff` 100 s -> 14.4 s. The benchmark gate now also runs both exports at 2.45M (largest in-memory diff), 2.6M and 10M rows under the same 128 MiB Peak-RSS limit, checks one exported row per changed key, and fails if dirty-key export takes more than 6x the plain diff.
- **Fix (memory):** at `--memory-limit` <= 128 MiB, local scans use at most 2 concurrent Parquet readers (previously only for >= 128 row groups). Under CPU load, 4 readers fragmented the system allocator (vmmap: 52 MiB live vs 113 MiB dirty) and pushed peak RSS past the limit (up to ~150 MiB at `--memory-limit 128MiB`). Measured on the 10M x 15 diff at load 18-22, 5 interleaved runs: peak RSS median 112.6 -> 75.1 MiB (max 142.6 -> 118.6), wall time 1.79 -> 2.23 s. Budgets above 128 MiB are unchanged.
- **Fix:** the sorted row sequences behind deterministic exports reserve their minimum buffer when the diff starts, so an in-memory diff that fills the state pool to within a few KiB can no longer fail later with "insufficient StatePool budget" (exit 2) at small `--memory-limit` values (found by cross-family review at 16 MiB; that diff now spills instead).
- **Perf:** single-column row hydration opens one Parquet reader per row group instead of one per 1,024 selected rows (each reader re-decompressed the column chunk from row 0). Real 43M-row pair `--write-dirty-keys`: 6.14 s -> 4.99 s (median of 3, interleaved, identical output, same peak RSS); unchanged where fewer than 1,024 rows per row group are selected.
- **Perf:** text rules (`forbid_blank`, `allowed_values`, `forbid_values`, `forbid_regex`, conditional text predicates) and string profiles on dictionary-encoded columns read each value in place instead of copying the whole dictionary into owned strings for every batch; run-end-encoded columns no longer copy each run. `check` on a real 41M-row file with `not_null` + `forbid_blank` on the dictionary-encoded `bm_unit` and numeric bounds on `sp`: 1.61 s -> 0.29 s (median of 3, interleaved, identical report, same peak RSS).
- **Perf:** a keyed diff whose larger side has more rows than fit beside the smaller one in memory now spills from the start. Each row of the smaller (build) side pairs with at most one row of the larger side, so the surplus rows can never pair. The in-memory diff used to admit the build side alone, then probe and spill those surplus rows one at a time. It now also counts them before choosing the in-memory diff. Once probe rows spill, they are also claimed in parallel, and the unpaired probe rows are sorted in parallel. Real 5.1M vs 11.4M-row pair (`elexon_b1610_hh` 2026-Q2): 3.50 s -> 0.67 s and peak RSS 207 -> 85 MiB at `--memory-limit 256MiB`; 1.78 s -> 0.48 s at 512MiB; 1.08 s -> 1.00 s at 1GiB (median of 3, interleaved, identical report). A 2.48M vs 2.68M-row synthetic pair at `--memory-limit 128MiB`, where the build side only just fits: 1.42 s -> 0.21 s, 104 -> 42 MiB. The keyed suite over a real lakehouse release (74 tables, `--jobs 1`, 256MiB): 14.27 s -> 11.06 s, peak RSS 492 -> 337 MiB, identical report.

## 0.7.1

Safety and fail-closed release after an adversarial review of 0.7.0. Fixes data-loss paths where an output flag could delete or truncate an input, rules and readers that could report clean on data they could not see, and gates releases on the full CI suite. Behaviour changes are marked below; no CLI flags, TOML keys or JSON fields were removed.

- **Fix:** `suite --write-diff-dir` now names diff outputs with the same case-insensitive collision-free planner as dirty-key exports (`<slug>.parquet`, then `<slug>-2.parquet`, ...), so tables like `Orders` and `orders` no longer overwrite each other's diff file. Names are unchanged for suites without collisions.
- **Fix:** phase-2 attribution (including the float-tolerance verdict) now fails closed with an error (exit 2) when a modified-pair candidate's row cannot be re-read, matching `--write-diff`. Previously such pairs were silently left out of the tolerance verdict, column attribution, samples, and exports while still counted as modified.
- **Fix (data loss):** an output path can no longer destroy an input, including through a symlink or a `missing-dir/..` path. `--write-diff`, `--write-dirty-keys`, `--write-triage-pack`, `check --save-profile`, `snapshot` output, and suite `--write-diff-dir` / `--write-dirty-keys-dir` now refuse (exit 2, before touching anything) a path that is an input file or lies inside an input directory — in a suite, of any table. Previously `--write-dirty-keys <input>` deleted the input and `--write-diff <input>` truncated it. `--report`, `init -o` and `import-odcs -o` refuse to overwrite an input file or to write a `.parquet` file inside an input directory; reports beside the data still work.
- **Fix:** every export (diff, dirty keys, triage pack, saved profile) is written to a hidden `.<name>.<pid>.<n>.partial` sibling and renamed into place only when complete, so a killed or failed run never leaves a truncated file that looks finished.
- **Fix:** suite output files now always match the report. Every planned diff and dirty-key output is removed once before the run (instead of per table), so skipped, missing, errored, and fail-fast-cut tables never keep a previous run's file, with `--jobs 1` and `--jobs N` alike. Single `diff` runs likewise remove a previous `--write-diff` / triage pack, not only dirty keys.
- **Fix:** `skip_if_same_inputs` only treats like-for-like inputs as identical (the same directory, or the same explicit file list); a Hive directory and an explicit list of its files are different datasets (the directory adds partition columns) and now run the diff.
- **Fix (fail-open):** text rules no longer miss values they cannot fully see. `forbid_regex`, the conditional text predicates, and the v0.6 `allowed_values` / `forbid_values` / `pattern` / `forbid_blank` rules now match each cell's full display text: nested list/struct/map values are no longer truncated at 256 items / 4096 characters, and dates/timestamps are matched as the same text reports show instead of raw day/epoch integers: dates as `2026-01-01`, timestamps as the UTC instant (`2024-07-01T12:00:00Z`; naive timestamps without `Z`), with the column's zone appended for non-UTC zones (`2024-07-01T12:00:00Z[Europe/London]`, `…Z[+01:00]`). `forbid_regex` on a binary column is rejected (exit 2). Saved profiles (`--save-profile` / `--baseline`) keep their existing encoding.
- **Fix (fail-open):** conditional `when_eq` / `when_in` numbers now match Decimal columns by value (`1` matches `1.00`), and a literal whose type can never equal the column (quoted text on a numeric column, a bare number on a text column, a non-boolean on a boolean column) is rejected (exit 2) instead of silently matching no rows.
- **Fix:** `skip_if_same_inputs` no longer reports a clean skip when a file list names the same file twice; the table now fails with the same "more than once" error (exit 2) as without the skip.
- **Fix:** a Parquet directory that mixes dictionary-encoded and plain string files now reads as one logical column instead of failing with `schema incompatible`. Applies to `hash`, `diff`, `check`, and `suite`.
- **Docs:** `forbid_future`, `min_date`, and `max_date` pass on an all-null column (no value is out of bounds); only `max_age_days` fails when there is no value. The release-gates reference now says so.
- **DuckLake catalogs fail closed on NULL required columns:** a NULL id, snapshot, schema version, name, path, `record_count`, or inlined/positional delete key in the catalog is now an error naming the table and column (exit 2). Previously it became `0`/`""`, which could skip a data file as empty, attach deletes to file 0, or drop an inlined table, so a diff or check read clean.
- **Negative Parquet footer row counts fail closed:** a negative file or row-group `num_rows` (a corrupt footer) is now a `parquet error` naming the file (exit 2) on every path that reads, offsets, hydrates, prunes, or reports rows. Previously it read as 0 rows, so `snapshot_meta` reported `total_rows = 0` for a 1000-row file and row offsets shifted. Workspace `clippy.toml` bans raw `RowGroupMetaData::num_rows` / `FileMetaData::num_rows` outside `lakediff_source::row_counts`.
- **Fix (behaviour change):** `lakediff mcp` without `--allow-root` is now confined to the directory it was started in. Previously containment was skipped entirely when no root was given (only `..` was rejected), contradicting the read-only containment guarantee. Pass `--allow-root` (repeatable) to serve other directories.

## 0.7.0

Release-gate features for manifest-pinned lakehouses (see [docs/release-gates.md](docs/release-gates.md)). All v0.6.1 flags, TOML keys, JSON fields, and exit codes are unchanged; new JSON fields are additive.

- **Streaming dirty-key export:** `diff --write-dirty-keys <PATH>` (`.parquet` ZSTD or `.ndjson`) and `suite --write-dirty-keys-dir <DIR>` (`<slug>.dirty_keys.<ext>`, `--dirty-keys-format`, per-table `write_dirty_keys`) stream every `added`/`removed`/`modified` primary key with native key types (exact Int64 > 2^53 and Decimal128(38, 18)), `change_kind`, and per-row `changed_columns` (tolerance-aware), from the diff's spillable location queues in bounded memory. Reported as `dirty_keys_path` / `dirty_key_count` on `DiffReport` and `SuiteTableReport`. Fails fast with `--keyless` / `--meta-only`.
- **Duplicate-key ratchet:** `[table].primary_key`, `max_duplicate_key_pct` (also on `composite_unique` groups), and `duplicate_key_sample_limit`. Every duplicate rule now carries exact `duplicate_stats` (excess `duplicate_pk_rows` = `right_duplicate_pk_count`, `participating_rows`, `distinct_duplicate_keys`, `observed_pct`) and top-N `duplicate_key_samples` (`{"key": {...}, "count": N}`); diffs report `left_/right_duplicate_pk_samples` and `left_/right_duplicate_stats`. `suite` reuses the keyed diff's duplicate pass when the key matches and no rows were pruned.
- **Explicit file lists:** `left_files` / `right_files` in `suite.toml`; `diff --left-file/--right-file`, `check --file`, `hash --file`, and `@list.txt` dataset specs. Listed files are verified, de-duplicated, and nothing else in the folder is scanned. `lakediff mcp` rejects `@list` URIs.
- **Identical-input fast skip:** `skip_if_same_inputs` (identical canonical file sets or caller `left_sha256 == right_sha256`) emits `status = "skipped_identical"` without reading Parquet; `check_skipped = true` still runs the contract. `SuiteReport.tables_skipped`.
- **Single-pass contract rules:** `forbid_regex` + `redact_samples` (counts and row locations only; redacted columns are also masked in suite diff samples), `[[conditional_rules]]`, exact `[[column_comparisons]]` (i128 / i256 decimal rescale / epoch-ns temporal), freshness `max_age_days` / `forbid_future` (require `--as-of <RFC3339>` on `check` and `suite`; exit 2 without it, never wall-clock), `min_date` / `max_date`, and `[table].sorted_by` + `nulls_order`. Rule results gain positional `violation_samples` and a `redacted` flag.
- **Parallel suites:** `suite --jobs <N|auto>` with `--per-table-memory-limit` (or `--memory-limit / workers`, 64 MiB floor); output order is always `suite.toml` declaration order and byte-identical to `--jobs 1` for a fixed per-table budget. `--fail-fast` keeps sequential semantics.
- **Snapshot baselines in suites:** `left_snapshot = "unit.lkdfsnap"` diffs the right dataset against an `LKDFSNAP` baseline (removed dirty keys are hash-only).
- **`lakediff hash`:** canonical order-independent, duplicate-preserving multiset digest (`lkdf-multiset-v1`: canonical 128-bit row hashes → keyed BLAKE3 XOF → 2048-bit AdHash → BLAKE3), invariant to row order, row groups, compression, file splits, and physical column order. JSON: `format_version`, `digest_blake3`, `schema_digest`, `row_count`, `columns`, `files_hashed`.
- **Fail-closed hardening:** `check` now evaluates merged-schema columns that are missing from an individual file as null for that file's rows (previously such batches were skipped by column rules, `composite_unique`, and the new rules); `redact_samples` masking follows `rename` and also covers attribution deltas; diff duplicate samples keep key values when duplicate rows match exactly.
- **Suite failure summary:** top-level `failures: [{table, kind, rule_id, message}]` in declaration order.
- **Dependencies:** added `blake3 = 1.8.7` (pure Rust) and direct `arrow-select`; `--as-of` uses an in-tree strict RFC 3339 parser. `deny.toml` ignores the informational `chrono` unmaintained notice (RUSTSEC-2026-0543), which is pulled in transitively by arrow/parquet/object_store/delta_kernel.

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
