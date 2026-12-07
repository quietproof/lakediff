# Release-gate reference (v0.7.0)

This page documents the `v0.7.0` additions aimed at manifest-pinned lakehouse release gates:
dirty-key export, duplicate-key ratchets with colliding-key samples, explicit file lists,
identical-input skipping, airlock / conditional / cross-column / freshness / sort-order contract
rules, parallel suites, `LKDFSNAP` suite baselines, and the canonical multiset `lakediff hash`.
Every `v0.6.1` flag, TOML key, JSON field, and exit code (`0` clean, `1` finding, `2` error) is
unchanged; all new JSON fields are additive.

## 1. Dirty-key export

```bash
lakediff diff left/ right/ --key unit_id,period --write-dirty-keys out/dirty.parquet
lakediff diff left/ right/ --key unit_id,period --write-dirty-keys out/dirty.ndjson
lakediff suite left/ right/ --config suite.toml --write-dirty-keys-dir out/dirty [--dirty-keys-format ndjson]
```

| column            | type                | meaning                                                      |
|-------------------|---------------------|--------------------------------------------------------------|
| key column(s)     | native key types    | exact values (Int64 > 2^53, Decimal128(38, 18) preserved)    |
| `change_kind`     | `Utf8`              | `added`, `removed`, or `modified`                            |
| `changed_columns` | `List<Utf8>`, null  | sorted differing non-key columns (modified rows only)        |
| `pk_hash`         | `Utf8`, null        | 128-bit key hash, only when key values are unavailable       |

* `modified` means modified **after** `--float-tol` / `--rel-tol`; float columns within tolerance are
  not listed in `changed_columns`. Rows proven identical by content-verified pruning are never dirty.
* NDJSON lines put key columns first (key order), then `change_kind`, `changed_columns`; integers
  are exact JSON integers, decimals and temporals are exact strings, `pk_hash` is omitted when null.
* `--against <snap>` / `left_snapshot`: snapshots store key hashes only, so `removed` rows carry
  null key columns plus `pk_hash`, and `modified` rows carry `changed_columns = null` (unknown).
* Rows are hydrated in bounded chunks from the diff's spillable location queues; the full key set is
  never buffered in RAM.
* Row order is fixed by the inputs: `added`, then `removed`, then `modified` rows, each group in
  source row order (file order, then row position; `added` by right row, `removed` and `modified` by
  left row, `--against` rows by right row or, for hash-only `removed` rows, by key hash). The same inputs and flags give the
  same bytes whatever `--memory-limit`, worker count, or spill path; `--write-diff` uses the same order.
* `--write-dirty-keys` fails fast (exit `2`) with `--keyless`, `--meta-only`, or an extension other
  than `.parquet` / `.ndjson` / `.jsonl`. A key column named `change_kind`, `changed_columns`, or
  `pk_hash` is rejected.
* Reports: `DiffReport.dirty_keys_path` / `dirty_key_count`; `SuiteTableReport.dirty_keys_path` /
  `dirty_key_count` (`null` when no file was written).
* Suite files are `<slug>.dirty_keys.<ext>` in declaration order (so they never clash with
  `--write-diff-dir` files, even in the same directory); case-insensitive slug collisions get
  `-2`, `-3`, ... suffixes. Keyless, `meta_only`, right-only, and `write_dirty_keys = false`
  tables are skipped (`null`). A previous run's file for a table is deleted at the start of the
  table, so a table that writes nothing (skipped, missing, errored) never leaves stale keys.
* Under `--on-dup warn|match` the export has one row per dirty *row*: a duplicated key can appear
  more than once (e.g. one `modified` and one `added` copy).
* `--write-dirty-keys` must differ from `--write-diff` / `--write-triage-pack`.
* With `--min-cosine` only, vector columns are listed in `changed_columns` by exact value, even
  when within the cosine tolerance.

## 2. Duplicate keys: ratchet, statistics, samples

```toml
[table]
primary_key = ["unit_id", "period"]  # strict unique unless max_duplicate_key_pct is set
max_duplicate_key_pct = 2.5          # [0.0, 100.0]; also applies to composite_unique groups
                                     # when primary_key is unset
duplicate_key_sample_limit = 10      # default 10; 0 disables samples
```

Definitions (identical in `check` rule reports and `DiffReport.{left,right}_duplicate_stats`):

* `duplicate_pk_rows` — **excess** rows, `Σ (count − 1)` over keys with `count ≥ 2`. This is exactly
  `DiffReport.right_duplicate_pk_count`.
* `participating_rows` — `Σ count` over keys with `count ≥ 2` (every row sharing a colliding key).
* `distinct_duplicate_keys` — number of keys with `count ≥ 2`.
* `observed_pct` — `duplicate_pk_rows / total_rows × 100`. The rule passes iff
  `duplicate_pk_rows == 0` (threshold `0.0`) or `observed_pct ≤ max_duplicate_key_pct`.

`duplicate_key_sample_limit` is capped at 1000 (sample state is held in RAM).

Samples (`duplicate_key_samples` on the rule, `left_/right_duplicate_pk_samples` on diffs) are
`{"key": {"unit_id": 9007199254740993, "period": "2026-12-01"}, "count": 4}`, ordered by count
descending then key hash. Fetching sample values costs one extra **key-column-only** scan, and only
when duplicates exist. In `suite`, when a table's keyed diff (`on_dup = "warn"|"match"`) used exactly
the contract's `primary_key` / `composite_unique` columns, scanned every right row (no file,
row-group, or page pruning), and renamed no key column, `check` reuses the diff's counts and samples
instead of a second spill pass (`duplicate_stats.reused_from_diff = true`).

## 3. Explicit file lists and identical-input skip

```toml
[[tables]]
name = "unit_42"
key = ["id"]
left_files  = ["units/42/part-000.parquet", "units/42/part-001.parquet"]  # relative to LEFT_DIR or absolute
right_files = ["units/42/part-000.parquet", "/abs/new/part-002.parquet"]
skip_if_same_inputs = true      # also settable in [defaults]; default false
left_sha256 = "…"               # optional caller-supplied hashes; equal ⇒ skip
right_sha256 = "…"
check_skipped = true            # still evaluate `contract` on skipped tables
```

* `left_files` is mutually exclusive with `left_path` / `left_snapshot`; `right_files` with
  `right_path`; `path` may only be combined with `left_snapshot`. Listed files must exist (fail
  closed), duplicates are an error, nothing else in the folder is scanned, and no Hive partition
  columns are synthesized. Remote lists must share one bucket/container.
* CLI: `diff --left-file A --left-file B --right-file C`, `check --file A --file B`,
  `hash --file A`, or `@list.txt` wherever a dataset URI is accepted (one path per line, `#`
  comments, relative entries resolved against the list's directory). `@<n>` as a right URI keeps
  its DuckLake/Delta snapshot-shorthand meaning when the left URI is DuckLake/Delta. `lakediff mcp`
  rejects `@list` URIs (they would bypass `--allow-root` containment).
* Skipped tables report `status = "skipped_identical"`, outcome `clean`, no Parquet is read, and
  `SuiteReport.tables_skipped` counts them. Identity = equal caller hashes, or like-for-like
  local inputs: the same canonical directory, or the same canonical file list with no repeats. A
  directory and a list of its files are different datasets (the directory adds Hive partition
  columns), so they are never skipped as identical.

## 4. Contract rules evaluated in the single streaming pass

```toml
[table]
sorted_by = ["unit_id", "ts"]   # lexicographic non-decreasing across files and row groups
nulls_order = "last"            # or "first"

[columns.email]
forbid_regex = ["[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}"]   # or a single string
redact_samples = true           # counts + row locations only, never cell text

[columns.observed_at]
max_age_days = 2                # MAX(col) >= as_of - 2 days   (requires --as-of)
forbid_future = true            # no value > as_of            (requires --as-of)
min_date = "2015-01-01"         # YYYY-MM-DD (midnight UTC) or RFC 3339 instant
max_date = "2030-12-31T23:59:59Z"

[[conditional_rules]]
name = "public_rows_no_dob"
when_column = "ifc_label"
when_eq = "PUBLIC"              # or when_in = [...], or when_not_null = true
target_column = "dob_day"
must_be_null = true             # or not_null, forbid_blank, forbid_regex, regex, allowed_values, min, max

[[column_comparisons]]
left = "q_lo"
op = "lte"                      # lt | lte | eq | neq | gte | gt
right = "q_hi"
allow_either_null = true        # default true; false makes any null a violation
```

| rule_id | notes |
|---|---|
| `contract.forbid_regex` | one count per offending row; `violation_samples` (≤ 5, smallest `(file,row)`) carry `pattern_index` and, unless redacted, `value`. Patterns see each cell's full display text, the same text reports show: dates `2026-01-01`, timestamps as the UTC instant `2024-07-01T12:00:00Z` (naive: no `Z`) plus `[Zone]` for non-UTC zones, nested values untruncated; a binary column is rejected (exit 2) |
| `contract.conditional.<predicate>` | one result per configured predicate; message names the rule. `when_eq`/`when_in` literals must fit the column: numbers for numeric/decimal columns (`1` matches `1.00`), booleans for boolean, quoted text for text/temporal/nested; a mismatch is rejected (exit 2) instead of matching nothing |
| `contract.column_comparison` | exact: integers as `i128`, decimals rescaled in `i256`, Date/Timestamp as epoch ns (naive = UTC wall clock); NaN fails; incompatible types fail |
| `contract.max_age_days`, `contract.forbid_future`, `contract.min_date`, `contract.max_date` | temporal columns only (`contract.temporal_type` otherwise); no non-null values ⇒ `max_age_days` fails (freshness is unknown), while the three bounds pass (no value is out of bounds; add `not_null` to require values) |
| `contract.sorted_by` | `failed_count` = adjacent out-of-order row pairs |
| `contract.primary_key` | see section 2 |

Columns that exist in the dataset schema but are missing from an individual file (schema
evolution across files) are evaluated as null for that file's rows — never skipped.
Float values compared against decimal bounds or decimal columns are interpreted as their
shortest round-trip decimal (`0.1_f64` equals `"0.1"`), not their exact binary expansion.
`sorted_by` keeps one boundary summary per out-of-order run of batches (row-contiguous batches
are stitched eagerly); if that state exceeds a quarter of the state budget the check fails closed.
`skip_if_same_inputs` skips the contract unless `check_skipped = true` — enable it for tables
whose contract must gate even unchanged inputs.

`--as-of <RFC3339>` (on `check` and `suite`) is the only clock; using `max_age_days` or
`forbid_future` without it exits `2` before any scan. With `redact_samples = true` the column's
cell text never appears in JSON, term, Markdown, SARIF, or agent-brief output; in `suite`, diff
samples, transition matrices, segment attribution, and duplicate samples for that column are masked
as `<redacted>`.

## 5. Parallel suites and snapshot baselines

```bash
lakediff suite left/ right/ --config suite.toml --jobs 4 --memory-limit 256MiB
lakediff suite left/ right/ --config suite.toml --jobs auto --per-table-memory-limit 64MiB
```

* `--jobs <N|auto>` (default `1` = v0.6 sequential behaviour). Each worker runs one table at a time on
  its own thread and runtime. Per-table budget = `--per-table-memory-limit`, or
  `--memory-limit / workers` with a `64MiB` floor (workers are reduced to fit); the sum of active
  budgets never exceeds `--memory-limit`. `--per-table-memory-limit` larger than `--memory-limit`
  is an error.
* `tables`, `findings`, and `failures` are always in `suite.toml` declaration order; with a fixed
  per-table budget, `--jobs 1` and `--jobs N` emit byte-identical JSON. `--fail-fast` reports
  exactly the tables up to the first non-clean one, as in sequential mode.
* `left_snapshot = "snaps/unit_42.lkdfsnap"` (relative to `LEFT_DIR` or absolute) replaces the left
  dataset with an `LKDFSNAP` baseline, mirroring `diff --against`. Contract rules needing a full left
  profile (`schema_mode`, drift, vector) error for such tables; `max_row_count_drop_pct` uses the
  snapshot row count.

`SuiteReport.failures` is a concise summary of Error-severity findings from non-clean tables:
`[{"table": "...", "kind": "contract|diff|drift|expect|missing|error", "rule_id": "...", "message": "..."}]`.

## 6. `lakediff hash`

```bash
lakediff hash data/unit_42/ --format json
lakediff hash @manifest_files.txt --ignore-columns ingested_at
```

JSON: `format_version` (`lkdf-multiset-v1`), `digest_blake3`, `schema_digest`, `row_count`,
`columns` (name + canonical type), `files_hashed`.

Construction: columns are sorted by name; each row gets the existing canonical 128-bit row hash
(exact Int64/Decimal, canonical NaN, `-0.0 == 0.0`, dictionary/run-end unwrapped); each row hash is
expanded with keyed BLAKE3 XOF to 2048 bits and summed mod 2^2048 (AdHash); the digest is BLAKE3 over
the format version, schema digest, row count, and accumulator. Permuting rows, changing row groups,
compression, file splits, or physical column order leaves the digest unchanged; duplicating a row or
changing any cell, null, or logical type changes it. Physical, writer-specific details are not
content and do not change it: `Utf8` vs `LargeUtf8` vs `Utf8View`, dictionary/run-end encoding,
nullability flags, field metadata, list/map child field names (`item` vs `element`), map
`keys_sorted`, and nested struct field order.

Security model: the per-row hashes are 128-bit XXH3-based (non-cryptographic). Two distinct rows
collide with probability ≈ 2^-128 (dataset-wide ≈ n²/2^129, birthday bound ≈ 2^64 rows), so the
digest detects accidental and pipeline-induced changes, but it is not a defence against
adversarially crafted collisions.

## 7. Output files

Applies to `--write-diff`, `--write-dirty-keys`, `--write-triage-pack`, `check --save-profile`,
`snapshot` outputs, and suite `--write-diff-dir` / `--write-dirty-keys-dir`.

* An output path that is an input file, or lies inside an input directory (in a suite: of any
  table), is refused with exit 2 before anything is created, truncated, or deleted. Paths are
  compared after resolving symlinks, `.`/`..`, and not-yet-existing parents.
* `--report`, `init -o` and `import-odcs -o` are refused only when they would overwrite an input
  file or write a `.parquet` file inside an input directory; a report beside the data (e.g.
  `releases/v42/gate-report.json`) is allowed.
* Every export is written to a hidden `.<name>.<pid>.<n>.partial` sibling and renamed into place
  only when complete, so a killed or failed run never leaves a truncated file that looks finished.
* Outputs always match the report: a single `diff` removes its previous outputs before running; a
  suite removes every planned output once before any table runs, and after a `--fail-fast` cut it
  removes the outputs of tables cut from the report. Files in the output directories that the
  suite did not plan (other tables, other names) are never touched.
