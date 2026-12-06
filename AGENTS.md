# Repository Guide for Coding Agents

`lakediff` is a 4-crate Rust workspace (`lakediff-core`, `lakediff-source`, `lakediff-engine`, `lakediff-cli`).

## Invariants

- Preserve `unsafe_code = "forbid"`, `clippy::unwrap_used = "deny"`, and `clippy::all = "deny"`.
- Never coerce missing stats, corrupt files, or unverifiable predicates to `0`, `false`, or `clean`. Fail closed (`Unknown` or Exit `2`).
- Respect `MemoryBudget` (`25%` Scan, `62.5%` State, `12.5%` Headroom) in every streaming and spill path.
- Keep `lakediff mcp` strictly read-only and enforce `--allow-root` canonical path containment on every URI, suite config, and table entry.

## Required verification after edits

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo test --workspace --all-features` (or `cargo nextest run --workspace --all-features`)
4. `cargo build --release --bin lakediff && ./tests/e2e/run_e2e.sh --tier all`
5. If touching memory budgets or streaming/spill paths: `./benches/run_benchmarks.sh`
