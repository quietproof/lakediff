# AI Policy

Portions of `lakediff` were developed with AI coding assistants. All code and pull requests are subject to the same mechanical and behavioral standards regardless of how they were authored:

1. Every change must pass `cargo fmt`, `clippy -D warnings`, all Rust unit/property tests, and all `115` opaque-box CLI E2E tests.
2. Performance and memory claims must come directly from `/usr/bin/time -l` and `hyperfine` runs of `benches/run_benchmarks.sh`.
3. Do not open PRs containing unverified generated code, weakened test assertions, or speculative bug fixes without a failing reproduction.
4. Keep agent instructions in [AGENTS.md](AGENTS.md).
