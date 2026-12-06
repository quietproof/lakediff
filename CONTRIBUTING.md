# Contributing to lakediff

Contributions, bug reports, and real-world Parquet/DuckLake test fixtures are welcome.

## Development setup

```bash
cargo build --release -p lakediff-cli --bin lakediff
just verify
./tests/e2e/run_e2e.sh --tier all
```

## Standards

- Zero `unsafe` code (`unsafe_code = "forbid"` at workspace level).
- Pass `cargo fmt --all -- --check`, `taplo fmt --check`, and `cargo clippy --workspace --all-targets --all-features -- -D warnings`.
- Every behavior fix or new CLI flag should include a Rust unit/integration test or an opaque-box E2E test in `tests/e2e/`.
- Changes touching out-of-core execution must stay under `128 MiB` Peak RSS on `BENCH_RUNS=5 ./benches/run_benchmarks.sh`.

See [AGENTS.md](AGENTS.md) and [AI_POLICY.md](AI_POLICY.md) if using coding agents.
