## Summary

What does this change do, and what problem does it fix?

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [ ] `cargo test --workspace --all-features`
- [ ] `cargo build --release --bin lakediff && ./tests/e2e/run_e2e.sh --tier all`
- [ ] `./benches/run_benchmarks.sh` (required if touching memory budgets, streaming scans, or radix spill)
