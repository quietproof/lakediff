verify: fmt-check lint test deny shear

fmt-check:
    cargo fmt --all -- --check
    taplo fmt --check Cargo.toml deny.toml .config/nextest.toml crates/*/Cargo.toml

lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
    cargo nextest run --workspace --all-features
    cargo test --workspace --doc

deny:
    cargo deny check

shear:
    cargo shear
