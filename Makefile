.PHONY: fmt lint lint-comments test check perf-test web-install web-build start

fmt:
	cargo fmt --all

lint-comments:
	uv run --no-project --python 3.12 --with tree-sitter-language-pack==0.9.0 --with tree-sitter==0.27.0 python scripts/check-comments.py

lint: lint-comments
	cargo clippy --locked --workspace --all-targets -- -D warnings

check:
	cargo check --locked --workspace

test:
	cargo test --locked --workspace

perf-test:
	cargo bench --locked -p world-sim --bench turn_throughput -- --quick

web-install:
	cd web-client && npm ci

web-build:
	cd web-client && npm run typecheck && npm run build

start:
	cargo run --locked -p sim-server --release
