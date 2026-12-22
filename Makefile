PYTHON = uv run --no-project --python 3.12 --with tree-sitter-language-pack==0.9.0 --with tree-sitter==0.27.0 python -B

.PHONY: fmt lint lint-comments lint-architecture lint-wire graph test check verify perf-test web-install web-build start

fmt:
	cargo fmt --all
	$(PYTHON) scripts/check-comments.py --format-lockfile

lint-comments:
	$(PYTHON) scripts/check-comments.py

lint-architecture:
	$(PYTHON) scripts/check-architecture.py
	node scripts/gather-llm-context.mjs --check

lint-wire:
	$(PYTHON) scripts/check-wire.py

graph:
	@$(PYTHON) scripts/check-architecture.py --graph

lint: lint-comments lint-architecture lint-wire
	cargo clippy --locked --workspace --all-targets --all-features -- -D warnings

check:
	cargo check --locked --workspace
	cargo check --locked -p world-sim --no-default-features --all-targets
	cargo check --locked -p metrics -p world-sim --all-targets
	cargo check --locked -p world-sim --features types/instrumentation --all-targets

test:
	cargo test --locked --workspace

verify: check lint test web-build
	cargo fmt --all -- --check

perf-test:
	CRITERION_HOME="$${CRITERION_HOME:-$${CARGO_TARGET_DIR:-target}/criterion}" cargo bench --locked -p world-sim --bench turn_throughput -- --quick

web-install:
	cd web-client && npm ci

web-build:
	cd web-client && npm run typecheck && npm run build

start:
	cargo run --locked -p sim-server --release
