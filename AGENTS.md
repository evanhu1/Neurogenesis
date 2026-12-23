# Repository Guidelines

## Project Structure

The workspace contains the following components.

- `kernel/` holds what every universe shares: periodic 3D space, bodies, time,
  births, deaths, saving, threads and the net richness score.
  It knows no biology.
- `universe/` is the universe program. It has six parts: environment, genome,
  organism, brain, reproduction and mutation. `parts/mod.rs` holds their
  traits, `lib.rs` names what fills each one, and `turn/` runs them.
- `metrics/` and `views/` share metric calculations, file I/O and presentation.
- `cli/` is the sole headless research interface: run, read and score worlds.
- `sim-server/` serves worlds over HTTP and WebSockets using Axum.
- `web-client/` uses React, TailwindCSS, Vite and Three.js.

Each part's `Default` settings are the single canonical baseline. Tools must
read a universe through `parts`, never a part's internals. To tune the
universe, follow the loop in `docs/adr/010-universe-tuning.md`.

Research hypotheses, proposals, conclusions, and the experiment index belong in
`research/` and are tracked by Git. Generated research worlds, datasets, logs,
and rendered outputs belong under `artifacts/research/runs/` using the lifecycle
and stable-slug conventions in `research/README.md`; do not mix durable research
records into ignored artifact directories.

## Build & Test

- `cargo check --workspace`: fast compile check.
- `cargo test --workspace`: run all Rust tests.
- `make fmt`: format Rust code.
- `make lint`: clippy with warnings as errors.
- `cargo cli <command>`: the research tool. It rebuilds if needed. **Read
  `docs/cli.md` in full before using it.** A world is one file, output is
  text (`--json` for JSON), and `cargo cli help COMMAND` lists the options.
  Typical flow: `new w.bin --to 1500` → `show w.bin` → `kinds`, `genes`,
  `history`, `find`, `life`, `brain` for detail. `score` rates the universe
  program and logs every run; `score --vs main` compares your edit with
  `main`, `score --grid k=v,v` compares settings, and `log` lists past
  scores. Put worlds under `artifacts/`.
- `cargo run -p sim-server`: start backend on `127.0.0.1:8080`. Pass
  `--seed-genome-snapshot <path.bin>` to load a single bincode-encoded
  `OrganismGenome`; every initial organism then spawns with that explicit
  founder genome. The server does not rank or persist genomes.
- `cd web-client && npm run dev`: run frontend (Vite).
- `cd web-client && npm run build && npm run typecheck`: production build + TS.

## Coding Style

- Rust performance is a top priority: avoid unnecessary allocations/copies,
  prefer zero-cost abstractions.
- Keep Rust and web data models synchronized using this split:
  - `web-client/src/types.ts` `Api*` types must match Rust wire schema
    (`kernel/src/bodies.rs`, `universe/src/` + `sim-server/src/protocol.rs`) exactly.
  - UI-only types in `web-client/src/types.ts` may extend/derive fields, but
    must be produced by normalization in `web-client/src/protocol.ts`.
  - Do not read raw API payloads directly in feature code; normalize at the
    HTTP/WS boundary first.
  - When changing wire fields, update Rust structs, TS `Api*` types, and
    normalizers in the same change.
- DO NOT CARE ABOUT backwards compatibility.

## Testing

- Do not write new tests. The human author maintains the test suite.
- Run `cargo test --workspace` to verify existing tests still pass after changes.
- For evolution benchmarks and regression checks, run
  `cargo cli score --vs main`.

## Frontend Browser Testing

- For frontend changes, verify behavior with `agent-browser` against the local app.
- Start the backend with `cargo run -p sim-server` and the frontend with
  `cd web-client && npm run dev`.
- If needed, install once with `npm install -g agent-browser && agent-browser install`.
- Typical flow: `agent-browser open http://127.0.0.1:5173`, then use
  `snapshot`, `click`, `fill`, `get text`, and `screenshot` to exercise the UI.
- Stop any background `sim-server` or Vite processes when finished.

## Architecture Invariants

- **Determinism**: fixed config + seed = identical results. All tie-breaking
  uses organism ID ordering; action and predation sampling are deterministic
  hashes of `(seed, turn, organism IDs)`. Any change to turn logic must preserve
  determinism.
- **Canonical tick execution order** lives in
  `universe/src/turn/mod.rs::run_turn` — treat that as the source of
  truth for phase ordering.
- The food-ecology policy belongs to `universe`; only its documented
  thresholds can be set with `--set`.
- No species registry / speciation in the kernel or the universe.
