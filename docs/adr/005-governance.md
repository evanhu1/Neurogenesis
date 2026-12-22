# ADR 005 · Keep one simulation and one application boundary

**Status** Accepted for incremental implementation from `488012e` on 2026-12-22.

## Context

The 3D restoration retired the symbolic engine and retained its experiments.
The workspace has eight Rust packages, a browser application and historical
research tools. A single-file command, resident terminal and live server all
own parts of loading, advancing and reporting the same population. A change
to one biological rule can therefore look like a transport or reporting
change. Work is easiest to parallelize when each responsibility has one owner.

## Decision

Keep the existing crate boundaries. Move repeated decisions to the lowest
layer that already knows their inputs. Preserve the CBOR layout, bincode
founders, HTTP and stream payloads, CLI results, browser storage keys, tick
order, numeric operations and random draws. Prefer typed state and private
modules to adding another workspace package. Every batch includes migration
of its callers, a separate review of the diff and a comparison against the
existing suite or recorded behavior.

## Consequences

### Dependency and state map

Arrows in the table point from consumer to direct workspace dependencies.
Cargo rejects crate cycles. Browser edges include type imports.

| Owner | Depends on | Responsibilities and lifetime |
| --- | --- | --- |
| `config` | none | Canonical world and seed TOML, defaults for omitted fields, validation and terrain/food policies. A run owns its resolved parameters. |
| `types` | config | IDs, geometry, genome, brain and tick data. Profiling counters are process-local and feature gated. |
| `brain` | types | Generate, validate, mutate and express a genome. Evaluate and learn on an organism's runtime brain. Reuse worker scratch space. |
| `world-sim` | brain, config, types | Simulation owns RNG, live entities, regrowth queue, metrics, spatial index and worker pool. Restore transient state on load. Only `Simulation::tick` sequences phases. |
| `metrics` | types | Ledger, exposure counts, follow-up cohorts, intervals and pooled scorecard. Observations never consume simulation randomness. |
| `views` | brain, config, metrics, types, world-sim | Construct, persist and inspect worlds. Recorder owns history, including partial windows. Readers borrow state and render text or JSON. |
| `cli` | config, metrics, views, world-sim | Parse one-shot commands, drive a resident TUI, schedule independent sweep jobs and write results. |
| `sim-server` | config, types, views, world-sim | Axum routes, HTTP statuses, render schema and stream control. Each process guards one writer per named file through save. |
| Browser | HTTP and WebSocket | `worldClient` and `protocol.ts` translate transport. The session tracks selection, last save and live state. React presents samples. Three.js owns camera and GPU resources. |
| Research and tooling | CLI, archived protocols | Proposals, methods and results are indexed in [research](../../research/README.md). Historical scripts and visualizations do not participate in a simulation tick. |

### Change boundaries

- World creation resolves settings before spawning founders. A fixed server
  genome and browser-supplied founders are mutually exclusive. Newborns
  receive inherited genes and fresh runtime state.
- Lifecycle precedes shared sensing. Action selection reserves births in ID
  order. Movement resolution and interaction commit precede age, plasticity,
  delta production and observation. Preserve ordering across worker counts.
- [Checkpoint semantics](../cli.md) apply to both shells and the server.
  Per-file atomic replacement plus digest verification detects a torn pair.
  Mutations have no automatic retries. The CLI writes structured errors to
  stderr. HTTP maps failures to statuses. A paused stream acknowledges a
  completed save or reports an error.
- The default server is local, unauthenticated and permissive about origins.
  `SIM_SERVER_ADDR` changes the bind address. `RUST_LOG` sets the trace filter.
  Vite uses `VITE_API_BASE` for HTTP and derives the stream URL. Exposure
  outside a trusted environment requires a separate access-policy decision.
- Browser local storage holds a last-world hint and selected inherited genomes.
  A full snapshot starts a sequence of consecutive deltas. Match survivors
  by ID before appending births. Saved-world reads refresh after a save,
  independently of the live chart. Never substitute a rendered position for
  the position sensed by a brain.

### Optimization pool

| Batch | Evidence at baseline | Choice and verification | State |
| --- | --- | --- | --- |
| Source policy | Line, block, inline, Rust doc and config comments. Clap derives two help strings from docs. | Parse syntax, preserve help as data, lint staged and untracked sources. Compare help, build and tests. | [Done](006-source-policy.md) |
| Build | Tracked native build tree, redundant dependencies, two web lockfiles, no CI. | Trace actual consumers. Enforce package edges and deterministic builds. | Done |
| Configuration | Three readers locate the seed file. Overrides live outside config. CLI and server assemble worlds separately. | Share the input pair and construction. Compare overrides, errors and saved bytes. | Done |
| Session | CLI and TUI represent unloaded worlds, duplicate scaling and cadence. Server repeats load, save and advance. | Represent a loaded world once. Check explicit, missing and disabled histories and forks. | Done |
| Reads | Command dispatch and allowlist differ. Field names, validation and extraction repeat. | Use one dispatch and typed selection for all callers. Compare query, TUI and HTTP. | Done |
| Metrics | Duplicate interval snapshots, repeated rate selectors and completion-order sweep reduction. | Share metric vocabulary, bound scheduling and order results. Compare seed outputs and cohort counts. | Done |
| Simulation | Half-angles, learning schedule, population counts and mutation mappings cross owners. | Review each formula and caller, preserve distinct quantities, compare replay bytes and throughput. | Open |
| Server | Route handlers manually create command arguments. World-file addressing, writer leases and stream lifetime share a file. | Encapsulate leases and checkpoint I/O, preserve all routes and conflict responses. | Open |
| Browser | Renderer and controller both apply deltas, focus state is split, raw and normalized ID aliases repeat. | Pick one live owner, validate wire shape, simplify UI primitives and verify in Dia. | Open |
| Review | Historical reports and current documentation coexist. | Keep operational decisions at stable paths. Flag records below for owner review. | Done |

### Progress and evidence

- **Baseline** `origin/main` and the worktree base matched `488012e`.
  The earlier uncommitted snapshot is outside this branch. Rust 1.93 and
  Node 22.23 passed formatting, all 24 existing tests, Clippy, all targets
  and features, npm clean installation, TypeScript and the Vite build.
- **Behavior** Release seed 7, scale 15,110, one worker, cadence 13,
  food energy 70 and seed recurrence enabled. A direct watch to turn 230
  and a fork through turn 9 produced identical world and history bytes.
  The baseline also includes 15 query results, TUI output, server help and
  a six-run sweep of food energy 70 and 80 on seeds 7, 17 and 27 to turn
  240. Local evidence lives in
  `artifacts/research/runs/diagnostics/architecture-main/`.

- **Build outputs** All 1,254 entries under `target-native/` were generated
  Cargo artifacts from `dc1640e`, including an older arm64 CLI. No project
  source referenced this directory. Stop tracking the cache and ignore it
  alongside `target/`. The local files stay on disk. Verified the file hashes,
  Cargo metadata and a clean source build independent of that directory.

- **Source policy** Removed 1,099 comment nodes including two generated
  header lines. Compared non-comment syntax tokens for every touched language
  and parsed values for both baseline TOMLs. The 24 existing tests, Clippy,
  Vite, TypeScript, shell parsing and exact help, startup, watch, world and
  sidecar comparisons passed. Exercised the lint against inline, block,
  documentation, JSX, nested Rust and embedded HTML comments.

- **Configuration inputs** `config::WorldConfigSource` owns both reads, section
  lookup and the `seed.` namespace. One immutable pair supplies a whole sweep.
  Removed seven unused default aggregate types after tracing their only
  callers to Serde defaults. File omissions, stored-genome defaults and the
  actual baseline remain distinct. Removed TOML from `views`. Compared 14
  release CLI files, all six sweep runs, HTTP responses, repeated overrides,
  unknown keys and an unmodified seed configuration. Tests and lint passed.

- **World lifetime** `views::World` privately couples the simulation to its
  recorder. Constructors either produce a usable world or return an error.
  Read mode tolerates absent history. Update mode starts partial recording
  only when a path was requested. A save checks the recording destination.
  The CLI and TUI keep presentation settings only. Their watch cadence still
  works for a new, unrecorded session. The server and CLI use the same
  overrides, scaling, founder decoder and 10,000-turn default. One interval
  snapshot now supplies both the pooled and granular scorecard.
- **Review** Compared 14 CLI outputs, TUI saves, disabled and custom history,
  recovery and rejected mismatches, and HTTP responses against the original
  binaries. A live stream from turn 9 through 12 produced the same deltas,
  focused details, pause receipt and disk bytes. The concurrent step returned
  409. After save, an independent step reached 13. Tests and lint passed.

- **Dependencies** All Cargo manifests inherit versions and local paths from
  the workspace. The only criterion version in use is 0.5. Removed unused
  server test clients, an unused CLI edge, production JSON in the engine
  and excess framework features. The resolved graph went from 382 packages
  to 300. No caller referenced pnpm. Use the existing npm lockfile,
  `npm ci` and strict TypeScript checks. Passed clean installation, build,
  workspace tests, all-feature Clippy, minimal engine compilation, HTTP
  and WebSocket comparisons. npm reported 12 advisories to review separately.

- **Documentation review** The owner chose to remove only the five image
  assets in `docs/`. They had no references outside this inventory. Removed
  9 MiB in this checkout. Retain all listed instructions, historical records,
  proposals and exhibits in their original locations.

- **Web resolution** Applied npm's compatible lockfile corrections without
  changing direct ranges. Vite 7.3.8 and PostCSS 8.5.35 resolved. A clean
  install, strict type check and production build passed. Both installed
  and lockfile audits reported zero advisories at review time.

- **Enforcement** Generate the graph with `make graph` instead of tracking
  another file to update. The initial check covered 8 crates and 29 browser
  modules with 76 direct edges. Cargo metadata and syntax trees supply the
  edges, including type imports and re-exports. Guard workspace inheritance,
  allowed crate edges, renderer and contract direction, transport and storage
  ownership, a single baseline, project ADRs and the npm lockfile. A temporary
  cycle, raw API type, direct fetch, storage access, copied TOML and comment
  all failed lint as intended. Local `make verify` and actionlint passed.
  The GitHub workflow uses a read-only token and runs the same gate.

- **Organism fields** One private selection module supplies all 22 field
  names, conversions and validation for find, top and hist. Predicates
  borrow tokens and compare typed fields. Removing repeated string matching
  preserves exact ID comparisons, approximate numeric equality, ordering,
  integer presentation and histogram edges. Compared 213 query lines against
  the original executable, including 36 errors and both output formats.
  CLI, HTTP, stream replay, lint and the existing tests passed.

- **Typed reads** The CLI parses options once. Its read command enum is
  the batch allowlist and accepts both scorecard names. Axum extracts typed
  parameters and calls the same renderers without constructing synthetic
  CLI arguments. The engine's binary search now returns a borrow, reused for
  inspection, decisions, brains and live focus. Only a response owning a
  full organism needs a clone. After removing the old dispatch and string
  adapters, all 213 query lines, 14 CLI files, HTTP responses, stream
  frames, lint and existing tests matched or passed.

- **Reporting windows** Pool counts in the interval owner, including the open
  interval and the last tenth of rows rounded up. Readers iterate directly
  or materialize only the requested tail. Per-tick columns and per-interval
  population retain separate clocks. Sweeps and time series use the same
  five rate selectors, including missing denominators. Removed three unused
  mean helpers. Eight reporting cutoffs matched the baseline, including a
  new world and transitions between ten and eleven windows. Persisted CLI
  results, the six-run sweep, 213 queries, lint and tests passed.

- **Sweep order** Reproduced a seed reordering at three workers. Keep the
  scoped workers separate from the simulation's internal pool. Each worker
  takes an exclusive result slot in grid and seed order. Resolve TOML once
  per cell and carry either a scorecard or an error per run. The same
  aggregate supports baseline differences, terminal output and persisted
  results. A three-worker six-run sweep matched the original serial result
  byte for byte. One and three workers also matched for four zero-turn runs
  and a grid with eight successes and four errors. Tests, lint and all query
  comparisons passed.

- **Ecology** Tick ingestion now produces the recorded sample in the same
  pass over removals. The three current-population readers share a census
  and a typed partial scorecard. Text and JSON use the same trajectory and
  death totals. Downsample directly into at most 40 bucket means. Sweep
  workers still discard per-tick samples. Verified sidecar and checkpoint
  bytes, eight reporting cutoffs, mixed and zero-length sweeps, HTTP reads,
  stream replay, 213 queries, CLI files, tests and lint.

- **Presentation statistics** Stats consumes one iterator, sorts once and
  serializes directly. Lineage counts preserve the species-ID tie break
  without inserting into the middle of an ordered vector. Time series
  reuse their plotting buffer. Formatting, all 213 queries, eight reporting
  cutoffs, tests, lint and four 400-turn comparison worlds matched. The
  wide-angle case includes the expected missing organism after a death.

### Pending confirmation

Keep the active 170° and 90° full apertures. The historical cone comparison
also explores 60°. Changing the default, changing founder selection,
introducing authentication, changing file formats or making locks span
processes would alter behavior or deployment assumptions.

### Non-ADR inventory

The owner approved retaining the non-ADR material below except the five
images. Counts refer to the starting revision.

| Group | Paths | Purpose |
| --- | --- | --- |
| Instructions | `AGENTS.md`, its `CLAUDE.md` symlink and `.claude/skills/autoresearch/SKILL.md` | Agent rules and an older research workflow. The skill references retired commands. |
| Research navigation | `research/INDEX.md`, `research/BRIEF.md`, `research/archive/README.md`, `research/templates/experiment.md` | Evidence ledger, historical objective, archive map and template |
| Research evidence | `research/archive/experiments/*.md` (91), `research/archive/reports/*.md` (21), `research/proposed/*.md` (11) | Empirical results, audits and unexecuted proposals |
| Historical design | `research/archive/redesign.md`, `research/archive/legacy-operating-procedure.md` | Superseded designs and operational history |
| Exhibits | `research/archive/atlas.html`, `research/demos/README.md`, `research/demos/learning.html` | Historical interactive presentations and replay instructions |
| Images | `docs/demo.gif`, `docs/evaluation.png`, `docs/hero.png`, `docs/inspector.png`, `docs/world.png` | Removed with owner approval |
