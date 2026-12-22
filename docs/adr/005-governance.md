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
| [`config`](../../config/) | none | Canonical world and seed TOML, defaults for omitted fields, validation and food policy. A run owns its resolved parameters. |
| [`types`](../../types/) | config | IDs, geometry, genome, brain and tick data. Profiling counters are process-local and feature gated. |
| [`brain`](../../brain/) | types | Generate, validate, mutate and express a genome. Evaluate and learn on an organism's runtime brain. Reuse worker scratch space. |
| [`world-sim`](../../world-sim/) | brain, config, types | Simulation owns RNG, live entities, regrowth queue, metrics, spatial index and worker pool. Restore transient state on load. Only `Simulation::run_tick` sequences phases. `tick` and `advance_n` run it inside the worker pool. |
| [`metrics`](../../metrics/) | types | Ledger, exposure counts, follow-up cohorts, intervals and pooled scorecard. Observations never consume simulation randomness. |
| [`views`](../../views/) | brain, config, metrics, types, world-sim | Construct, persist and inspect worlds. Recorder owns history, including partial windows. Readers borrow state and render text or JSON. |
| [`cli`](../../cli/) | config, metrics, views, world-sim | Parse one-shot commands, drive a resident TUI, schedule independent sweep jobs and write results. |
| [`sim-server`](../../sim-server/) | config, types, views, world-sim | Axum routes, HTTP statuses, render schema and stream control. Each process guards one writer per named file through save. |
| [Browser](../../web-client/) | HTTP and WebSocket | `worldClient` and `protocol.ts` translate transport. The [session](009-browser-session.md) tracks selection, last save and live state. React presents samples. Three.js owns camera and GPU resources. |
| Research and tooling | CLI, archived protocols | Proposals, methods and results are indexed in [research](../../research/README.md). Historical scripts and visualizations do not participate in a simulation tick. |

### Change boundaries

- World creation resolves settings before spawning founders. A fixed server
  genome and browser-supplied founders are mutually exclusive. Newborns
  receive inherited genes and fresh runtime state.
- Lifecycle precedes shared sensing. Parents reserve births in ID
  order. Movement resolution and interaction commit precede age, delta
  production and observation. Plasticity reads only an organism's own brain
  and next age, so it runs with that organism's evaluation. Preserve
  ordering across worker counts.
- [Checkpoint semantics](../cli.md) apply to both shells and the server.
  Per-file atomic replacement plus digest verification detects a torn pair.
  Mutations have no automatic retries. The CLI writes structured errors to
  stderr. HTTP maps failures to statuses. A paused stream acknowledges a
  completed save or reports an error.
- The default server is local, unauthenticated and permissive about origins.
  `SIM_SERVER_ADDR` changes the bind address. `RUST_LOG` sets the trace filter.
  Vite uses `VITE_API_BASE` for HTTP and derives the stream URL. Exposure
  outside a trusted environment requires a separate access-policy decision.
- Profiling counters aggregate across worker threads only with the
  `profiling` feature. Reset between workloads. The phase report accepts
  `WORLD_SIM_INTENT_PARALLEL_THREADS` for the performance fixture. An
  explicit `--config` takes precedence. Criterion uses its normal output
  directory under `target` unless an environment override is supplied.
- Browser local storage holds a last-world hint and selected inherited genomes.
  A full snapshot starts a sequence of consecutive deltas. Match survivors
  by ID before appending births. Saved-world reads refresh after a save,
  independently of the live chart. Never substitute a rendered position for
  the position sensed by a brain.

### Optimization pool

See [ADR 007](007-progress.md) for verification evidence by batch. Each
completed entry includes its caller migrations and retirement of the
replaced implementation.

| Batch | Evidence at baseline | Choice and verification | State |
| --- | --- | --- | --- |
| Source policy | Line, block, inline, Rust doc and config comments. Clap derives two help strings from docs. | Parse syntax, preserve help as data, lint tracked and new sources. Compare help, build and tests. | [Done](006-source-policy.md) |
| Build | Tracked native build tree, redundant dependencies, two web lockfiles, no CI. | Trace actual consumers. Enforce package edges and deterministic builds. | Done |
| Configuration | Three readers locate the seed file. Overrides live outside config. CLI and server assemble worlds separately. | Share the input pair and construction. Compare overrides, errors and saved bytes. | Done |
| Session | CLI and TUI represent unloaded worlds, duplicate scaling and cadence. Server repeats load, save and advance. | Represent a loaded world once. Check explicit, missing and disabled histories and forks. | Done |
| Reads | Command dispatch and allowlist differ. Field names, validation and extraction repeat. | Use one dispatch and typed selection for all callers. Compare query, TUI and HTTP. | Done |
| Metrics | Duplicate interval snapshots, repeated rate selectors and completion-order sweep reduction. | Share metric vocabulary, bound scheduling and order results. Compare seed outputs and cohort counts. | Done |
| CLI state | The terminal caches turn, width, population and a dirty flag independently. Flags are parsed repeatedly. | Derive display state from the active world and share option handling. Check command diagnostics and scripted saves. | Done |
| Checkpoint | Repeated serialization paths handle digesting and ordinary saves. | Share the codec path while retaining one-pass hashing, partial histories and atomic file replacement. | Done |
| Simulation | Half-angles, learning schedule, population counts and mutation mappings cross owners. | Review each formula and caller, preserve distinct quantities, compare replay bytes and throughput. | Done |
| Instrumentation | Checking metrics and world-sim together fails with a missing field. The state definition and initializers use different crate features. | Give the state type one constructor. Verify minimal, mixed and full feature builds and replay bytes. | Done |
| Server | Route handlers manually create command arguments. World-file addressing, writer leases and stream lifetime share a file. | Encapsulate leases and checkpoint I/O, preserve all routes and conflict responses. | Done |
| Data contracts | The web client has extensive wire aliases and handwritten field mirrors. | Keep a normalized boundary and [check field drift against Rust](008-wire-contract.md). | Done |
| Transport | Each endpoint builds a URL. Raw socket states and HTTP error casts reach the session. | Centralize addressing, errors and normalized frame delivery. Compare responses and frames. | Done |
| Browser storage | The founder panel and command duplicate capacity and membership policy. The last-world key has separate handling. | Keep distinct persistence error policies and one founder admission rule. Verify stored data and errors. | Done |
| Saved reads | Saved-world reads have separate stale response handling, active flags and several refresh triggers. | Review request identity and revision handling. Keep saved and live reads distinct. | Done |
| Browser | Renderer and controller both apply deltas, focus state is split, raw and normalized ID aliases repeat. | Pick one live owner, validate wire shape, simplify UI primitives and verify in Dia. | Done |
| UI commands | Focus takes IDs in some panels and whole organisms in others. Busy flags are combined differently by controls. | Use one selection input and derive availability from the active operation. | Done |
| Cockpit | Six independent reports, tab keys and routing share one implementation file. | Separate by read and derive navigation from the tab list. Compare requests, rendering and selection. | Done |
| Design system | Repeated numeric formats, captions and colors appear across cockpit, controls and inspection. | Share identical presentation rules and keep context-specific semantics. | Done |
| Profiling | The same 23 counters appear in snapshot, state, constructor, reset and read lists. Benchmark setup repeats three times. | Define counters once and share benchmark setup. Compare call totals, disabled builds and existing workload names. | Done |
| Tick throughput | Vision, collision and target searches chase pointers per body. Movement and interactions search on one thread. Each parallel phase wakes the pool. | Store the spatial index in flat columns and search in parallel, then commit in the original order. Compare every tick and saved bytes. | Done |
| Query contracts | Find omits max_health. Series and default columns are restated by the client. | Check the browser query vocabulary against Rust. Exercise valid fields, empty results, errors and column toggling. | Done |
| Source coverage | The working-tree lint allows a regenerated Cargo header, and the documentation check only covers known active paths. | Keep committed sources comment-free and identify unclassified documentation. Exercise generated and authored inputs. | Done |
| Boundaries | The browser graph checks many direct dependencies but skips imports through shared root modules. | Check all paths to a restricted layer, preserve appropriate pure imports and inspect the graph. | Done |
| Source tools | The context collector guesses Rust module paths and emits comment-shaped file delimiters. | Compare bundled modules and distinguish human-readable output from checked source. | Done |
| Saved reports | JSON keys and flattened metric fields are unverified in the CLI and browser reports. | Serialize typed scorecard, ecology and lineage shapes. Compare recorded, partial and disabled histories and introduce drift checks. | Done |
| Genome reports | Mean, group, mutation state and optional drift are assembled as JSON and described separately in the browser. | Use the same typed statistics for both renderers and check omitted versus null baselines. | Done |
| Lineage display | A process-wide color cache outlives sessions. The chart duplicates lookup and builds a transient map of all selected series. | Keep colors pure and compare ranking, pins, ties, history extremes and display output. | Done |
| Canvas state | Camera mode and visibility defaults have multiple owners. Brain layout recomputes on redraw and resize. | Trace the drawing lifetimes and compare recorded rendering operations with retained settings. | Done |
| Reader ownership | The root of views mixes per-organism inspection with scorecards and context. Inspect and extended inspection use different source files. | Join related read functions under their existing public names. Review public exports and compare CLI and API results. | Done |
| CI runtime | The integration job reported forced Node runtime upgrades and a uv cache with no matched inputs. | Pin actions with Node 24 support and use the Makefile containing the lint dependencies as the cache key input. | Done |
| Review | Historical reports and current documentation coexist. | Keep operational decisions at stable paths. Flag records below for owner review. | Done |

### Pending confirmation

Keep the active 170° and 90° full apertures. The historical cone comparison
also explores 60°. Changing the default, changing founder selection,
introducing authentication, changing file formats or making locks span
processes would alter behavior or deployment assumptions. Compare replay
bytes within one build profile. Requiring bit-for-bit equivalence across
compiler profiles needs a separate numeric policy. Main already produces
slightly different floating-point values in debug and release mode.

### Non-ADR inventory

The owner retained the material below. The architecture check reads the
Paths column to distinguish these records from new project documentation.
Flag additional exceptions for review before extending this table. Counts
refer to the starting revision.

| Group | Paths | Purpose |
| --- | --- | --- |
| Instructions | `AGENTS.md`, its `CLAUDE.md` symlink and `.claude/skills/autoresearch/SKILL.md` | Agent rules and an older research workflow. The skill references retired commands. |
| Research navigation | `research/INDEX.md`, `research/BRIEF.md`, `research/archive/README.md`, `research/templates/experiment.md` | Evidence ledger, historical objective, archive map and template |
| Research evidence | `research/archive/experiments/*.md` (91), `research/archive/reports/*.md` (21), `research/proposed/*.md` (11) | Empirical results, audits and unexecuted proposals |
| Historical design | `research/archive/redesign.md`, `research/archive/legacy-operating-procedure.md` | Superseded designs and operational history |
| Exhibits | `research/archive/atlas.html`, `research/demos/README.md`, `research/demos/learning.html` | Historical interactive presentations and replay instructions |

The only approved documentation removals were `docs/demo.gif`,
`docs/evaluation.png`, `docs/hero.png`, `docs/inspector.png` and
`docs/world.png`.
