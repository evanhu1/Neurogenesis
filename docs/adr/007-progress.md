# ADR 007 · Compare each migration against a fixed 3D baseline

**Status** Accepted on 2026-12-22

## Context

Deterministic trajectories make byte comparisons useful for detecting small
changes to the simulation. The existing tests cover the engine, receptors
and ledger. A reporting or adapter change can pass them and still break
saved worlds, CLI scripts or the browser.

## Decision

Use the accepted 3D revision as the reference for each independent batch.
Compare the affected interfaces after migrating their callers. Keep
diagnostic data in ignored run directories and durable conclusions here.
Use the existing human-maintained tests and add architecture lints to
`make verify`. Check the affected diff separately from the implementation
pass. The [optimization pool](005-governance.md#optimization-pool) tracks
remaining work and decisions requiring confirmation.

## Consequences

Each batch can be reviewed and reverted independently. Local replay
comparisons supplement the automated gate. The reference binaries and
worlds are local build products and are never inputs to CI. Timings from
a busy machine cannot establish a performance improvement.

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

- **Vision and learning** The same vision distance bounds now apply to
  seed validation, mutation, inherited genome checks and spawn clamping.
  Configuration owns full-to-half aperture conversion and integer world
  volume. The terrain generator keeps its original single-precision volume.
  Brain learning and diagnostics share the rate at an explicit age, with
  pending coactivation still using the next age. Four invalid configurations,
  four replays through turn 400, 213 reads, CLI files, HTTP and streaming,
  both feature builds, existing tests and lint passed.

- **Neural layout** Derive the action order and channel list from their
  enum variants. A constant check keeps idle first and outside the output
  array. The scalar list determines its own size. Genome editing, wiring,
  validation, learning and evaluation now use the same checked ID conversions.
  Keep the base aliases used by the existing human tests. Removed a duplicate
  action-bias copy and repeated edge partition logic. All 24 tests, lint,
  minimal feature build, 213 queries, CLI files, four 400-turn replays and
  the parallel sweep passed. Across six alternating pairs of 3,200 ticks on
  the same recorded world the two medians were 2,705 and 2,751 ticks/s.
  The ranges overlap. This is a regression check only.

- **Mutation fields** The existing mutation-order table now builds seed
  rates, inherited-value arrays, validated fields and the reporting catalog.
  Derive the count and destructure the array when writing back. A missing
  field breaks compilation. The text report keeps its original ordering
  for tied rates. A separate population projection supplies both initial
  and current means. All 92 gene queries matched at both endpoints, including
  short names, full names, drift and formatting. Four replays, the sweep,
  213 query lines, saved bytes, lint, minimal build and tests passed.

- **Run options and terminal state.** Command flags now borrow their arguments.
  World creation and sweeps share configuration, cadence and worker options,
  retaining the one-worker sweep default. The terminal renders the live world
  and compares its turn to the last successful save or open. A resident
  `bench 2` on main reached turn 11 from turn 9 and silently quit. It now
  warns, and saving produces the same world and history as `step 2`. The
  one-shot benchmark left turn 9 untouched. Lint, 24 tests, 68 invocations,
  213 query lines, scripted sessions, forks and serial versus parallel sweep
  comparisons passed.

- **Command ownership.** A typed command now selects the one-shot file
  mode and the execution path. The compiler requires a mode for each new
  variant. Both shells share step counts and target parsing. A past target
  still errors in file mode and leaves a resident world in place. Compared
  68 invocations, 213 queries, scripted help and invalid inputs, world files
  and sidecars with main. Workspace lint and 24 tests passed.

- **Checkpoint codecs.** Both history modes use the same buffered world read,
  trailing-byte check and explicitly flushed write. A file adapter computes
  the digest in one pass only for recorded data. The alternative of hashing
  all worlds would add work to reads without a sidecar. Review covered staged
  failures, nested destinations, rejected aliases, stale files and partial
  histories. Corrupt/trailing data, a bincode founder, explicit and disabled
  histories, 68 commands, 213 queries, HTTP and live-stream captures matched
  main. Lint and all 24 tests passed.

- **Server store.** A writer now holds authority over one validated
  name, including generated names. Only that guard saves the file and
  releases the process-local lease on drop. Snapshot, organism and research
  reads use a shared blocking worker. Step and run-to share a transaction
  while preserving step zero as one tick and past targets as no-ops. The
  server uses config directly. No callers used the redundant default loader
  or the server config re-export. Local checks covered 37 HTTP captures,
  writer conflict and release, invalid names, sorted listings, automatic
  names, submitted and fixed founders, unchanged modification times on
  no-ops, 24 tests and lint.
- **Build profiles.** Main showed different floating-point bytes between a
  debug server and a release CLI for a 31-turn fixed-founder run on seed 87.
  State and scorecard reports matched. CLI and server pairs matched exactly
  within debug and within release. Splitting the release run after turn one
  produced the same bytes. Keep comparisons within profile and defer any
  change to floating-point behavior.

- **Stream lifetime.** The WebSocket adapter owns control, cadence,
  focus updates and the distinction between pause and disconnect. It
  receives and sends through Axum directly. The redundant split and direct
  futures utility dependency are gone. HTTP and stream details both use the
  protocol conversion. The save worker owns the writer until it returns.
  Compared state and focus frames, speed changes, invalid controls, pausing,
  disconnect, a forced staging failure, close codes, subsequent writes and
  saved bytes with main. The previous checkpoint stayed readable on failure.
  The 37 HTTP captures, founder cases, help, lint and 24 tests also passed.

- **Wire contracts.** Replaced two equivalent numeric ID families with
  concrete domain types. Request bodies and normalization use the same
  declarations as the contract check. `make lint-wire` checks 46 reachable
  Rust declarations, ID aliases and geometric tuples. It rejected all ten
  temporary changes, including field loss, a changed stream tag and swapped
  numeric vitals on either side. Cargo feature inspection and payloads
  confirmed the server always includes instrumentation. The 426-frame
  replay through turn 410, 146 births, 171 deaths and four HTTP samples
  matched main. Reconstructed and saved snapshots agreed. `make verify`
  passed. Dia reported that its extension was disconnected, so no browser
  inspection was possible at this stage.

- **Feature ownership and births.** Checking `metrics` with `world-sim`
  exposed E0063 on main's conditional organism initializer. An action
  record is now a standalone type. Metrics can consume it without enabling
  runtime collection. World-sim enables its own required type feature,
  and both CLI sweeps and views request collection where they consume it.
  Retained explicit Cargo feature names. The type also owns construction
  of newborn state, including optional instrumentation. Founder and
  offspring inputs replace a bag of independent options. Production and
  existing fixture callers migrated together. No assertions changed.
  The two formerly failing combinations are in `make check`. Both minimal
  and type-only telemetry variants passed 21 tests each. The full suite,
  lint, four replays, six sweep runs, founders, files, HTTP and streams
  also matched.

- **Browser transport.** One client encodes names and query strings,
  translates failure bodies into status-bearing errors and owns raw socket
  operations. Features can send typed control messages and close the
  connection. The architecture check now also rejects raw WebSocket types
  in features. Compared 29 request results and stream frames, the saved
  snapshot, eight React markup states and the 426-frame replay. Lints,
  type checking and the production build passed.

- **Live snapshot ownership.** One pure transition in `world.ts` now serves
  a session with or without a canvas. The session sends complete snapshots
  to the display. Three.js retains the previous pose for interpolation and
  no longer processes or returns simulation state. The overlay, renderer
  and session share ordered ID lookup. The overview reads the sampled
  snapshot directly. Lint rejects renderer access to tick deltas. All 426
  replayed frames, 29 live client results, the saved snapshot and eight
  static markup captures matched. Production build and type check passed.

- **Founder policy.** The save command and its button share eligibility,
  duplicate and capacity checks. Rust owns the submission limit and the
  lint verifies the browser value. Both storage keys remain unchanged.
  Saving a genome still reports quota errors. The optional last-world hint
  can fail silently. Compared 30 storage observations including corruption,
  truncation and blocked storage. The live server accepted submitted
  founders and rejected excess or conflicting founders as before. Updated
  the temporary drift probes for the cap. Lint, all 24 tests, client replay,
  29 adapter results, eight markup states and the web build passed.

- **Resident browser session.** Replaced parallel mutable refs and React
  state with one local session and React's built-in subscription hook.
  A selection holds its complete detail. History is bounded and independent
  of the renderer. Verified 20 session states and 21 display notifications
  against the prior controller with a live server and an in-memory React
  renderer. Delaying a previous organism response kept the new focus,
  pausing during connection saved turn nine and a detached canvas still
  received the right saved turn. Two step calls in one event used to send
  two posts and hit a writer conflict. Now they send one. Exercised 3,000
  chart inputs and all eight dependency violations in disposable files.
  The wire and comment checks, build, recorded frames, adapter and static
  markup comparisons passed. Dia inspection remains outstanding.

- **Selection and busy controls.** Search, habitat, chart and picking now
  pass one organism ID to the same command. ID zero remains selectable.
  UI availability and the run button label use the four explicit session
  activities, eliminating the overloaded step flag. Checked delayed focus
  for IDs zero and two, 20 session states, 21 display notifications, command
  concurrency, storage, replay, markup, live HTTP and WebSocket results,
  architecture lints, type checking and the Vite build.

- **Saved reads.** Replaced three implementations with one scoped read
  hook across the five automatic reports, manual search and saved list.
  Removed render-time ref writes, non-null assertions and unused switches.
  In a delayed-response replay, a two-row stale answer used to overwrite
  a later 20-row result. The latest answer now wins. All 13 ordinary
  requests and panel outputs, including an invalid predicate and refreshes,
  matched. Repeated the session, storage, markup, HTTP, WebSocket, wire,
  architecture, type and build checks.

- **Cockpit.** Each report now owns its query, controls and results.
  One table pairs tab labels and rendering, with the selected type derived
  from its keys. Removed the combined tabs file and redundant focus ref.
  All 13 requests and panel captures were unchanged. Switching to IDs
  zero and one opened Inspect, retaining the same focus left a manual
  selection alone, and three series edits sent the expected columns.
  Repeated the web checks including stale search, static markup and replay.

- **Presentation.** One section heading and shared finite-number, integer
  and ratio formatters now serve eleven modules. Palette values come from
  the Tailwind theme. Preserved the compact inspector heading, SVG coordinate
  precision and pre-scaled lineage percentages. All 351 CSS declarations
  by selector matched after the palette rename. Compared eight static views
  and 13 panel captures with the renamed classes and adjacent percent text
  normalized. The rest of the web verification passed.

- **Profiling.** One counter declaration supplies the 23 snapshot fields,
  atomics, initialization, reset and reads. Kept field order, the five
  recording functions and the relaxed atomic operations. Shared setup
  across the three Criterion workloads. A separate review compared all
  phase names, brain call counts, help, missing-feature and invalid flag
  diagnostics. Five turns after warmup recorded 10,060 inter-activation
  calls at one, three and eight workers. An explicit file also matched.
  All three benchmark names ran unchanged in Criterion test mode. Setting
  its output directory avoids a second unlocked Cargo metadata invocation.
  Formatting, all lints and the 24 workspace tests passed.

- **Strict comment ban.** An unlocked build restored Cargo's generated
  prefix and passed the previous check. The lint now rejects those two
  lines. `make fmt` restored the exact tracked bytes and kept an unrelated
  comment in a disposable copy for review. Active build examples now lock
  dependency resolution. Added YAML shell blocks to syntax coverage.
  A local exercise caught all 26 comment sites in 18 temporary inputs
  without rejecting shebangs, URLs, literal delimiters or color values.
  Checked formatting, Ruff, actionlint and the clean repository lint.

- **Decision coverage.** Linked the owner map in place of a second
  component table. The documentation check now uses the retained inventory
  in ADR 005. It flags unclassified material throughout the tree, duplicate
  decision numbers and missing local targets. Confirmed that five disposable
  mistakes failed while one new valid decision passed. Reviewed the complete
  documentation diff. Only the five approved images were deleted. Comment
  and architecture checks and Ruff passed.

- **Browser boundaries.** Classified every module and shared the web
  language list between the architecture and comment checkers. The initial
  44-node, 113-edge graph stayed identical. Nine previously missed edges
  through JSX, shared modules, CommonJS, re-exports and dynamic imports now
  fail. Repeated the eight earlier violations, the 26 comment locations and
  a three-file cycle. Cycle reports now follow imports in the same direction
  as the graph. Ruff and the real architecture, comment and wire lints passed.

- **Query vocabulary.** Compared the server's 22 search fields and
  14 columns with the browser controls. Added the missing `max_health`
  hint and checked all field names, column names and default order against
  Rust. Projected every field and requested all series, the five defaults,
  an empty result and two errors. The returned data matched. Six new
  disposable contract violations and all eleven earlier ones failed.
  Panel output differed only in the intended hint relative to the previous
  UI. Repeated column changes, session and replay checks, the Rust suite,
  CLI and HTTP comparisons, Clippy, type checking and release builds.

- **Empty populations.** An extinct eight-founder world exposed a signed
  zero regression in the earlier mutation catalog migration. Summing an
  empty iterator gave negative zero. Restored the explicit positive zero
  for all 17 means. Compared the original JSON bytes with and without
  drift as part of 120 requests across six world states. Reviewed the
  historical mean function and repeated 184 gene queries and 24 tests.

- **Saved report contracts.** Scorecard, ecology and lineage now serialize
  typed projections through one ordered JSON writer. Interval text uses the
  same rate table as series. The lineage plot samples its histogram directly.
  The check now covers 63 declarations and rejects six more injected shape
  mismatches. Compared 120 requests across extinction, missing history,
  partial history, zero, nine and 230 turns. Also checked eight cutoffs,
  custom and disabled sidecars, CLI, HTTP, stream and cockpit comparisons,
  24 tests, Clippy, architecture lints and production builds. All matched.

- **Genome reports.** Grouped full and single-gene reporting with the
  population calculations. One classification supplies text and JSON
  mutation activity. Preserved sorted statistics, organism-order means,
  and the distinct drift shapes when the world or baseline is empty.
  The browser check now covers 68 declarations. All 27 malformed wire
  and field-list inputs were rejected. The 184 gene queries, 120 edge
  requests, other CLI, HTTP, WebSocket and panel captures, suite, build
  and lints passed.

- **Integration review.** Compared 504 inspection, decision and brain
  requests across seven reference worlds against the original 3D CLI.
  Outputs and diagnostics matched. Both the default and all-feature
  workspace suites passed all 24 tests. The verification target, workflow
  lint and Python checks passed. Dia was disconnected, so interactive
  browser verification remains outstanding. The optimization pool retains
  the source collector, lineage display, canvas state and inspection
  ownership work for a later pass.

- **Organism inspection.** Moved inspection, decision and brain readers
  behind the same public exports. The brain view enum now supplies the
  accepted names for the CLI and HTTP. Both activation reports use one
  sensory projection. Both graph and synapse reports use the same edge
  order. Reviewed the relocated function against its original body, removed
  temporary vectors and verified 504 text and JSON requests from seven
  worlds. All matched the 3D baseline, including missing IDs, missing
  decisions and invalid views. Also ran 68 CLI invocations, HTTP and stream
  comparisons, sidecar and report checks, workspace tests and lints.

- **Lineage display.** Eliminated the global color cache and made all three
  panels use the same numeric ID. The chart projection reads counts directly
  and keeps chronological extrema without copying the entire middle of the
  history. All 10,003 colors and 276 rendered chart states matched, including
  ties, empty histories, pins, focus zero and histories of 2,048 points.
  Stepping and pausing in Dia refreshed the saved turn from 230 to 235.
  Repeated clicks on lineage 49 selected organisms 49 and 134. Rechecked
  panel markup, delayed search, storage, stream replay, type checking, build
  and all architecture checks.

- **Canvas state and browser verification.** The world renderer now
  publishes its camera mode to the controls and both start with the same
  layer visibility. Brain fitting and painting share the input layout and
  the same label drawing for self and directed edges. Matched 173,688
  canvas operations across 193 draws with filtered and full sensors,
  recurrent edges, focus changes, zoom, pan and resizes. Checked listener
  cleanup, panel captures, replay, wire checks, types and production build.
  Dia reconnected. Verified all seven tabs, run and pause, focus, Escape,
  visibility, switching worlds from overview, brain zoom and pan, and
  founder persistence and removal. A max_health query showed 20 of 116
  matches. No console errors appeared. This completes the browser review
  deferred at the first integration.

- **Source collection.** Reproduced a missing nested file when a sibling
  shared its name. Follow the parent module's directory for both supported
  file layouts. Traversal collects all four libraries before writing and
  reports missing or ambiguous children. The architecture check also flags
  unvisited library sources. Matched all four prior bundles byte for byte
  across 39 files. Verified nested and flat children, restricted visibility,
  duplicate names, missing files, ambiguity and orphans in a disposable
  tree. Kept the npm and Node entry points, output names and delimiters.

- **CI runtime.** The first integration passed with warnings about Node 20
  actions and an empty uv cache pattern. Pinned the verified revisions of
  checkout 7.0.1, setup-node 7.2.0 and setup-uv 10.4.2. All three declare
  Node 24 for their own runtime. The application still uses Node 22. The
  cache follows the Makefile's parser pins and the job supplies the Rust
  version once. Actionlint, Python format and lint checks, a clean npm
  installation and the full verification target passed locally.

- **Tick throughput.** Stored the spatial index in flat columns and moved
  collision and mouth-target searches into the worker pool. Movement and
  interactions still commit in the original order. A target is searched
  again when it disappears or a corpse appears. Matched tick deltas, action
  records and saved bytes for 26 worlds with and without instrumentation.
  They cover widths 2 to 90, one, three and eight workers, corpses, random
  actions, recurrence and disabled plasticity. Twenty also matched with
  AVX2 disabled. A recorded 300-tick CLI run matched its world, sidecar and
  seven reports. In three alternating runs per world on a shared 32-thread
  Xeon, the default configuration ran 2.2 to 2.3 times as fast with eight
  workers and 1.5 to 1.8 times as fast with one.
