# ADR 002 · Make each world an explicit checkpoint

**Status** Accepted

## Context

A researcher needs to branch a population at a known turn, reproduce runs,
and compare the same measurements across the terminal and browser. A process
identifier cannot recover a population once the process exits.

## Decision

Make the checkpoint the unit of exchange. Run one command per invocation,
allow several reads to share a load, and keep a world in memory only for an
interactive session or live stream. Pair resumable observations with the
exact simulation bytes. Use the same read functions for HTTP and the CLI.

## Consequences

Forks can be moved and replayed without a service. A world and its optional
history require a single writer. The server coordinates its own writers.
Independent CLI processes must use distinct output paths.

Build and run the CLI from the repository root.

```sh
cargo build --locked --release -p cli
CLI=./target/release/cli
$CLI help
```

Each one-shot command reads an explicit world, runs once and exits. Use
`cli COMMAND` or `cli world COMMAND`. Output defaults to JSON. Use `--text`
for a terminal summary. Invalid commands and fields report an error on stderr.

## Start a run

```sh
DIR=artifacts/research/runs/diagnostics/first-world
mkdir -p "$DIR"
$CLI new --seed 7 --report-every 200 --out "$DIR/start.bin"
$CLI watch 2000 --every 250 --in "$DIR/start.bin" --out "$DIR/run.bin"
$CLI state --in "$DIR/run.bin"
$CLI food --in "$DIR/run.bin"
$CLI scorecard --in "$DIR/run.bin"
```

- `new --out WORLD` creates a world at turn zero. The default configuration
  comes from `config/world.toml` and the adjacent `config/seed_genome.toml`.
  `--config PATH` chooses a different world file and reads its sibling seed
  genome configuration.
- `--seed N` specifies the random seed. `--seed-genome-snapshot PATH` loads a
  single bincode-encoded `OrganismGenome` for every initial founder. Otherwise
  each founder receives an independently sampled seed genome. All later
  organisms are offspring of parents in the same world.
- `--set KEY=VALUE` overrides a world field in memory. Repeat it for multiple
  fields, for example `--set food_energy=70 --set runtime_plasticity_enabled=false`.
  Use the `seed.` prefix for fields in the seed genome file. Unknown keys
  fail. The hidden food policy belongs to the config crate.
- `--set vision_fov_deg=170 --set interaction_fov_deg=60` sets the full widths
  of the radial visual field and the shared Eat and Attack cone. Vision must
  exceed the central 60° and can extend to 180°. The interaction cone must be
  positive and fit within vision. The default interaction width is 90°.
- New seed genomes have `recurrent_inputs=false` and a starting 1% probability
  of toggling this gene at each birth. `--set seed.recurrent_inputs=true`
  enables both previous-action inputs and hidden recurrence in new seed
  genomes. `--set seed.mutation_rate_recurrent_inputs=0` fixes the switch
  across generations. Effective mutation probabilities are capped at 0.5
  after the global multiplier. A supplied genome carries its own genes.
- `--scale WIDTH,POPULATION` overrides the cube side length and initial
  population target, and marks the run as scaled. For example, `--scale 20,250`
  keeps the default founder density. Placement requires space, so a crowded
  world may start with fewer founders. `--threads K` sets intent workers.
- `--report-every R` sets the metric interval in turns at creation. The CLI
  default is 10,000. The web client requests 100 for interactive worlds.

## Advance, fork and resume

| Command | Effect |
| --- | --- |
| `step [N] --in WORLD` | Advance by N turns, default one |
| `run-to T --in WORLD` | Advance to absolute turn T |
| `watch T --every E --in WORLD` | Advance to T and emit newline-delimited progress every E turns |
| `bench [N] --in WORLD` | Time N turns and discard the advanced state |

World state is CBOR. The file includes RNG state, coordinates, orientations,
genomes, runtime brains, terrain, food and scheduled plant regrowth.
The engine reconstructs its spatial search index on load. Use a new world for
this version. Previous 2D and neural-controller snapshots are incompatible.

Mutating commands write to `--in` unless `--out PATH` specifies a fork. To
make a manual checkpoint copy both `name.bin` and `name.metrics` to the new
stem. Advance distinct forks independently. Avoid writing to the same file
from two processes, including a running server stream.

The sibling `name.metrics` holds the living population ledger, per-turn
samples, unfinished survival cohorts and interval counts. It also stores a
SHA-256 digest of the world bytes. CLI, TUI and server reject stale or
unrelated histories even when the seed and turn match. Each file is staged
and renamed individually. A mismatch after an interrupted write requires
restoring the matching pair or moving the sidecar aside.

- With `--metrics PATH`, new worlds and in-place updates use the named file.
  On a fork this flag identifies the input history. The output gets its own
  sibling. Forks need different stems so their histories stay separate.
- `--no-metrics` skips the sidecar. A mutating command removes a stale
  sibling at its output, including for an in-place update. Reads leave both
  files unchanged. Recording consumes no simulation randomness.
- If the history is absent, the next recorded advance starts at the current
  turn. Results are marked `partial` when earlier turns are missing. Earlier
  meals and unobserved births are excluded.

## Inspect a world

Reads use `--in WORLD` and leave files untouched.

| Command | Output |
| --- | --- |
| `turn` | Current turn |
| `state` | Population, energy, health, age, generation, volume and latest events |
| `scorecard` | Recorded outcomes, counts, exposure and per-interval history |
| `eco` | Ecological rates, deaths by cause and recorded population and food history |
| `food` | Plant and corpse counts, energy, density per cubic unit and queued regrowth |
| `lineage` | Generation distribution, mean parent age at birth and population by founding lineage |
| `genome [--gene G] [--drift]` | Inherited trait distributions and optional change in mean since recording began |
| `inspect ID` | Position, orientation, state, brain size and lifetime counters |
| `brain ID --view summary` | Brain summary, also available as `synapses`, `activations` and `dot` |
| `decide ID` | Last decision, sensory activations and action probabilities when available |
| `top FIELD [N]`, `hist FIELD` | Rankings or a histogram |
| `find EXPR [--fields LIST] [--limit N]` | Living organisms matching numeric comparisons |

Quote shell predicates containing comparison operators. Positions are continuous
coordinates in `[0, world_width)` on all three axes. The first and last points
on an axis are neighbors across the seam. A predicate uses the stored numeric
coordinate. Join comparisons with `and` or `or`, evaluated left to right.

```sh
$CLI find 'generation > 0 and z < 10' --fields id,x,y,z,energy,age --in "$DIR/run.bin"
$CLI top energy 5 --in "$DIR/run.bin"
$CLI hist z --in "$DIR/run.bin"
```

Supported fields are `id x y z energy health max_health age generation species
consumptions plant prey reproductions neurons synapses vision body_mass
reproduction_ready recurrent_inputs hebb_eta hue`. `species` is the founder's
ID. An individual's `reproductions` counts offspring born. Its lifetime `prey`
count includes scavenged meals. Both binary fields accept 0 or 1.

`inspect` and `find` report readiness at the saved position and energy. The
`ReproductionReady` sensor in `decide` reflects the last sensing phase, after
passive metabolism. `reproduction_available` reflects the last action mask,
including any space reserved by earlier births. A masked Reproduce has zero
probability, including under random actions. A newborn first acts next turn.

```sh
$CLI find 'reproduction_ready == 1' --fields id,energy,body_mass,recurrent_inputs --in "$DIR/run.bin"
$CLI genome --gene recurrent_inputs --in "$DIR/run.bin"
```

Use `query` to share a single load across multiple reads. Within the input
stream, supply plain commands without shell quotes or the world path.

```sh
$CLI query --in "$DIR/run.bin" <<'END'
turn
state
find x > 12 and y < 20 and z >= 5 --fields id,x,y,z --limit 5
top generation 5
lineage
END
```

## Metrics

`scorecard` pools the counts in the final tenth of recorded intervals, rounded
up and including the open interval. The window excludes `window_start_tick`
and includes `window_end_tick`. Inspect `counts` for the exact numerators and
denominators and `granular.intervals` for the full trajectory. A short interval
contributes only its actual observations. A rate with no denominator is null.

- `plant_consumption_rate`, `prey_consumption_rate` and
  `carrion_consumption_rate` measure plant meals, direct meals on a kill and
  scavenged remains per organism turn. Every decision counts, including idle
  actions, founders and living organisms. A kill with `consume_on_kill=false`
  contributes to kills alone unless the remains are later scavenged.
- `attack_opportunity_rate` measures the fraction of decisions with a
  targetable organism in reach at sensing that selected Attack. Movement and
  other actions can change the target before the attack resolves.
- `offspring_survival_rate` is the fraction of offspring alive at age 100.
  Each observed birth enters the denominator exactly 100 turns later, even
  if it died before that age. Younger cohorts wait for full follow-up.
- `living_descendants` is a point count at the end of the window. The
  `pillars` command is an alias for the same ecological scorecard.

`timeseries [--cols LIST] [--last K]` reads recorded histories. Per-turn columns
are `population descendants food births deaths consumptions predations reproductions`.
Interval columns are the five metrics above and `pop` for living descendants at
the end of the interval. Each series has its own cadence.

## Compare configurations

`ecology` is an alias for `sweep`. Each combination of overrides and seeds
starts a separate world. The CLI writes a timestamped JSON result under
`--out-dir` (default `artifacts/research/runs/`) and prints its path. The
grid here is the Cartesian product of experimental parameter values.

```sh
$CLI ecology --grid food_energy=70,80 --seeds 7,17,27 --to 2000 \
  --baseline food_energy=80 --report-every 200 --threads 2 --jobs 3 \
  --out-dir "$DIR/comparison"
```

Supply additional `KEY=v1,v2` tokens after `--grid` for more dimensions. The
optional `--baseline` identifies a cell for reporting differences. `--jobs`
limits concurrent worlds and `--threads` sets the intent workers per world.
The result file keeps each seed's pooled scorecard under `runs` alongside
the summary for each configuration. The grid order and then the supplied seed
order determine both successful and failed rows. Each mean uses only finite
values from that configuration, in seed order. A missing denominator gives
a missing rate. A difference requires means for both cells.

## Interactive terminal

`cli tui --in WORLD` opens a resident world. `cli tui --new --seed 7` starts
one in memory. Enter ordinary commands in the prompt. Use `save [PATH]` to
persist a checkpoint, `help` to see commands and `quit` to exit. Unsaved changes
stay in memory until an explicit save. In the terminal, `bench` advances that
same resident world. The quit warning applies whenever its turn has changed
since opening or saving. Use `quit!` to discard changes immediately.
