# ADR 001 · NeuroGenesis runs one continuous 3D ecology

**Status** Accepted

## Context

A saved population must behave the same in a headless experiment, a terminal
and an interactive viewer. Earlier versions included a grid world and a
separate symbolic task engine. Those experiments remain useful evidence,
but they use different world and controller representations.

## Decision

Use a deterministic Rust simulation with one [tick pipeline](world-sim/src/turn/mod.rs).
Expose it through [file-based commands](docs/cli.md) and an HTTP/WebSocket
viewer. Keep experiments and their [evidence](research/README.md) separate
from runtime policy. See the [ownership map and change ledger](docs/adr/005-governance.md)
before changing a boundary.

## Consequences

NeuroGenesis simulates a population of neural organisms living in a continuous
three-dimensional habitat. Organisms look around, steer, eat plants and carrion,
hunt, and invest energy in offspring. Reproduction and death determine which
genomes survive. The only founders enter at world creation. A population that
goes extinct stays extinct.

The ecology follows the self-reproducing simulation in `c1ecc79`, with the
simpler Hebbian brain from before reinforcement learning. Historical research
records in [research/](research/) describe earlier experiments and have been
preserved. Older world files, metric sidecars and controller snapshots use
different spatial and neural layouts. Start a fresh world for this version.

## Explore a world

Run these commands from the repository root in separate terminals.

```sh
cargo run --locked --release -p sim-server
```

```sh
cd web-client
npm ci
npm run dev
```

Open the local URL printed by Vite, normally [127.0.0.1:5173](http://127.0.0.1:5173).
The client needs WebGL 2 and connects to the server at `127.0.0.1:8080`.

- Choose **Run**, or press **Space**. **Pause** waits for the server to save the
  world. While paused, **Advance** runs a number of turns without drawing them.
- Drag to orbit, right-drag to pan, and scroll to zoom. **Whole world** frames a
  single copy of the periodic cube. **View** hides layers and lists the controls.
- Click an organism to follow it. The translucent cap shows its current field of
  view. The panel shows its energy, brain, genome and the last input its brain
  actually sensed, before that turn's movement or rotation. A dotted circle marks
  the angles for eating and attacking. Press **Esc** to stop following.
- **Ecology** shows population, food and causes of death. **Behavior** reports
  meals, attacks and survival. **Evolution** shows lineages, generations and
  inherited traits. **Find** accepts predicates such as `reproduction_ready == 1`.
- Green rosettes are plants, amber remains are edible, rocks block movement,
  and red spines damage organisms. Toggle layers to look past obstructions.
- The lineage chart in **Evolution** stacks the share of organisms by founder
  lineage. Click a band or a name to follow a living member, then **Next member**
  to visit the others. The chart follows the stream. Historical charts update when the world is saved.

The server keeps worlds in `artifacts/worlds/` by default. The browser remembers
the most recently opened world. The menu at the top left creates and opens
worlds. Each new world gets its own file. Enter a seed to replay a particular
starting population. To inspect a CLI run, put its `.bin` and matching `.metrics`
in the server's world directory, then select its name under **Saved worlds**
while paused.

Pause and select an organism, then choose **Save genome**.
The browser keeps up to 32 distinct inherited genomes in selection order.
Learned synaptic weights stay with the original organism. To seed a new
population, check **Start from saved genomes** before choosing **Create**.
Each initial organism samples uniformly from that list. Saving or removing
a genome has no effect on existing worlds. Alternatively, start the server
with `--seed-genome-snapshot PATH` for
one fixed bincode-encoded `OrganismGenome` shared by all new founders. A server
with a fixed genome rejects a second set of founders from the browser.

## How the simulation works

The canonical parameters live in [config/world.toml](config/world.toml) and
[config/seed_genome.toml](config/seed_genome.toml). The default habitat is a
cube 40 units across with 2,000 founders. Plant energy, action costs, temperature
and density are tuned for encounters in three dimensions. Movement is free
along all three axes. The simulation has no gravity or fluid dynamics.

- **Geometry.** Positions are floating-point `[x, y, z]` coordinates. Crossing
  any face wraps to the opposite face. Orientations are unit quaternions in
  `[x, y, z, w]` order. Local +X is forward, +Y is up, and +Z is right.
  Movement uses swept sphere collisions, including across the seams. The
  spatial index only accelerates searches. It never snaps a body to a site.
- **Vision.** A radial 170° field extends 85° from the nose in every direction.
  A central 30° half-angle field and eight surrounding sectors each sense red,
  green, blue and shape. Depth and opacity determine the signal. Sight range
  starts at five units and can evolve between one and ten. Eat and Attack
  share a 90° cone and a reach of 1.45 units. The settings `vision_fov_deg`
  and `interaction_fov_deg` use **full** angles. Set the latter to 60° to
  align interactions with the central visual sector.
- The **brain** has 43 input slots. The 36 visual channels are joined by
  contact ahead, energy, health, energy change, reproduction readiness and
  two previous-action inputs. Eight output logits compete with an implicit
  idle choice. Optional Hebbian learning changes weights during life.
- **Recurrence** starts off in freshly generated founders. The inherited
  `recurrent_inputs` switch starts with a 1% chance of flipping at each birth.
  When off, the previous Forward and Eat inputs read zero, hidden neurons
  replace their state each turn, and hidden-to-hidden edges stay dormant.
  When on, those inputs and any inherited recurrent connections are available,
  and hidden neurons can integrate over time. A new organism starts with fresh
  neural state. Explicitly saved founders preserve the switch they evolved.
- **Actions.** Each decision selects idle, yaw left/right, pitch up/down,
  forward, eat, attack or reproduce. The selected motor output sets the stride
  or turning angle continuously. Movement conflicts favor higher confidence,
  with ties resolved by organism ID.
- **Ecology.** Fertility determines plant sites. Eaten plants regrow at their
  original coordinates after a delay, waiting when occupied. Large organisms
  pay higher metabolic costs. Body color is a visual trait only. Attacks can
  transfer retained energy on a kill. Old age and hazards can leave carrion.
- **Reproduction** is an immediate, even energy split. A parent needs space
  for offspring and one body mass of energy after paying the action cost.
  With the initial mass and cost this requires 300.4 energy at decision time.
  The readiness input signals both conditions. If a prior birth claims the
  last opening, Reproduce is excluded before action sampling. A newborn
  inherits a mutated genome and acts starting next turn. Age of maturity
  controls the learning schedule and pruning only.

The canonical tick order is in
[Simulation::tick](world-sim/src/turn/mod.rs). The same configuration,
founder set and seed reproduce the same trajectory on the same build. Saving
and resuming preserves the random generator, plasticity, survival cohorts and
plant regrowth. The metric sidecar is bound to the exact world bytes.

## Run headless

Read the [CLI guide](docs/cli.md) for file, metric and sweep semantics.

```sh
cargo build --locked --release -p cli
CLI=./target/release/cli
WORLD=artifacts/worlds/example.bin
$CLI new --seed 7 --report-every 200 --out "$WORLD"
$CLI run-to 2000 --in "$WORLD"
$CLI state --in "$WORLD"
$CLI scorecard --in "$WORLD"
$CLI lineage --in "$WORLD"
$CLI find 'generation > 0' --fields id,x,y,z,generation,energy --limit 5 --in "$WORLD"
```

## Workspace

[ADR 005](docs/adr/005-governance.md) links every component to its state,
dependencies and outstanding decisions. Use Rust with rustfmt and Clippy,
Node 22, npm and uv. After a clean install, `make verify` runs the CI
checks, including the [comment policy](docs/adr/006-source-policy.md)
and [wire contracts](docs/adr/008-wire-contract.md). Run `make fmt` after
a dependency change. Use `make graph` for the current Cargo and browser
dependency graph in DOT format.

```sh
make web-install
make verify
```
