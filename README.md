# ADR 001 · NeuroGenesis runs one continuous 3D ecology

**Status** Accepted

## Context

A saved population must behave the same in a headless experiment, a terminal
and an interactive viewer. Earlier versions included a grid world and a
separate symbolic task engine. Those experiments remain useful evidence,
but they use different world and controller representations.

## Decision

Use a deterministic Rust simulation with one [turn order](universe/src/turn/mod.rs).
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
- Click an organism to follow it. The translucent sphere shows its sight
  range. The panel shows its energy, brain, genome and the last input its brain
  actually sensed, before that turn's movement or rotation. **Sight** maps where
  each receptor points, with ahead at the center and behind at the rim. Press **Esc** to stop following.
- **Ecology** shows population, food and causes of death. **Behavior** reports
  meals, attacks and survival. **Evolution** shows lineages, generations and
  inherited traits. **Find** accepts predicates such as `reproduction_ready == 1`.
- Green rosettes are plants. Edible carrion keeps the color of its body. Only food
  and organisms occupy space.
- The lineage chart in **Evolution** stacks the share of organisms by founder
  lineage. Click a band or a name to follow a living member, then **Next member**
  to visit the others. **View** can color the animals the same way.
- Reports and **Find** read the running world. They refresh every two seconds
  during a run.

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
one fixed bincode-encoded genome shared by all new founders. A server
with a fixed genome rejects a second set of founders from the browser.

## How the simulation works

Each part of the [universe](universe/src/) keeps its own constants.
The default habitat is a cube 40 units across with 2,000 founders. Organisms move freely
along all three axes. The simulation has no gravity or fluid dynamics.

- **Geometry.** Positions are floating-point `[x, y, z]` coordinates. Crossing
  any face wraps to the opposite face. Orientations are unit quaternions in
  `[x, y, z, w]` order. Local +X is forward, +Y is up, and +Z is right.
  Movement uses swept sphere collisions, including across the seams. The
  spatial index only accelerates searches. It never snaps a body to a site.
- **Vision.** The genome holds a list of visual receptors. Each one has an
  axis in the body frame and a focus. A receptor adds the color of every body
  in range, scaled by `(1 - distance / range)²` and by
  `exp(focus * (cos(angle) - 1))`, where the angle is measured from its axis.
  Each color sum `x` reaches the brain as `x / (1 + x)`. Bodies do not hide
  each other. Focus 0 senses all directions equally, like a scent. A higher
  focus narrows the view. Founders start with one forward receptor at focus 0.
- **Receptor evolution.** Births can shift a receptor, duplicate one with its
  connections, or delete one. A duplicate shares its parent's connection
  weights equally, so behavior changes little at first. Every sensory input
  adds to metabolism. A genome can hold up to 32 receptors, or none.
- **Sight range** is the same for every organism. `vision_distance` sets it,
  from one to ten units. The default is five.
- **Reach.** Eat and Attack share a 90° cone and a reach of 1.45 units.
  `interaction_fov_deg` sets the full angle of that cone.
- The **brain** senses energy and health, plus red, green and blue light for
  each visual receptor. Five motor neurons activate independently. All five
  can fire in one turn. Zero effort means rest.
- **Recurrence** starts off in generated founders. A gene with a 1% default
  flip probability per birth enables it. With the gene off, hidden-to-hidden
  links stay dormant and hidden state resets each tick.
- **Movement.** Thrust ranges from 0 to 1 world unit per turn. Yaw and pitch
  share one 45° turn limit. Positive yaw steers right and positive pitch steers
  up. The organism turns once, then moves along its new heading. Higher thrust
  wins conflicting paths, with ties resolved by organism ID.
- **Mouth.** Positive drive attempts to eat and negative drive attempts to
  attack. Magnitude sets the chance per turn. A drive of −1 always attempts
  an attack. A bite uses the closest target inside the cone after movement.
  A blocked organism can still bite. An escaping target can move out of reach.
- **Energy.** Each unit of thrust, full turn, mouth attempt and split costs
  `motor_energy_cost`, initially 0.4. A half stride plus a quarter turn costs
  0.3. A failed bite or blocked stride still costs energy. Health recovers by
  up to 10% of maximum health per turn, falling linearly to zero recovery at
  one unit of total effort. Passive metabolism applies even at rest.
- **Reproduction.** The fifth output independently sets the probability of a
  split when eligible. At sensing a parent needs an open site and one body
  mass of energy plus the split fee. After charging the other motors, the
  simulator rechecks funding and resolves site claims in ID order before
  movement. A successful split divides the remaining energy evenly. The child
  first acts next turn.
- **Ecology.** Eaten plants regrow at fertile sites after a delay, waiting
  while occupied. Larger bodies cost more to maintain. Body color is visual,
  and a corpse keeps it.
  Kills can transfer retained energy or leave carrion. Old age can also leave
  carrion.

The `seed` settings specify the initial number
of hidden neurons and connections. Each genome then stores the actual hidden
neurons, five motor biases and a sorted list of connections. The inspector
shows both inherited and expressed link counts. Dormant connections and links
pruned during life remain heritable.

- **At birth**, the shared `evolution` settings control mutation. The weight operation has a 50% chance of firing and
  changes one existing link. Other operations have independent draws.
  With recurrence off, inserting a hidden neuron requires a direct connection
  from an enabled sensor to a motor. An ineligible draw leaves the link
  intact. Body mass, lifespan, visible color and visual receptors
  still evolve.
- **During life**, the learning gain and eligibility trace retention come from
  the genome. The world's `learning` settings double the gain before age 50,
  limit each weight change to 0.05 per turn, and allow pruning every ten turns
  from age 50. Learning age has no effect on reproductive readiness. Offspring
  express their own wiring with fresh state.
- **For comparisons**, `--set global_mutation_rate_modifier=0` makes an
  exact inherited copy at every birth. Learning still runs. Use
  `--set runtime_plasticity_enabled=false` to disable it separately.

The turn order is in [universe/src/turn/mod.rs](universe/src/turn/mod.rs). The same configuration,
founder set and seed reproduce the same trajectory on the same build. Saving
and resuming preserves plasticity, survival cohorts and plant regrowth.
Founder placement, genome sampling and plant randomness use separate streams.
Each mutation stream uses the world seed, parent ID and that parent's birth
count. The metric sidecar is bound to the exact world bytes.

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

## Tune the universe

The simulation is two crates. [`kernel/`](kernel/) holds space, time, bodies
and the score. [`universe/`](universe/) is a single program that holds
everything else, in six parts: environment, genome, organism, brain,
reproduction and mutation. Tune a part's constants, or replace the part; the
tools keep working. Edit the program, rebuild, and score it.

```sh
./target/release/cli richness --seeds 1,2,3,4 --to 1500
```

`richness` counts the new kinds of life that inheritance made successful.
`program_bytes` is the size of the program. Raise the first and lower the
second. [ADR 010](docs/adr/010-universe-tuning.md) explains the score, the
loop and the results so far.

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
