# ADR 010 · Tune the universe as a program

**Status** Accepted on 2026-12-22

## Context

The tuner in the fine-tuning argument chooses the laws of a universe. Here
the tuner is a language model and the laws are source code. It needs one
program to edit, one number to raise and one cost to lower. The old engine
spread the laws over four crates and two TOML files. Its scorecard rewarded
particular behaviors, such as eating prey, which a program can fake.

## Decision

Split the simulation into two crates.

- [`kernel`](../../kernel/) holds what every universe shares: periodic 3D
  space, bodies, time, births, deaths, saving, threads and the score.
- [`universe`](../../universe/) is the program. It holds everything else.
  Its first version reproduces the earlier simulation exactly.

The kernel knows no biology. It moves organisms and items, and it treats
their genomes, living state, item kinds and counters as opaque data. What a
plant is, how an organism dies and what counts as a meal are the universe's
business.

A program implements `kernel::Universe`. `start` places the first life and
`step` runs one turn. The kernel advances time, applies the changes and
records them. The program is linked at compile time. Edit it in place and let
Git hold the variants.

### The six parts

A universe has six parts. Each has a small trait in
[`parts/mod.rs`](../../universe/src/parts/mod.rs), its own source and, except
reproduction, its own group of constants.

| Part | Decides | Today | Constants |
| --- | --- | --- | --- |
| Environment | World size, sunlight by hour, depth and latitude, vents, blooms of plankton and their scents, what a body leaves behind | `Sea` | `environment` |
| Genome | Founders, valid genomes, body, diet and scent, the traits reports show | `OrganismGenome` | `genome` |
| Organism | Living costs, sensing, steering, leaping, stamina, digesting, healing, biting | `kernel::Organism` | `organism` |
| Brain | Senses in, five motor drives and five wants out; learning; upkeep | `BrainState` | `brain` |
| Reproduction | When to breed, with whom or alone, where, the energy given, how genes mix | `Splitting` | none |
| Mutation | How a genome changes at birth | `MutationRates` | `mutation` |

[`lib.rs`](../../universe/src/lib.rs) names the type that fills each part, and
[`turn/`](../../universe/src/turn/) runs them in order. To change a part, edit
it. To replace one, implement its trait and change its alias:

```rust
pub type Brain = Reflex;
```

`parts/mod.rs` also holds the plain data every part and tool shares: `Life`,
`Senses`, `Drives`, `MotorCommand` and `Food`. An organism always has health,
stamina, a gut, a mouth, five motors and a want for each of the five signals it
can follow: food, mates, its own kind, threats and light. It need not have neurons:
`Brain::network` returns a neural network only if there is one.

The commands, reports, server and browser read a universe only through these
traits and shared data. Trait names come from `Genome::TRAITS`. The Brain
panel appears only when there is a network. We checked this by replacing the
genome, brain and mutation with a 30-number reflex table. Every tool worked
without an edit.

### Net richness

Richness counts **new kinds of life that inheritance made successful**. A
birth starts a new kind when both of these hold.

1. The child's genome differs from its parent's.
2. Its descendants breed faster than the rest of the living population by
   more than luck explains. The test discounts any head start its founding
   lineage already had.

Net richness subtracts the same count from a twin run. The twin has the same
seed, but each newborn gets the inheritance of a random stranger. Success
cannot pass from parent to child there, so any kinds it finds are luck.

`cargo cli score` runs both worlds for each seed and reports the mean. See
`cargo cli help score`.

The score reads only births, deaths and whether two genomes are equal. The
kernel observes all three itself. More births alone earn nothing, and neither
do meaningless mutations.

### Program size

A program's bytes are the size of `universe/src` without its tests and profiling
counters. Report it beside richness. Do not blend them into one number. Keep
a program when no other has both higher richness and fewer bytes.

### The loop

1. Read the log below. Choose one change to `universe/src`.
2. Run `cargo test -p universe`, then `cargo cli score --vs main --note "..."`.
3. Look at a world with `show`, `kinds` and `species` to learn why the score moved.
4. Repeat a gain on fresh seeds, such as `--seeds 9-24`, before believing it.
5. Commit a program worth keeping and add its row to the log. Log failures too.
   `cargo cli log` has every run, including those never committed.

A generation in the ocean lasts about 240 turns, so 1,500 turns hold only six.
Score with `--to 6000` before judging a program there: the last rows of
the log show what the shorter run hides.

Do not edit `kernel/`, `cli/` or the seeds to raise the score.

## Consequences

One command scores a program in about ten seconds. A program can replace any
part without touching the tools. A program that changes the shared data, such
as adding a sixth motor, must update the tools that show it.

A brain and its genome fit each other, so replacing one usually means
replacing both, and the mutation with them. The traits and shared data cost
about 5 KB, and every program carries them.

The score is noisy. In calibration it was zero on all 28 runs with neutral
mutations, random actions or no mutation at normal food. Very rich food makes
populations boom and adds noise in both directions, up to 18 kinds for one
seed with neutral mutations. Compare means over several seeds, and treat a
gain that comes with a boom as unproven. A score can be negative.

### Log

| Program | Seeds | Turns | Richness | Bytes | Note |
| --- | --- | --- | --- | --- | --- |
| Starting universe | 1–4 | 1,500 | 3.0 | 109,501 | Per seed 4, 4, 1, 3 |
| Six standard parts | 1–4 | 1,500 | 3.0 | 114,614 | Same behavior, reorganized |
| Changeable settings | 1–8 | 1,500 | 2.5 | 114,698 | Same behavior; `run --set` needs one more method |
| Early ocean | 1–8 | 1,500 | 0.0 | 137,928 | Smell, wake and light replace eyes, and neighbors of like scent mix genes. Escape reactions evolve by turn 24,000, but a generation takes 240 turns, too long for a new kind to prove itself in 1,500 |
| Blooms and courtship | 1–8 | 1,500 | 0.0 | 142,101 | Plankton drifts in short-lived blooms, midday sun burns, sprinting tires, and two willing parents make a child. Hunters and grazers now split into species, but by turn 100,000 their minds shrink to two to four reflexes. Learning within a life is now off by default: it never beat none, and learning gated by reward did worse |
| Leaps and latitudes | 1–8 | 1,500 | 0.0 | 143,744 | Small bodies can leap from danger. The sun burns only above a safe depth and is strongest at the equator, where most blooms grow. A well-fed loner can bud. Alarm scents from dead or startled kin were tried and dropped: false alarms dulled the response to real hunters |
| Strains and swarms | 1–8 | 1,500 | 0.0 | 146,661 | Plankton comes in three scents and vent bacteria in a fourth. A grazer digests best what smells like itself, and it mates with its like, so grazers split into a species for each scent, with hunters above them. This needs uneaten plankton to fade: without that, the food nobody wants locks up the supply and the ocean empties. A crowd of lookalikes confuses a hunter, and swarms grow denser. Tried and dropped: thickets to hide in (animals ignored them), plankton that evolves away from its grazers (one world fell to a single species), extra vents and sinking remains (more animals, no more kinds) |
| Layered blooms | 1–24 | 1,500 | 1.5 | 146,677 | Each plankton strain blooms at its own depth: 6, 14 or 22 units down. The deeper two lie out of the midday sun, so they feed grazers all day. At 20,000 turns the ocean holds 8,450 animals instead of 4,582, and hunters kill three times as many. Seeds 9–24 alone scored 1.6. Tried and dropped: hunters that break up a swarm together (fewer kills), newborns that grow up (fewer animals, minds worth no more), bigger bites for hunters (no gain), and strains that must each be caught in their own way (species lived more differently, but hunters dwindled). Then tried on top of the layers and dropped: founders with 20 or 40 connections (minds worth no more), cheaper swimming behind others or along the crowd's current (more animals, but neighbors' headings stayed as scattered as before, so no schools), bites that need a burst of speed and whiskers that feel a body before it is in reach (hunters evolved no pounce), and dearer swimming (a quarter of the animals, and still no ambush) |
| Starting universe, longer run | 1–16 | 6,000 | 2.9 | 114,698 | 2,467 alive and 159,000 births in each world. Four of 16 seeds scored below zero |
| Early ocean, longer run | 1–16 | 6,000 | 1.4 | 140,739 | 4,017 alive. The ocean as first merged, before blooms, courtship, leaps, strains and layers |
| Layered blooms, longer run | 1–16 | 6,000 | 13.5 | 146,677 | 6,330 alive. Every seed scored 5 or more, and seeds 9–16 alone 17.5. Births are fewer than in the starting universe, about 104,000, so this is not a boom |
| Layered blooms, learning on | 1–16 | 6,000 | 7.6 | 146,677 | `--set brain.runtime_plasticity_enabled=true`: 5.9 ± 3.1 below the row above on the same seeds, down on 11 of 16, with 3,774 alive. Learning stays off |
| Starting universe, twice as long | 1–8 | 12,000 | -1.0 | 114,698 | 9.4 new kinds a run, but 10.4 in the shuffled twin: they were luck |
| Early ocean, twice as long | 1–8 | 12,000 | 1.9 | 140,739 | 14.1 new kinds, 12.3 by luck |
| Layered blooms, twice as long | 1–8 | 12,000 | 27.6 | 146,677 | 28.9 new kinds, 1.3 by luck. These seeds scored 9.5 at 6,000, so new kinds keep coming |
