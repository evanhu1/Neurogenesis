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
- [`universe`](../../universe/) is the program. It holds the constants,
  genome, brain, senses, metabolism, food and turn order. Its first version
  reproduces the earlier simulation exactly.

A program implements `kernel::Universe`. `start` places the first life and
`step` runs one turn. The kernel advances time, applies the changes and
records them. The program is linked at compile time. Edit it in place and let
Git hold the variants.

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

`cli richness` runs both worlds for each seed and reports the mean:

```sh
./target/release/cli richness --seeds 1,2,3,4 --to 1500
```

The score reads only births, deaths and whether two genomes are equal. The
kernel observes all three itself. More births alone earn nothing, and neither
do meaningless mutations.

### Program size

`program_bytes` is the size of `universe/src` without its tests and profiling
counters. Report it beside richness. Do not blend them into one number. Keep
a program when no other has both higher richness and fewer bytes.

### The loop

1. Read the log below. Choose one change to `universe/src`.
2. Run `cargo test -p universe`, then `cli richness`.
3. Compare with the best program on the same seeds and turns.
4. Repeat a gain on fresh seeds before believing it.
5. Commit a program worth keeping and add its row to the log. Log failures too.

Do not edit `kernel/`, `cli/` or the seeds to raise the score.

## Consequences

One command scores a program in about ten seconds. The browser, reports and
sweeps read this program's brain and genome directly, so a program that
replaces those types must update `metrics`, `views`, `sim-server` and the
client with it.

The score is noisy. In calibration it was zero on all 28 runs with neutral
mutations, random actions or no mutation at normal food. Very rich food makes
populations boom and adds noise in both directions, up to 18 kinds for one
seed with neutral mutations. Compare means over several seeds, and treat a
gain that comes with a boom as unproven. A score can be negative.

### Log

| Program | Seeds | Turns | Richness | Bytes | Note |
| --- | --- | --- | --- | --- | --- |
| Starting universe | 1–4 | 1,500 | 3.0 | 109,501 | Per seed 4, 4, 1, 3 |
