# Simplifying genome inheritance in the 3D ecology

Completed 22 December 2026. This is a regression check of the six changes in
the [genome audit](../reports/genome-evolution-audit.md). The historical
control used [488012e](https://github.com/evanhu1/Neurogenesis/commit/488012e836331650c5ab24182b10cd1c7f128852).
The updated runs used the working tree based on that revision.

**The new rules sustained reproduction in all eight worlds.** Starting with
the same founders as the audit, five worlds ended with more living descendants
and six had lower survival to age 100. More births and deaths accompanied the
higher average population. These comparisons measure the whole change together.
They cannot establish which edit drove the turnover.

## Outcomes

All worlds began with 2,000 founders in a periodic cube 40 units across.
Seeds were 31, 67, 109, 149, 197, 233, 271 and 313. Each row gives each seed
equal weight. Population is measured at turn 10,000. The other columns cover
turns 9,001 through 10,000. Survival uses offspring due for follow-up at age 100.
Plants and prey are meals per 1,000 organism turns.

| Rules and starting population | Living descendants | Births per world | Survival | Plants | Direct prey |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous build, original founders | 2,391.0 | 15,462 | 53.0% | 13.61 | 4.60 |
| Updated build, original founders | 2,543.5 | 19,537 | 47.4% | 13.34 | 5.24 |
| Updated build, new founders | 2,337.6 | 17,673 | 48.4% | 13.71 | 5.22 |
| Updated build, new founders, mutation disabled | 1,821.6 | 10,142 | 56.1% | 13.04 | 4.57 |

The new sampler and independent placement stream change the starting population
for the same seed. For the first two rows, the run used copies of the audit's
eight turn-zero worlds. The copies retained positions, headings, expressed
brains, connection weights, food, terrain and the original random generator
state at the start of turn one. Only the plant stream continued from that
generator. Each world received the shared defaults, the compact genome layout
and a fresh recording through `views::start_recording`. Every converted state
matched its reloaded state. The previous build shared draws between births and
plants, so later plant draws can diverge. No old sidecars were reused.

The last two rows use the same new founders in both settings. With mutation
enabled, six worlds had a larger population and six had lower early survival
than their copy-only controls. Learning remained enabled in both groups.
The eight seeds are exploratory. Differences between worlds are large, with
1,034 to 3,199 living descendants under the new defaults.

## What changed in the brains

The [genome](../../../types/src/lib.rs) dropped 17 inherited mutation
probabilities, four shared learning settings and two stored counts.
Each of the eight converted turn-zero world files was 1,128,305 bytes
smaller, about 5.9%. This measures uncompressed world files.

With the original founders, mean hidden neurons per organism at turn 10,000
rose from 2.87 to 4.77 and mean inherited links from 13.08 to 15.94. The
fraction with recurrence enabled rose from 43.3% to 65.6%. The mean share of
hidden units with no path to an action was 27.0% before and 28.1% after,
averaging the fraction separately in each world. The split guard protects a
specific connection at birth. Later deletions, recurrence changes and pruning
can still disconnect neurons. The mean number of visual channels with a path
to an action stayed close to seven of 36.

## Direct checks

- **One weight.** In a single-turn run with only weight mutation enabled, 106
  of 216 newborns had one changed weight and 110 were unchanged. No other
  inherited field differed. Repeating a one-link case at both magnitude
  limits and both signs changed the same 32 of 65 offspring as an interior weight.
- **Neuron insertion.** In paired split-only runs, 100 draws produced insertions
  with feedback enabled. With feedback off, the same 54 direct, enabled
  sensor-to-action routes split. The other 46 original links stayed intact,
  including 45 touching hidden neurons and one previous-action link. The
  one-turn comparisons used seed 731, six hidden neurons, 40 links, random
  actions, zero action and passive costs, and a 0.5 probability for the
  isolated operator.
- **Randomness and inheritance.** In three pairs of 20-unit worlds with 250
  founders and forced random actions, the weight-only and copy-only arms
  matched on physical state, plant RNG, regrowth schedules and food after
  300 turns. Across seeds 31, 67 and 109, all 657 living descendants of
  copy-only founders carried their founder's complete genome.
- **Learning.** With a juvenile multiplier of three and a boundary at age
  three, the effective gain changed from 0.06 at age two to 0.02 at age
  three. A deliberately high pruning threshold of 0.9 left 14 expressed
  connections at age ten while the genome retained all 40.
- **Replay.** A fork at turn 173 matched uninterrupted execution through
  turn 600 byte for byte, including its metrics. The one-worker and
  two-worker worlds differed only in the worker setting. Seed 31's separate
  10,000-turn default run reproduced the sweep scorecard. Repeating that
  run with the final release build yielded identical world and metrics files.

## Reproduce the new-founder comparison

Run from the repository root with a fresh output directory.

```sh
cargo run -p cli --release -- ecology \
  --grid global_mutation_rate_modifier=1,0 \
  --baseline global_mutation_rate_modifier=1 \
  --seeds 31,67,109,149,197,233,271,313 --to 10000 \
  --report-every 200 --threads 2 --jobs 4 \
  --out-dir artifacts/research/runs/diagnostics/genome-simplification/recheck
```

Local run records live under
`artifacts/research/runs/diagnostics/genome-simplification/`. They include
the source changes, settings, commands, paired checkpoints, scores by seed,
and the conversion and analysis scripts. Replaying the original founders
also requires the audit's archived turn-zero worlds.
