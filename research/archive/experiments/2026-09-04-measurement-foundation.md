# 2026-09-04: measurement foundation

Status: completed diagnostic validation; not a competence experiment.
Slug: 2026-09-04-measurement-foundation

## Question and hypothesis

Can we make symbolic execution scores interpretable and restore matched forge
learning while preserving unaffected next-token behavior and deterministic search?
Hypothesis: unmodified next-token search remains bit-identical apart from new
metric fields/schema/timing; corrected forge scoring exhibits nonzero action
updates when tested with learners that have a nonzero learning rate. Autonomous
symbolic protocols never expose ground-truth answer prefixes.

## Contract and budget

- Source dc1640e plus persisted patch; canonical config/seed_genome.toml.
- Original release binary preserved as cli-before; new binary built normally.
- Small next-token control: p32/g8, seed7, lp4, ti/di/si=4, PC, workers1.
- Worker determinism: repeat new control at workers4. Also symbolic copy wl2,
  p32/g8, seed7, lp4, ti/di/si=4, autonomous; workers1 versus4.
- Forge calibration: neutral versus repaired co-evolution, p64/g20, seeds7/27,
  len32, lp8, ti/di/si=8, workers4, forge population4/snippets2, PC.
  These tiny budgets diagnose mechanics only; they cannot judge ratchet quality.
- Additional multi-rollout smoke: p8/g2, ti4/training-rollouts2, forge population2,
  snippets1, other calibration settings; verify requested lifetime budget.
- Archived S1 selected genomes: re-evaluate copy/mixed/cyph/reve at original wl4,
  lp8, 8 sealed instances, both feedback modes; use an explicitly new audit seed
  90401. Report as discovery, not confirmation or old-panel reproduction.
- Protocol traces: seed7, copy wl2, lp2, both feedback modes; fixed action a.
- Estimated budget: under 15 minutes after compilation; stop at completed finite
  commands, no unattended long suite. Artifacts under active/<slug>/.

## Decision rule

Stop and repair if unaffected next-token evolutionary state differs, new worker
counts change discrete outcomes/genomes, autonomous trace exposes correct answer
characters, metric counts are inconsistent, or forge scoring still has no action
updates despite positive-rate learners. Report floating-point differences explicitly.
Archive all outcomes. These runs cannot support symbolic acquisition, memory-wall,
co-evolution-benefit, or scaling claims. Preserve exact commands, configs, source
identity, checksums, stderr, elapsed time, analyses, and current workspace tests.

## Validation extension (after initial smoke)

The first worker comparisons passed. Add one versus four workers for the repaired
forge seed7 contract and a symbolic ti/di/si32, p8/g2/lp2 comparison to exercise
the population-flattening aggregation branch. Also verify explicit rejection of
critic-free reward-prediction learning. These are integrity checks, not new
competence arms or changes to the decision rule.

## Results

All integrity decision rules passed. Thirteen evolution runs, eight frozen-genome
reevaluations, and two protocol traces completed in 74.7 seconds of cumulative
CLI run time (excluding build, analysis, and plan calls). Artifact directory:
`artifacts/research/runs/completed/2026-09-04-measurement-foundation/`.

- Unaffected next-token old/new results match exactly after excluding schema,
  newly added metric fields, worker setting, and wall-time fields. This includes
  genomes, population state, evolution trajectory, work, and old metrics.
- One/four-worker comparisons match exactly for next-token, symbolic small panels,
  symbolic flattened panels, and repaired forge. No float tolerance was needed.
  Forge trajectory sidecars match exactly, including update telemetry.
- Direct protocol traces confirm repeating demos, unscored query prefixes,
  absent teaching targets during probes, and emitted-action versus correct-target
  feedback in autonomous versus teacher-forced mode.
- New count totals are consistent. Critic-free reward-prediction learning is
  rejected. Multi-rollout forge work is exactly 8 x 2 x 4 x 2 = 128 lifetimes.
- Existing tests: 24 passed, zero failed/ignored. `cargo check --workspace`,
  release build, and `make lint` passed. No tests were added. Changed Rust files
  were formatted; unrelated pre-existing formatting was preserved.

### Small-run measurements

The p32/g8 symbolic copy@wl2 winner has 0/16 correct letters and 8/8 correct END
predictions: 33.33% overall, 0% exact. This is termination behavior, not copying.

| Calibration | Static sealed | Repaired forge sealed | Forge action updates | Champion hardness range |
|---|---:|---:|---:|---:|
| seed7, p64/g20, len32/lp8 | 45.83% | 18.56% | 7,095,895 | 0.773–0.939 |
| seed27, p64/g20, len32/lp8 | 14.02% | 10.98% | 6,876,702 | 0.889–0.965 |

Each arm has 10,240 learner lifetimes. Forge scoring adds work: these are equal
learner-budget controls, not total-compute-matched controls. The current work
summary excludes forge evaluations; later benefit experiments need that accounting.
The sidecar records completed forge-ranking boundaries (g0–18 for g20), not a
post-terminal ranking. Both short forge arms trail their static controls; this
neither establishes a beneficial ratchet nor isolates the cause of the deficit.
The differing contract/budget precludes comparison to historical len48/g200.

### Archived champions, fresh discovery audit seed90401

All use wl4/lp8, eight instances and two queries each. Same genomes and fresh
paired panels across feedback modes. These are not original-panel replications.
The sampled mixed panel happened to contain no dupl instances; it does not
provide per-operation coverage evidence.

| Archived champion | Autonomous letters | Autonomous END | Teacher-forced letters | Teacher-forced END | Exact (either mode) |
|---|---:|---:|---:|---:|---:|
| copy | 0/64 | 16/16 | 0/64 | 14/16 | 0/16 |
| mixed | 0/64 | 16/16 | 0/64 | 15/16 | 0/16 |
| cyph | 1/64 | 0/16 | 1/64 | 12/16 | 0/16 |
| reve | 0/64 | 16/16 | 0/64 | 13/16 | 0/16 |

## Interpretation and next decision

Measurement repair changes the diagnosis: these archived champions show mostly
termination behavior, with no demonstrated symbolic execution on this panel.
Neither small-run nor archived failure establishes the missing brain mechanism.
The next experiment is causal acquisition with identifiable randomized bindings,
paired demonstration controls, and a matched zero/four-feedback-channel comparison.
Implementation prerequisites remain explicit in that proposal. No S1 gate is claimed.

## Provenance

Artifacts contain preserved before/after release binaries, binary checksums,
source head/patch, rustc version, exact argv logs, plans, elapsed times, raw results,
CLI analyses, environment traces, validation scripts, summary.json, workspace test
and lint logs, and a relative-path checksum manifest. Original absolute active
paths in commands/results remain intact as historical provenance after archiving.
