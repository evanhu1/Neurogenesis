# 2026-09-04: causal acquisition of a newly assigned operation

Status: completed; preregistered acquisition gate failed in both arms under frozen probes.
Slug: 2026-09-04-causal-acquisition

## Question

Can an evolved locally plastic brain infer a newly assigned textual operation
from demonstrations and execute complete answers on unseen inputs?

## Contract to implement before planning/running

- Start with copy versus reverse on length-two words. Within each instance,
  independently permute the names copy/reve across those two operations.
  Present four demonstrations under the queried name. Guarantee at least one
  non-palindromic demo and use distinct query words absent from demonstrations.
  Both operations have identical stream lengths. Each informative instance is
  identifiable; exclude cipher and the redundant length-two rotate operation.
- Eight queries per instance, autonomous output, no target feedback during probes;
  score letters, END, and complete answers separately. Existing generic adapter
  and canonical founder only; no task-owned brain representations.
- Demo controls for each frozen genome on exactly paired queries/bindings:
  correct demonstrations; no demonstrations (zero lifetime exposure); and
  demonstrations of the opposite operation under the same name. Generate all
  randomness before applying controls so comparisons do not change queries.
  Misleading streams are length/dose matched; absent streams intentionally are not.
- Preregister and report opposite-operation exact success under misleading demos
  as well as correct-operation success. A learner should follow the supplied
  evidence; failure on the original target alone does not establish this.
- Single causal substrate lever: feedback_channels=0 versus4. No structural
  plasticity or other mutation/default changes. PC learning, e-prop, greedy
  actions, reset dynamics at trial boundaries, four demos repeated eight passes.
- Discovery: p128/g100, evolutionary seeds7/27/47, ti16/di32/si128, one rollout,
  audit every25 generations, workers14. Two arms x three seeds. Maximum discovery
  budget 60 minutes after build; exact CLI plan required before launch.
- Frozen transfer: paired audits on fresh seed90411, lengths2/3/4, 128 instances
  each. Use seed90421 only for a later fixed-protocol confirmation; do not inspect
  it during discovery. No new seed TOMLs.

## Measurements and rules

Primary: autonomous exact-answer rate on correct demonstrations. Also report
content/END accuracy and per-instance paired effects of demo controls. Compute
uncertainty over instances and show each evolutionary seed; do not treat letters
or correlated queries as independent experimental replicates.

A discovery candidate requires >=80% exact at length2, >=20 percentage-point
paired advantage over both absent and misleading demos in each of three seeds,
and >=60% exact on length3 without further evolution. Misleading-demo outputs
must show increased opposite-operation exact success. These thresholds are
screening rules, not a current claim of competence. A no-demo ideal observer that
knows the two algorithms can achieve roughly 50% exact by guessing the binding;
measure the panel-specific baseline including ambiguous palindromic queries.

Run existing workspace tests and deterministic smokes first. If the gate fails,
record a negative result and distinguish execution, inference, and learning-dose
failures. Do not infer a structural-plasticity requirement from failure alone.
Only a candidate meeting the rule proceeds to rotated-panel confirmation and
composition. Static tasks are calibration, never the co-evolutionary mechanism.

## Commands/provenance

```bash
./target/release/cli ecology symbolic plan --seed 7 --population 128 \
  --generations 100 --ops copy,reve --bindings scrambled --word-len 2 \
  --demos 4 --queries 8 --learning-passes 8 --predictive-coding true \
  --probe-feedback autonomous --demonstrations correct --feedback-channels 0 \
  --training-instances 16 --development-instances 32 --sealed-instances 128 \
  --audit-interval 25 --workers 14
```

Repeat exact plans/runs for channels0/4 and evolutionary seeds7/27/47.
Frozen paired audits use `--per-instance true`, seed90411, lengths2/3/4,
`--sealed-instances 128`, and the same task/dose with demonstrations
correct/none/misleading. Reevaluate misleading demos with `--score-binding opposite`
to measure following evidence. Never inspect seed90421 during discovery.

Before full runs: compare fixed-name protocol to the preserved foundation binary;
trace 128 instances under a separate calibration seed90400 to check bindings,
non-palindromic demos, no word overlap, paired inputs, and autonomous feedback.
Small p8/g3 channels4 runs at workers1/4 must be identical except timing/worker
configuration. Freeze their winner and verify per-instance integer sums and that
`--lesion internal-plasticity` eliminates hidden updates. Aggregate audit still
selects its representative by combined probe accuracy, as in the existing
protocol; exact-answer rate is the preregistered endpoint, not a new selection rule.

Record exact plans, configs, source patch/hash, commands, timing, logs, population
artifacts and checksums under active/<slug>. Additional protocol traces on the
frozen discovery panels measure copy/reverse baseline accuracy and ambiguous
queries. These are analysis of those already inspected panels, not new selection.


## Audit clarification before directional analysis

Add correct-demo/opposite-scoring frozen audits on the same seed90411 panels.
The directional endpoint must compare opposite-operation success under misleading
versus correct demos, not merely opposite versus bound scores within the misleading
condition. This adds an evaluator-only paired read; it does not change any genome,
training run, query, gate, or confirmation panel. The initial p8/g3 smoke winner
had zero nonzero hidden receptors, so its lesion was a null smoke. Positive
lesion checks use the completed four-channel winners, which do have hidden updates.

## Results

All six p128/g100 runs completed. Both feedback-channel arms fail the gate.
128-instance protocol checks passed, worker1/4 smoke artifacts matched exactly,
and all 24 existing workspace tests and lint passed. No tests were added.

| Channels | Seed | Run-sealed exact | Run-sealed letters | Fresh paired exact wl2 | wl3 | wl4 | Sealed hidden updates |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7 | 0.586% | 6.250% | 0.000% | 0.000% | 0.000% | 0 |
| 0 | 27 | 0.098% | 3.418% | 0.098% | 0.000% | 0.000% | 0 |
| 0 | 47 | 0.000% | 4.199% | 0.000% | 0.000% | 0.000% | 0 |
| 4 | 7 | 0.195% | 4.150% | 0.195% | 0.000% | 0.000% | 56,464 |
| 4 | 27 | 0.098% | 4.785% | 0.195% | 0.000% | 0.000% | 59,736 |
| 4 | 47 | 0.098% | 4.248% | 0.000% | 0.000% | 0.000% | 0 |

Correct-demo minus absent-demo exact effects on the fresh wl2 panel are zero
in five genomes and +0.098 percentage points in ch0/seed27 (one additional exact
answer among 1024). That genome's paired 95% bootstrap interval is [0, 0.293]
percentage points. Correct versus misleading gives the same tiny effect pattern.
Directional opposite-operation effects range from -0.098 to +0.098 points and
do not provide evidence of induced meaning. Bootstrap resamples 128 whole
instances, 10,000 times with seed904031. All-zero observed pairs yield degenerate
bootstrap intervals; this is not proof of exactly zero population effect.

The panel-specific idealized no-demo random-binding baseline is 52.10% exact at
wl2, including ambiguous palindromes. Neural scores are nowhere near it.
For ch4 seeds7/27, fresh-panel hidden update totals were positive and the lesion
reduced them to zero without changing scored behavior. Seed47 did not retain an
active hidden teaching pathway. Thus merely enabling four channels did not solve
this task; the finding is not a claim that internal learning is impossible.

## Decision

No confirmation panel90421 was inspected. The conditional fixed-operation
calibration was triggered, rather than increasing randomized-binding budget.
These are static calibrations, not evidence for the selected open-ended mechanism.
A subsequent demo-content diagnostic motivates testing whether frozen probes
suppress useful fast-weight input storage; these results remain explicitly tied
to the frozen-query protocol.

## Artifact provenance

`artifacts/research/runs/completed/2026-09-04-causal-acquisition/` contains the
pinned schema9 binary, prior binary, source patch/head/hashes, exact command logs,
plans, results, per-instance paired audits, protocol traces, baseline calculations,
analyses, test/lint logs, and summary.json. Frozen audits ran with
RAYON_NUM_THREADS=2 alongside discovery; the declared discovery pool remained14.
Elapsed times are not an isolated performance benchmark. Original active paths
remain in historical argv/stdout after relocation.
