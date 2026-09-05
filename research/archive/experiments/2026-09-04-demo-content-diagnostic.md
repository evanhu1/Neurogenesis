# 2026-09-04: demonstration-answer content diagnostic

Status: completed instrumentation and frozen-genome diagnostic.

## Question

Does apparent improvement in aggregate symbolic learning accuracy include the
answer letters, or merely predictable syntax? A copy@wl2 demonstration has
11 tokens: four name letters, two spaces, END, and four data letters. The seven
format tokens alone can contribute 63.64% accuracy. This does not establish
that any winner implements that baseline; separate measurements are needed.

## Contract

Add a generic learning-content counter masked by evaluator-only expected-action
metadata. Symbolic marks only demo answer letters/END; all natural next-observation
teaching targets and brain updates remain unchanged. Next-token content excludes
END but includes letters/spaces. Keep aggregate learning accuracy for continuity.
Use schema10 for result files; no brain/task observation/search changes.

Existing causal-acquisition and execution-calibration runs continue on their
pinned schema9 binary. Verify one p8/g3 copy-only channels4 run against that
binary with exact semantic equivalence after excluding new content fields/schema
and wall time. Run existing workspace tests/lint. Then frozen-evaluate the three
copy-only selected genomes at wl2, lp8, four demos/eight queries, seed90431,
si128, per-instance output; also measure lp1 and lp32 on the same generated data.
This is a discovery dose diagnostic, not a new evolution result or a gate claim.
No confirmation seed90421. Maximum nine frozen evaluations plus two smoke runs,
five minutes of CLI compute after build. Preserve source/commands/results/checksums.

## Decision rule

Stop if the new diagnostic changes any inherited genome, action-derived count,
existing metric, or population state in the matched smoke. If demo answer content
improves with dose while autonomous query content stays near chance, distinguish
fitting the finite demonstration set from transfer; if even demo content fails,
record the weaker result. Neither outcome identifies a unique neural mechanism.

## Results

The old/new p8/g3 artifacts are semantically exact after excluding only the three
new content fields, schema and wall times. Content counts match 128 x 4 x 2 x dose;
per-instance sums match aggregate counts. Existing tests (24) and lint passed.

| Seed | Passes | Demo-answer letters | Query letters | Query exact |
|---:|---:|---:|---:|---:|
| 7 | 1 | 4.590% | 7.471% | 0.488% |
| 7 | 8 | 4.590% | 7.471% | 0.488% |
| 7 | 32 | 4.590% | 7.471% | 0.488% |
| 27 | 1 | 33.984% | 3.174% | 0.098% |
| 27 | 8 | 86.108% | 3.662% | 0.293% |
| 27 | 32 | 94.778% | 3.662% | 0.293% |
| 47 | 1 | 4.980% | 5.664% | 0.488% |
| 47 | 8 | 4.810% | 5.664% | 0.488% |
| 47 | 32 | 4.791% | 5.664% | 0.488% |

Seed27 does learn demonstrated answer content: 33.98%→86.11%→94.78% as passes
increase 1→8→32. Its query content remains 3.17%→3.66%→3.66%. Thus the high
aggregate score is not merely syntax prediction in this genome. The other two
genomes do not show that dose response. This is a seed-specific example of
successful demonstration prediction without frozen-probe transfer, not a general
learning-scaling result.

The seed27 genome has fast_weight_retention=1 and only one hidden node. A possible
mechanism is input storage in fast weights during demonstrations; frozen probes
remove that storage pathway while receiving new queries. The next diagnostic
allows only naturally observed, unscored query-prefix targets to drive the same
local rule. No answer labels are taught. This is a hypothesis, not established
causation from the dose curve alone.

Artifacts: completed/2026-09-04-demo-content-diagnostic/, pinned schema10 binary,
source patch/hashes, exact commands, paired frozen outputs and summary.json.
