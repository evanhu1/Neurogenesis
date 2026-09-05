# 2026-09-04: mutate a neuron's incoming plasticity together

Status: completed 2026-09-05; execution and operator-benefit gates failed.

## Hypothesis

Two-letter copying remains weak after400 generations and neither hidden-feedback
policy produces a replicated gain driven by hidden learning. Completion-only
rewards are absent in one founder population and rare in the others; terminal
rankings show limited evidence that token ranking hides strong exact performers.

The current genetic operator changes one plasticity coefficient among roughly
900 edges. Useful settings may recur across the inputs of the same neuron, so
coordinated coefficient changes may be easier to select than many separate ones.
Test that search-granularity hypothesis before new neural representations.

## Implementation contract

Add a default-false generic search option mutate_plasticity_by_neuron. Keep the
existing mutation probability, eligible-edge selection, normal perturbation and
coefficient bounds. When enabled, draw the same one delta, then apply it to every
eligible edge with the sampled edge's postsynaptic neuron. Preserve individual
coefficient differences except clipping. Do not tie parameters, change weights,
add edges, privilege symbols, change local learning, or inspect task semantics.
Disabled mode retains its existing arithmetic/RNG path. No extra allocation beyond
the already collected eligible-edge list; enabled work is one linear scan on the
infrequent mutation step. This is a genetic search operator, not runtime plasticity.
Use schema13 for the recorded search contract and document the new generic flag.

## Integrity checks

Old/new default-mode p8/g3 semantic equality; enabled workers1/4 equality. A separate
mutation-only p8/g1→g2 diagnostic disables every other mutation, sets coefficient
mutation probability1 and channels0, and matches offspring to founders ignoring
coefficients. Require a witness where multiple changed coefficients share exactly
one target and all other genome fields match. Clipping can leave some unchanged.
Run all existing workspace tests and lint; add no test cases. Preserve defaults.

## Evolution and decision

After integrity passes, run three p128/g400 searches, seeds7/27/47, using the same
default-feedback two-letter contract as two-letter-search-depth; only the new flag
is true. Copy fixed, distinct words, demos4/queries8/lp8, PC/autonomous/context
learning, channels4, ti16/di32/si128, audit25/workers14, canonical TOML and dense
interface preset1.0. Stored default-operator400-generation runs are controls.
Verify identical founder-generation evaluation. Maximum30 minutes, three runs.

Fresh seed90551, si128, paired control/new genomes. New genomes also receive
absent demos and context-off lesions; audit length3 transfer without evolution.
Report all seeds and per-instance content/END/exact metrics and paired intervals.
Execution floor remains80% exact in every seed on run-sealed and fresh panels.
Operator benefit requires positive paired effects in all seeds and mean>=10 points.
This does not test compact encoding itself or establish operation acquisition.
No confirmation90421; no further budget increase or unrecorded knob combinations.

## Results

All existing workspace tests and clippy passed. Old/new default p8/g3 results
match semantically, as do enabled workers 1 and 4. In the mutation-only census,
seven offspring each changed 29 incoming coefficients of one neuron and matched
a founder in every other genome value. The initial diagnostic compared edge
vector order and failed because mutation canonicalizes that order; matching by
stable innovation ID resolves it without changing a genome or rerunning data.

The three full searches completed in 756 seconds total. Founder-generation
leading evaluations exactly match the stored default-operator controls. The
selected generations are 399, 99, and 324; the selected graphs have 87, 26,
and 77 hidden nodes. In particular, seed 27 retained an early selected genome
despite continuing the full search, so final-population size is not its size.

| Seed | Run-sealed exact | Fresh control exact | Fresh neuron letters | Fresh neuron END | Fresh neuron exact | No-demo exact | Context-off exact | Length-3 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 2.344% | 1.855% | 22.607% | 90.820% | 1.855% | 1.855% | 0.000% | 0.000% |
| 27 | 0.781% | 1.270% | 11.719% | 99.707% | 1.074% | 1.074% | 0.684% | 0.000% |
| 47 | 7.520% | 8.887% | 43.066% | 78.125% | 7.715% | 7.617% | 0.293% | 1.074% |

Fresh exact effects in percentage points, with 95% paired whole-instance
bootstrap intervals (10,000 resamples, RNG 905551): seed 7 0.000 [−0.781,
0.781]; seed 27 −0.195 [−0.586, 0.195]; seed 47 −1.172 [−3.516, 1.172].
Mean effect is −0.456 points. Both preregistered gates fail. There is no
replicated improvement from this genetic coordination operator under the tested
contract. No-demo scores again provide no operation-acquisition evidence.

## Decision

Keep the new operator default-off and experimental. Do not combine it with
other knobs or increase this search budget. The independent retrieval traces
suggest an existing generic temporal-state initializer is the next bounded
execution control. That study changes founding structure and must report its
larger capacity and compute cost rather than attributing everything to memory.
This result does not test compact encoding or prove that coordinated genetic
mutation is never useful elsewhere.

Artifacts: `artifacts/research/runs/completed/2026-09-04-neuron-plasticity-mutations/`:
six integrity runs, mutation-only analysis, tests/lint/build logs, three full
plans/results/analyses, 15 fresh audits, paired intervals, source/binary identity,
commands and timings. Confirmation seed 90421 unused.
