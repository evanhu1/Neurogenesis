# 2026-09-05: accessible temporal state as an execution control

Status: completed; all-seed gates failed, with one strong frozen-lineage lead.

## Rationale

Neuron-level plasticity mutation failed its benefit gate. Traces of the default
length-2-trained genomes show weak first retrieval, weak continuation, and
termination failures even after correct content. The strongest genome emitted
both repeated letters correctly on 18 queries and then repeated the letter at
END in every case. Hidden logits still changed, so a fully memoryless circuit
has not been established.

The existing `input_delay_line_depth` initializer can make recent observations
explicitly available. A depth of 3 supplies the current observation plus its two
predecessors to generic plastic readout edges. At the first answer step, those
lags span the two-letter input and its delimiter. The researcher chooses this
bounded memory span; the environment still installs no symbol mapping, position
selector, answer decoder, or operation circuit. This is an attainable-execution
control, not a demonstration that evolution discovered temporal representation.

## Contract and limits

Three p128/g100 searches, seeds 7, 27, 47, matching the context-enabled arms of
`2026-09-04-context-trained-copy`: fixed copy, length 2, distinct words, demos 4,
queries 8, learning passes 8, PC, autonomous, context learning on, four evolved
feedback channels, ti16/di32/si128, audit25/workers14, canonical configuration.
Only `--param input_delay_line_depth=3` changes. Neuron-level mutation remains
false; no parameter combinations or new source changes. Pin schema 13 binary.

The delay initializer adds 84 nodes at founding and changes RNG use for readout
initialization. Founder genotypes and generation-0 scores need not match the
minimal controls. This is a whole-initializer comparison, not a capacity-matched
causal estimate of temporal depth. Record synapse operations, elapsed time, and
realized graph size; do not equate equal generations with equal compute.

Before full runs, inspect plans, run p8/g3 with workers 1 and 4, require semantic
equality excluding worker count and timing, and verify the founder has three
28-sensor banks and 56 previous-tick copy edges. Use a p8/g1 saved founder
population for this wiring check. Budget at most 15 minutes for all three full
searches; if the first run projects beyond the budget, stop and retain it as a
cost diagnostic without silently changing population, generations, or depth.

## Fresh audit and decision

Fresh CLI seed 90751, si128, paired minimal-control and delay-genome evaluations.
For each delay genome also audit absent demonstrations, context learning off,
and a frozen genetic lesion disabling every outgoing edge from the original
seeded delayed banks (banks 1 and 2; current-observation bank 0 stays). Verify
that only those enabled flags changed and record affected edge counts. This
lesion tests dependence on access to the seeded delay banks; other evolved
memory mechanisms remain possible. Audit length 3 transfer without evolution.
Six audits per seed, per-instance metrics. No confirmation seed 90421.

Execution floor: at least 80% exact in every seed on run-sealed and fresh panels.
Initializer benefit: all fresh paired exact gains positive, mean at least 10
percentage points. A memory-access claim additionally requires at least a
10-point exact loss under the bank lesion in every genome. Report 95% paired
whole-instance bootstrap intervals, content and END separately, and all seeds.
No-demo success remains inherited fixed-copy execution, not S1 acquisition.
If a useful mechanism emerges, next require causality and transfer before
returning to randomized operation bindings. A negative result does not prove
that more memory or this substrate is intrinsically insufficient.

## Results

Worker-count equivalence passes; all eight inspected founders contain the 84
bank nodes and 56 enabled, weight-one, non-plastic delay-copy edges. Three full
runs complete in 558 seconds. The task, agent/ecology, and canonical founder
configuration match the stored controls; the search contract differs only in
initializer depth (and the new default-false schema field).

| Seed | Selected generation | Hidden nodes | Enabled edges | Synapse operations | Operations / control | Wall seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 99 | 94 | 3,142 | 51.08 billion | 8.15× | 184.1 |
| 27 | 99 | 107 | 3,290 | 71.44 billion | 11.59× | 192.0 |
| 47 | 49 | 90 | 3,141 | 42.14 billion | 6.52× | 182.1 |

Stored minimal-control wall times were 82.8, 84.4, and 90.5 seconds. These
measurements are historical same-machine timings rather than simultaneous
throughput comparisons. Larger active graphs materially increase measured work;
equal generations are not equal compute.

| Seed | Run-sealed exact | Fresh control exact | Fresh delay letters | Fresh delay END | Fresh delay exact | No-demo exact | Context-off exact | Bank-lesion exact | Length-3 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 0.879% | 0.684% | 10.986% | 97.070% | 0.293% | 0.293% | 0.391% | 0.000% | 0.000% |
| 27 | 85.645% | 0.488% | 96.094% | 92.676% | 85.840% | 0.000% | 0.000% | 0.098% | 11.426% |
| 47 | 0.488% | 2.832% | 19.287% | 96.973% | 0.977% | 0.977% | 0.781% | 0.391% | 0.000% |

Paired fresh exact gains in percentage points (95% whole-instance bootstrap,
10,000 resamples, RNG 907551): seed 7 −0.391 [−0.977, 0.098]; seed 27 +85.352
[83.008, 87.598]; seed 47 −1.855 [−3.027, −0.684]. The mean is +27.702 points,
but only one seed improves. Execution, initializer-benefit, and all-seed
memory-access gates all fail. The initializer is not promoted as a reliable default.

The successful seed-27 genome provides a specific causal lead. Its bank lesion
removes 85.742 points of exact success [83.398, 87.988], while other genome fields
remain exact. The lesions disable 1,544, 1,601, and 1,535 outgoing enabled flags
across the three genomes. They do not erase all possible evolved memory.

Crucially, seed 27 without demonstrations still obtains 96.240% correct letters,
but 0% correct END. Its demonstration dependence cannot yet be described as
learning the copy transformation: much of the observable effect concerns
termination. Context-off letters are 3.760%; bank-lesion letters are 68.066%.
Thus the large exact effects must be interpreted with their content/END split.

## Decision

Freeze seed 27 as a nominated mechanism lead; do not replace the three-seed
result with its best score. Test independent panels, repeated letters, hidden
learning, length transfer, and wrong-operation demonstrations before any
acquisition claim. The existing opposite-demo control needs a narrow validator
extension to support one fixed operation name without changing query vocabulary.
That work is separately preregistered. No additional evolution in this study.

Artifacts: `artifacts/research/runs/completed/2026-09-05-seeded-delay-execution-control/`:
three integrity runs, three complete plans/results/analyses, 18 paired/lesion/
transfer audits, source/binary identity, mutation integrity, work and wall-time
measurements, paired intervals and `summary.json`. Confirmation seed 90421 unused.
