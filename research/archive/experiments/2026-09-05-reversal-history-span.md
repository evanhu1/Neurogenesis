# 2026-09-05: recent-input history and fixed two-letter reversal

Status: closed at the 30-minute budget; five searches complete, one incomplete.

## Rationale

One frozen delay-line genome reliably copies two-letter inputs, including repeats,
but misleading reverse demonstrations never produce a complete reversal on 989
distinct-letter queries. Hidden-learning lesions do not reduce its copying. Before
randomized operation acquisition, establish whether a second operation can evolve
under the same local learning rule with accessible temporal state.

A depth-3 bank exposes the current observation and two predecessors. At the second
answer of a two-letter reversal, the first source character is three observations
old. Depth 4 exposes that additional lag. This is an input-availability observation,
not a proof that three banks cannot solve the task: plastic weights and other
hidden dynamics can retain information. No bank chooses an output or encodes the
reverse operation. The existing generic initializer and decoder search remain.

## Contract

Six p128/g100 searches: depths 3 and 4 crossed with seeds 7, 27, 47. Fixed `reve`,
word length 2, distinct words, four demos, eight queries, eight learning passes,
PC/autonomous/context learning, evolved feedback channels 4, ti16/di32/si128,
audit25/workers14, canonical founder TOML. All other search parameters default,
including neuron-level mutation false and delay-relay probability 0.05.

Within each seed the depth flag is the only changed option. Additional bank nodes
change readout randomization and graph size; equal seeds do not imply identical
founders. Report actual work and time, and describe the whole-initializer effect.
The comparison is not capacity-matched. No new source or learning machinery.
Pin the verified schema-14 CLI and preserve exact plans.

Before full runs, compare p8/g3 depth-4 results with workers 1/4 and inspect a
p8/g1 founder population for 112 bank nodes and 84 previous-tick copy edges.
All seeded copy edges must be enabled, weight one, and non-plastic. Budget six
finite searches, at most 30 minutes. After the first run check projected cost;
if the remainder exceeds the cap, stop with a cost diagnostic and preserve it.
No silent reduction or extension of population, generations, or depth.

## Audit and decisions

Fresh CLI seed 91051, si128, paired shallow/deep frozen genomes. Deep genomes also
receive absent demonstrations, context-off, and a frozen lesion disabling every
outgoing edge from the original oldest bank (bank 3). Verify only those enabled
flags changed; other temporal state and all local learning remain. Audit deep
genomes at word length 3 without evolution. Six conditions per seed, per-instance
metrics, 95% paired whole-instance bootstrap intervals (10,000 resamples,
RNG 910551). No confirmation seed 90421.

Execution floor: at least 80% exact in every depth-4 seed on run-sealed and fresh
panels. Span benefit: positive paired exact gains in every seed, mean at least
10 points. A specific oldest-bank dependence claim additionally requires at least
10 points of exact loss under its lesion in every depth-4 genome. Report all
failed gates and the content/END split. Fixed reversal remains calibration,
not operation induction or co-evolutionary progress.

A successful lineage advances to frozen correct/absent/opposite-demo controls
and repeated-letter audits before any binding-acquisition claim. If reversal
fails at both depths, prioritize a diagnosis of temporal readout and interference
rather than another generation-budget increase or blind bank-depth sweep.

## Results and budget closure

Depth-4 worker-count equivalence passes; all inspected founders contain 112
history-bank nodes and 84 enabled, weight-one, non-plastic previous-tick copy
edges. Five searches finish. The shared 1,800-second deadline terminates the
final depth-4 / seed-47 search after generation index 20 (21 evaluations of the
population), before any final selected-genome result is written. Its progress
and command are retained. It is not assigned an accuracy of zero.

The initial cost projection used the first depth-3 run and underestimated later
wall time. The completed depth-4 runs take 377 and 526 seconds versus 192–197
seconds for their paired shallower runs. Their synapse-operation ratios are 1.20
and 1.55; the wall-time ratios are 1.91 and 2.74. The discrepancy is measured but
its cause is not established. The cap is not extended and no interrupted search
is silently restarted. The now-unneeded audit waiter is stopped.

| Depth | Seed | Selected generation | Hidden nodes | Run-sealed exact | Fresh exact | Wall seconds | Synapse operations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 7 | 74 | 97 | 0.293% | 0.098% | 196.8 | 47.28 billion |
| 3 | 27 | 99 | 95 | 0.098% | 0.293% | 192.2 | 42.71 billion |
| 3 | 47 | 49 | 89 | 0.195% | 0.293% | 189.5 | 46.45 billion |
| 4 | 7 | 99 | 131 | 0.098% | 0.195% | 376.9 | 56.61 billion |
| 4 | 27 | 99 | 120 | 4.590% | 3.711% | 526.2 | 66.24 billion |
| 4 | 47 | — | — | incomplete | unavailable | budget-limited | incomplete |

The completed paired effects in percentage points (95% whole-instance bootstrap,
10,000 resamples, RNG 910551) are +0.098 [−0.195, 0.488] for seed 7 and +3.418
[2.344, 4.492] for seed 27. The full three-seed aggregate is not computed and
its gate fields remain null. Neither completed deep genome approaches the
80% execution floor; these observations offer no positive execution claim.

| Deep seed | Letters | END | Exact | No-demo exact | Context-off exact | Oldest-bank lesion exact | Length-3 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 9.717% | 98.926% | 0.195% | 0.000% | 0.000% | 0.293% | 0.000% |
| 27 | 26.123% | 97.656% | 3.711% | 3.711% | 0.098% | 0.488% | 0.000% |

The oldest-bank lesions disable 702 and 703 outgoing enabled flags, with all
other genotype values verified unchanged. The seed-27 exact loss is 3.223 points
[2.246, 4.199]; seed 7 has a small negative effect. A useful generic temporal
contribution may exist in seed 27, but 3.7% exact could also be explained by
success on repeated-letter words. Query-level classification is needed before
calling the improvement nontrivial reversal.

## Decision

Close this budget-limited comparison with the missing result explicit. Do not
increase depth or generations. The independent ideal-history witness establishes
that four banks can express a fixed reversal readout on all 676 inputs; discovery
and stability under prefix learning remain separate questions.

Next classify the completed genomes' autonomous answers against reversal,
copying, and repeated-character patterns on fresh traced queries. This is a
small frozen audit, not continuation of the truncated evolution. The broader
encoding source audit distinguishes compact genetic reuse from incompatible
reward-dependent or backpropagation-based developmental methods.

Artifacts: `artifacts/research/runs/completed/2026-09-05-reversal-history-span/`:
six full plans, five final results/analyses, one incomplete progress log, three
integrity runs, 13 fresh audits, verified lesions, work/timing records,
`termination.json`, source/binary identity, and partial-comparison `summary.json`.
