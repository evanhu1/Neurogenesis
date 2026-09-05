# 2026-09-05: what do demonstrations teach the successful delay lineage?

Status: completed; frozen copying replicates, operation-induction criterion fails.

## Evidence motivating the question

The seeded-delay search fails its all-seed gates, but its seed-27 selected genome
reaches 85.84% complete answers on fresh two-letter queries. Without demonstrations,
exact falls to zero while letter accuracy stays at 96.24% and END accuracy becomes
zero. Removing context learning also erases exact execution. The demonstration
effect may concern termination or general network state rather than acquisition
of the copy transformation. Follow this nominated lineage without further search.

## Protocol extension and integrity

The existing environment already generates opposite copy/reverse demonstrations
and alternate scoring. Its validator currently requires both operation names for
these controls. Permit misleading demonstrations and opposite scoring when every
configured operation is copy or reve, including a single fixed name. Scrambled
name bindings still require both names. Keep the length-at-least-two restriction
for opposite controls and autonomous-only opposite scoring. Reject other operations.
This extends accepted contracts; it does not alter generation or learning logic.
Document schema 14, preserve defaults and all existing valid evaluations exactly.

Before the mechanism audits, compare pinned schema-13 versus schema-14 p8/g3
fixed-copy results and a frozen two-name scrambled evaluation. Exclude only the
schema version and timings from result equality. Check workers 1/4, inspect paired
environment and actual-agent traces, and require identical autonomous actions
under bound versus opposite scoring. Demonstrations and query inputs must be
paired across correct/misleading controls; no scored answer or END teaches.
Reject scrambled single-name and opposite non-copy/reverse requests. Run existing
workspace tests and lint; no new test cases.

## Frozen audit contract

Use only the seed-27 genome selected by development in the delay-initializer run.
Do not modify weights, topology, or selection. Copy fixed, word length 2, distinct
words, four demos, eight queries, eight passes, PC/autonomous/context learning on.

Use 128 independent one-instance panels at CLI seeds 90800 through 90927, with
per-instance metrics and trace instance 0. For each panel run correct, absent,
and misleading (reverse) demonstrations. All conditions preserve query words.
Score each recorded answer offline against both its input and its reversed input;
this is analysis of autonomous outputs, never a teaching signal. Check the
opposite-scoring CLI against those derived scores in a separate small integrity
panel. Report all 1,024 queries per condition, including repeated-letter strata,
position metrics, conditional continuation and END, and paired whole-instance
bootstrap intervals (10,000 resamples, RNG 908051).

Separately evaluate a conventional fresh 1,024-instance panel at CLI seed 90951:
correct/absent/misleading demos; context-off; hidden-plasticity lesion; word lengths
1, 3, and 4 with correct demos. Eight aggregate audits with per-instance output.
No scored answers teach, no new evolution, no confirmation seed 90421. Bound
protocol checks and analysis to eight minutes after the release build.

## Decision

A replicated fixed-copy execution claim for this frozen lineage requires at least
80% exact with correct demos on both fresh panel constructions. That still does
not satisfy the three-evolutionary-seed gate. An operation-induction lead requires
misleading reverse demonstrations to increase exact reverse output by at least
20 points over correct demos, and correct demos to increase exact copy output by
at least 20 points over misleading demos, on distinct-letter queries. Report the
corresponding letter and END changes; a global output collapse is not induction.
These are discovery criteria, not S1 confirmation or English understanding.

If wrong demonstrations preserve copy letters and only affect END, prioritize
termination acquisition and avoid presenting demo dependence as learned operation
meaning. If both complete-copy and complete-reverse behavior follow demonstrations,
proceed to a separately preregistered randomized-binding test with this frozen
lineage before further evolution. Preserve all negative conditions and limits.

## Integrity and results

All existing workspace tests and clippy pass. Default old/new p8/g3 results,
existing two-name scrambled evaluations, and new single-name control workers
1/4 match exactly after the declared metadata exclusions. Bound/opposite
scoring preserves every traced action, logit, observation and learning event.
Offline reverse scoring matches the CLI; query streams pair across correct and
misleading demonstrations. Invalid scrambled single-name and unrelated-operation
controls are rejected. No probe answer or END teaches in any recorded trace.

The fixed-copy lineage meets its preregistered frozen execution replication
criterion: 875/1,024 exact (85.449%) across independent single-instance panels
and 7,034/8,192 exact (85.864%) on the conventional 1,024-instance panel. This
is replication across query panels for one genome, not across evolutionary seeds.

| Demonstrations | Queries | Correct letters | Correct END | Exact copy | Exact reverse on distinct-letter words |
|---|---:|---:|---:|---:|---:|
| Correct | 1,024 | 96.436% | 91.504% | 85.449% | 0 / 989 |
| None | 1,024 | 96.338% | 0.000% | 0.000% | 0 / 989 |
| Reverse | 1,024 | 75.781% | 86.426% | 50.195% | 0 / 989 |

All conditions have the same 989 distinct-letter and 35 repeated-letter words.
With correct demonstrations, 30/35 repeated-letter queries finish exactly;
33/35 get both letters right without demonstrations, but none terminate with END.
The earlier repeated-letter failure is therefore not a universal limitation of
the existing substrate. Repeated words are excluded from operation-discrimination
scores because copying and reversing them give the same answer.

Correct versus misleading demonstrations improve exact copying by 35.389 points
on distinct-letter queries [30.556, 40.222], but misleading demos improve exact
reversal by zero points (zero observed reversals in either condition). Correct
versus absent demos improve exact copying by 85.449 points [82.910, 87.891].
Intervals are paired whole-instance bootstrap intervals, not uncertainty over
evolutionary seeds. The operation-induction lead criterion fails.

| Conventional fresh audit | Letters | END | Exact |
|---|---:|---:|---:|
| Correct demonstrations | 96.906% | 91.016% | 85.864% |
| No demonstrations | 96.442% | 0.000% | 0.000% |
| Reverse demonstrations | 73.822% | 84.705% | 47.791% |
| Context learning off | 3.802% | 96.033% | 0.000% |
| Hidden-plasticity lesion | 96.906% | 91.077% | 85.925% |
| Length 1 | 31.335% | 97.229% | 30.396% |
| Length 3 | 53.829% | 45.618% | 13.379% |
| Length 4 | 42.081% | 12.695% | 1.489% |

The hidden lesion makes zero hidden updates and does not reduce exact copying;
its small positive difference is five of 8,192 queries. The demonstrated
mechanism relies on existing temporal access and output adaptation, without
showing a useful hidden-plasticity contribution. Strong copying is length-specific.

## Decision

Retain the positive result precisely: this genome reliably executes fixed
length-2 copying on independent inputs, including repeated letters. Its content
copying largely survives removal of demonstrations; termination does not.
Wrong demonstrations additionally damage content, so their effect is not only
termination, but they do not redirect behavior into reversal. Do not call this
flexible operation acquisition, S1 success, or English understanding.

Next run the separately preregistered fixed-reversal history-span comparison.
Establish a second executable primitive before interpreting randomized binding
failure as a naming problem. Preserve local prediction-error learning, no answer
teacher, the generic adapter boundary, and the co-evolution requirement for the
later open-ended mechanism. No new evolution was performed in this study.

Artifacts: `artifacts/research/runs/completed/2026-09-05-delay-demonstration-mechanism/`:
pinned before/after binaries, existing-test/lint/build logs, integrity runs and
traces, 384 paired frozen traces, eight large fresh audits, per-query and
per-instance data, paired intervals, source identity and `summary.json`.
