# 2026-09-04: query-prefix learning as a fast-weight memory mechanism

Status: completed frozen-genome diagnostic; broad positive-effect rule failed, seed-specific mechanism signal found.

## Question and hypothesis

The copy seed27 genome learns 94.8% of demonstration answer letters at 32 passes
but only 3.7% of query letters under frozen probes. It has fast_weight_retention=1.
A possible mechanism is writing the just-observed source into fast weights during
the demonstration and reading it back during the answer. Frozen probes suppress
those writes even when receiving the naturally supplied query prefix.

Hypothesis: allowing the existing predictive-coding rule to update on naturally
observed query-prefix tokens increases autonomous answer accuracy. No answer or
END target is taught during answer emission. This can establish an execution/
working-memory mechanism, not acquisition of operation meaning by itself.

## Contract

Add a default-off generic adapter option --learn-from-probe-context true. Tasks
mark naturally emitted prefix targets via teaching_target; scored answer steps
never update. Only critic-free categorical prediction is allowed. Preserve the
same local learning rule, no reward, no BPTT, no transported weights, and no
brain/task-specific representation. Add a count of prefix-learning ticks. Keep
old frozen behavior exact when the option is off; use schema11.

Use all three copy-only wl2 selected genomes from the execution calibration,
without further evolution. At seed90451, si128, wl2, four demos/eight autonomous
queries, lp8, compare correct/absent demos crossed with prefix learning off/on.
Queries and all environment draws stay paired across each comparison. Report
content, END, exact answers and per-instance paired effects. No seed90421.

## Decision rule and budget

Positive mechanism screen: >=20 percentage points content gain in the nominated
seed27 genome and positive gains in the other two genomes, with no answer-target
exposure. If absent-demo/prefix-learning also succeeds, classify it as inherited
input-storage/execution rather than demonstration-dependent acquisition. Smaller
or seed-specific effects remain discovery evidence and do not meet this screen.

Before measurement: old/new default-off p8/g3 semantic equality; worker1/4
agreement for prefix-learning enabled; direct trace proof that teaching targets
occur only in unscored prefixes and equal the next naturally emitted observation;
existing workspace tests/lint. Twelve frozen evaluations and up to three smoke
runs, under five minutes of CLI work after build. Archive negative results too.

Before launch, set --distinct-words true for the twelve frozen comparisons so
queries cannot duplicate demonstration words. The default-off equivalence smoke
retains distinct-words=false to match the preserved binary's ordinary protocol.

## Results

Default-off results match the preceding binary exactly apart from new config/
metric fields, schema and timing. Enabled worker1/4 results match. Direct traces
show zero teaching targets on scored answers and prefix targets equal to the
next natural observation. Enabled frozen audits have exactly8192 prefix-learning
ticks (128 instances x 8 queries x 8 prefix tokens). All24 existing tests and lint
passed. Four smoke runs were needed for old/off and enabled-worker1/4 comparisons,
one more than the initial three-run estimate; no scientific arm or gate changed.

| Genome seed | Demos | Context learning | Query letters | END | Exact |
|---:|---|---|---:|---:|---:|
| 7 | correct | False | 7.666% | 100.000% | 0.488% |
| 7 | correct | True | 7.666% | 100.000% | 0.488% |
| 7 | none | False | 7.666% | 100.000% | 0.488% |
| 7 | none | True | 7.666% | 100.000% | 0.488% |
| 27 | correct | False | 3.369% | 96.875% | 0.000% |
| 27 | correct | True | 36.084% | 10.840% | 0.195% |
| 27 | none | False | 3.467% | 0.000% | 0.000% |
| 27 | none | True | 32.666% | 0.293% | 0.098% |
| 47 | correct | False | 4.932% | 94.531% | 0.000% |
| 47 | correct | True | 7.178% | 54.688% | 0.000% |
| 47 | none | False | 5.078% | 93.262% | 0.000% |
| 47 | none | True | 7.178% | 54.590% | 0.000% |

Seed27 gains32.71 percentage points in answer letters with correct demos, but END
falls from96.88% to10.84%; exact remains0.20%. With no demos, context learning
still reaches32.67% letters. This supports input-time fast-weight storage in a
particular evolved learner, not demonstration-dependent acquisition or reliable
execution. Seed7 has no gain; seed47 gains2.25 points, so the preregistered
all-genome positive-effect screen fails. Do not label this a general solution.

Next: matched evolution with context learning enabled throughout versus disabled,
under the same distinct-word contract. Test whether selection can coordinate
input memory and termination; do not expand relay search before this comparison.
Artifacts: completed/2026-09-04-query-context-learning/, pinned schema11 binary,
source patch/hashes, exact argv, raw paired audits, integrity.json and summary.json.
