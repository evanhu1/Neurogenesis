# 2026-09-04: one-character execution floor and relay search

Status: completed; neither execution floor nor relay-benefit gate passed.

## Question and hypothesis

Can the existing substrate copy one previously observed character across the
separator, when the query character was absent from demonstration source/answer positions?
Does allocating more mutations to the existing generic delay-relay operator
help evolutionary search discover that elementary execution behavior?

This is a memory/execution calibration, not operation induction. It does not
supply a task-owned register or a seeded delay line. The relay operator already
exists, samples sources/outputs generically, and is inherited/mutated by evolution.

## Contract

Allow word_len1 in fixed-name environments; randomized copy/reverse controls
still require length>=2. Add --distinct-words true as an environment sampler
option (implied by scrambled bindings). All four demos plus eight queries are
distinct, so query characters are absent from the demo source/answer positions (instruction text still uses the shared alphabet). Sampling is
uniform without replacement; use at most half the word space to bound rejection
cost. Other task/learner behavior is unchanged.

Task copy only, fixed names, wl1, four demos/eight queries, lp8, PC, autonomous,
distinct words, --learn-from-probe-context true in both arms. Channels4, p128/g100, seeds7/27/47, ti16/di32/si128, one rollout,
audit25, workers14. Arms add_delay_relay_probability=0.05 (current default) versus
0.4; every other parameter inherits the preceding canonical configuration.
No seeded delay line, no structural-plasticity mechanism, no new founder TOML.

Maximum six runs, 15 minutes after plans. Keep all outputs even on failure.
Frozen audits use new discovery seed90441, si128, correct versus no demos and
per-instance metrics. No confirmation seed90421. Verify the new sampler on
128 trace instances, prove zero demo/query character overlap, and require
worker1/4 determinism before launch. Run existing tests and lint, adding no tests.

## Decision rule

A reproducible execution floor requires >=80% autonomous exact answers in all
three seeds on both run-sealed and fresh frozen audit panels. Report every seed,
content/END accuracy, demo-answer accuracy, and topology. A frozen no-demo success
would establish inherited memory/execution, not lifetime acquisition; report that
distinction explicitly. Relay benefit requires all three fresh paired seed-level
point effects positive and >=10 percentage points mean exact gain; it remains a
discovery finding pending an independent confirmation contract.

If neither arm clears the floor, do not claim recurrence/structural plasticity is
necessary or impossible. Use the observed traces, learning/dose diagnostics and
search trajectories to choose the next bounded intervention. Do not keep scaling
binding-inference tasks while this floor is missing. This static calibration is
not the project's co-evolutionary mechanism.

## Prelaunch revision and rationale

The two-letter context-trained study completed all six runs. Enabled learning
improved fresh exact scores to0.39%,0.49%,4.10% versus0.20%,0%,0.29% disabled,
well below the80% floor. Both one-character arms therefore permit naturally
observed query-prefix learning so that the basic memory test includes the
existing fast-weight pathway. This is fixed-copy execution, not acquisition.
The high-relay arm is0.4 rather than the deferred draft's0.5: other structural
probabilities sum to0.59 and validation requires total<=1. No other structural
probability is changed. This replaces no-mutation probability with relay attempts.
The source remains the tested schema11 revision, without new learning machinery.

## Results

All six runs completed. Both relay probabilities passed worker1/4 deterministic
smokes; 128 traces verified distinct demo/query characters and no probe-answer
teaching. The unchanged behavior binary had passed all 24 existing tests/lint.

| Relay probability | Seed | Hidden nodes | Run-sealed exact | Fresh letters | Fresh END | Fresh exact | No-demo exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 7 | 9 | 29.102% | 31.445% | 95.312% | 26.758% | 26.758% |
| 0.05 | 27 | 20 | 36.035% | 34.473% | 100.000% | 34.473% | 34.473% |
| 0.05 | 47 | 12 | 12.402% | 16.504% | 95.996% | 12.500% | 12.500% |
| 0.4 | 7 | 34 | 32.715% | 30.957% | 100.000% | 30.957% | 30.957% |
| 0.4 | 27 | 40 | 31.836% | 29.785% | 100.000% | 29.785% | 29.785% |
| 0.4 | 47 | 37 | 18.848% | 18.848% | 100.000% | 18.848% | 18.848% |

Fresh exact effects of increased relay probability (percentage points, paired
whole-instance bootstrap 95% intervals, 10000 resamples, RNG904041):

- Seed 7: 4.199 [3.223, 5.273].
- Seed 27: -4.688 [-5.762, -3.613].
- Seed 47: 6.348 [3.516, 9.180].

Mean gain is 1.95 percentage points, with one negative replication, below the
10-point all-positive rule. Neither arm approaches the 80% execution floor.
Increased relay mutation produces more hidden nodes without consistent benefit.
All six correct/no-demo scored results are identical: this is partial inherited
execution using natural input-time learning, not demonstration-induced meaning.
Enabled audits each perform 7168 prefix-learning steps; correct demos add 36864
learning ticks, absent demos zero. Raw results retain action/internal update
counts, demo-answer metrics and forward work. Audits used RAYON_NUM_THREADS=2
alongside discovery workers14; timings are not isolated throughput benchmarks.

The plans confirm initial_connection_fraction=1.0: symbolic, like next-token,
already uses the CLI's dense interface preset. References to its nominal generic
0.25 default must not be interpreted as the executed symbolic configuration.

## Decision

Stop increasing relay search on this result. Frozen character-level and learning
lesion audits will distinguish restricted alphabet coverage from general noisy
memory. Any future search increase must follow the mechanism evidence. These
static calibrations do not meet S1 or establish a co-evolutionary capability ratchet.

Artifacts: completed/2026-09-04-one-character-memory/, pinned binary/source,
128 protocol traces, four deterministic smokes, six plans/results/analyses,
12 paired frozen audits, summary.json and exact commands/timings.
