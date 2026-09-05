# 2026-09-04: evolve two-letter copying with fixed random hidden feedback

Status: completed; preregistered gates failed.

## Question

The repaired PC fixed-feedback option passes default/non-PC equivalence,
worker1/4 checks, positive hidden-update witnesses and zero-update lesions.
Frozen mode switches alone do not improve all three existing genomes. Does
training under this alternative existing policy help evolution discover useful
hidden learning or coordinated two-letter execution?

## Contract

Three new p128/g400 runs, seeds7/27/47, same contract as two-letter-search-depth:
copy fixed, word_len2, distinct words, demos4/queries8/lp8, PC/autonomous,
context learning enabled, channels4, ti16/di32/si128, audit25/workers14,
canonical TOML/interface fraction1.0. Only --hidden-feedback categorical changes.
Keep the channel genes/search settings present; the fixed policy uses scalar
receptors and fixed sign projections, so channel genes are unused by that policy.
This is a whole-policy comparison, not an isolated rank/gain manipulation.

The stored default-policy400-generation results are the controls. Both policies
start with identical founder-generation genotype initialization because the flag
changes agent learning only and consumes no search RNG. Initial scalar/channel
receptors are zero; verify the generation0 evaluation matches before attributing
later differences to the policy. Pin tested schema12 source/binary and exact plans.
Maximum three finite searches,30 minutes. No further budget increase.

Fresh seed90531, si128, paired queries: control genome/default policy and new
genome/fixed policy. New genomes also get no demos, internal-plasticity lesion,
and the default-policy substitution separately. Audit new genomes at length3
without evolution.18 total frozen audits, per-instance metrics, no confirmation90421.

## Decision

Execution floor: >=80% exact in all new seeds on run-sealed and fresh panels.
Policy benefit: all three paired fresh exact gains positive and mean>=10 points.
A claim that hidden learning drives the gain additionally requires >=10-point
paired exact loss under its lesion in every new genome. Report intervals over
whole instances, all seeds, content/END/exact and hidden-update counts.
No-demo success is inherited execution, not induced operation meaning. Fixed-name
copying cannot establish S1. Negative results remain indexed; a new substrate or
training-contract intervention requires its own explicit proposal.

## Results and conclusion

All three searches completed within 12 minutes in total. Founder-generation
leading evaluations match the default-policy controls exactly. All three gates
failed: execution, policy benefit, and a causal contribution from hidden learning.

| Seed | Run-sealed exact | Fresh control exact | Fresh fixed letters | Fresh fixed END | Fresh fixed exact | No-demo exact | Hidden-lesion exact | Length-3 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1.562% | 2.246% | 17.969% | 97.070% | 1.758% | 1.758% | 1.758% | 0.000% |
| 27 | 0.977% | 1.270% | 13.037% | 100.000% | 0.781% | 0.781% | 0.781% | 0.000% |
| 47 | 12.891% | 7.910% | 41.309% | 87.988% | 11.035% | 10.938% | 11.035% | 1.562% |

Paired fresh exact effects, in percentage points with 95% whole-instance
bootstrap intervals (10,000 resamples, RNG 905031): seed 7 −0.488 [−1.270,
0.195]; seed 27 −0.488 [−1.172, 0.195]; seed 47 +3.125 [1.367, 4.883].
The mean effect is +0.716 points. One positive seed does not meet the
preregistered rule requiring a consistent effect of at least 10 points on average.

The fixed-policy genomes made 401,236, 440,134, and 364,829 nonzero hidden
updates on the fresh panel. Their lesions made zero and left exact answers
unchanged in every paired instance. Substituting the default feedback policy
also left aggregate exact rates unchanged. Updates alone are therefore not
evidence that this hidden-learning pathway drives execution. This comparison
includes evolution of scalar versus channel receptors; it does not isolate
feedback rank or gain. No-demo performance again provides no acquisition evidence.

Retain the option repair, but do not promote fixed feedback as a better default.
Next inspect whether the reproduction signal hides complete performers before
changing that signal, then test a separately preregistered genetic mutation lever.

Artifacts: `artifacts/research/runs/completed/2026-09-04-fixed-feedback-search/`:
three plans/results/analyses, 18 fresh audits, paired intervals, source and binary
identity, commands, timings, and `summary.json`. Confirmation seed 90421 unused.
