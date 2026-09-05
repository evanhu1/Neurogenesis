# 2026-09-04: does the reproduction signal align with complete execution?

Status: completed; preregistered gates failed.

## Question

Token success allocates reproduction, while complete autonomous answers are the
research endpoint. Check whether this proxy materially misranks current populations
and whether a completion-only atomic event would have adequate support at founding.
This is a diagnostic, not a new reproduction rule or fitness scalar.

## Contract

For each default-policy and fixed-feedback400-generation two-letter run, inspect
all128 persisted terminal-population evaluations. Report viable counts under
nonzero token versus nonzero complete-query events, total exact successes, rank
association (tied ranks), and the exact count of the token leader versus the
maximum available exact count. Respect individual-ID ordering for ties.
These are training-panel diagnostics of existing populations, not held-out claims.

Run three p128/g1 founder censuses, seeds7/27/47, otherwise the same default-policy
copy wl2 contract: distinct words, demos4/queries8/lp8, PC/autonomous/context
learning, channels4, ti16/di32/si128, workers14, canonical TOML and all defaults.
Stopping after the initial evaluation saves every founder's metrics before any
reproduction. Verify generation0 evaluation matches the corresponding longer run.
No task, learner, selection or source-code change. Pin the current schema12 binary.

## Decision and budget

A completion-only search is eligible for a later explicit proposal only if at
least13/128 founders have nonzero complete-query events in every seed. This is a
conservative viability screen, not proof that fewer parents makes search impossible.
If it fails, do not implement that change in this study. Quantify terminal rank
alignment without claiming it explains the entire execution gap. No additional
winner selection on fresh test panels, no confirmation90421. Three one-generation
runs and artifact analysis, at most two minutes.

## Results and conclusion

The founder-generation leading evaluations exactly match the longer default
runs. The proposed viability screen fails in all three seeds.

| Seed | Token-viable founders / 128 | Exact-viable founders / 128 | Total complete answers |
|---:|---:|---:|---:|
| 7 | 124 | 0 | 0 |
| 27 | 121 | 1 | 1 |
| 47 | 124 | 3 | 3 |

A completion-only rule would provide no reproducing founder in seed 7 under
this panel. Seeds 27 and 47 also fall far below the 13-founder screen. This
rejects the proposed immediate change, not all possible forms of exact-event
selection or a later switch after competence has emerged.

| Seed | Policy | Token/exact rank correlation | Token leader exact count | Best available exact count |
|---:|---|---:|---:|---:|
| 7 | Default | 0.731 | 5 | 6 |
| 7 | Fixed | 0.624 | 2 | 2 |
| 27 | Default | 0.292 | 1 | 1 |
| 27 | Fixed | 0.409 | 1 | 1 |
| 47 | Default | 0.927 | 20 | 20 |
| 47 | Fixed | 0.965 | 27 | 27 |

All terminal populations have 128 token-viable genomes and 122–127 exact-viable
genomes. Token leaders attain the maximum available complete-answer count in
five populations and trail it by one answer in the sixth. This offers little
support for the specific explanation that current rankings hide a much stronger
complete executor. It does not measure all effects of token competition on the
search trajectory. These are training-panel counts, not generalization scores.

Do not implement completion-only reproduction from founders. Proceed with the
separately preregistered neuron-level coefficient mutation comparison; preserve
the existing task events, local learning rule, and generation budget.

Artifacts: `artifacts/research/runs/completed/2026-09-04-completion-signal-census/`:
three founder plans/results, commands, source/binary identity, timings, census
script and `summary.json`. No new test panel or confirmation seed inspected.
