# 2026-09-04: make the existing fixed-feedback control usable with predictive coding

Status: completed; option repair validated, frozen switches show no broad benefit.

## Motivation

Current hidden-learning lesions have small effects despite active evolved receptors.
Source inspection finds that --hidden-feedback categorical is bypassed whenever
predictive_coding is true: the first match arm always chooses evolved channels.
Thus that CLI option has not supplied the existing fixed random error projection
in the critic-free regime used by this research. Testing it is a controlled
alternative before introducing new memory representations or plasticity rules.

## Implementation contract

Honor explicit hidden-feedback categorical before the predictive-coding default.
Reuse the existing fixed per-neuron sign projection, scalar receptor, eligibility
and three-factor update. No reward in PC mode, answer teaching, weight transport,
BPTT, task representation or new initialization. The default remains evolved
neuromodulatory channels, with zero channels disabling that hidden pathway.
Both receptor families still begin at zero and evolve; this is not a claim that
fixed feedback will automatically yield useful hidden learning. This policy
comparison does not isolate feedback rank, gain magnitude, or receptor recruitment.
Use schema12 to distinguish the formerly ignored PC opt-in. Preserve all default
and non-PC behavior exactly apart from schema/timing. Document the true semantics
of the legacy reward/default flag label in PC mode.

## Validation and diagnostic

Use preserved before/after binaries. Compare p8/g3 old/new next-token PC default,
symbolic PC default, and symbolic non-PC categorical feedback. New PC fixed-feedback
runs at workers1/4 must agree. Trace-disabled evaluation remains unchanged apart
from the explicitly selected policy. Run all existing workspace tests and lint;
add no tests.

Use all three one-letter400-generation selected genomes, unedited. Audit at
seed90521, si128, word lengths1/2, correct demos4/lp8/queries8, distinct words,
PC/autonomous/context learning on. Compare default evolved feedback, fixed feedback,
and fixed feedback with internal-plasticity lesion (18 frozen evaluations).
Require a positive hidden-update witness for the fixed mode and zero hidden
updates under its lesion. Report all scores and update counts; these frozen mode
switches are mechanism diagnostics, not evolved achievements or an acquisition gate.
No confirmation90421.

Maximum eight small integrity runs and18 frozen evaluations, five minutes after
build. Only after correctness is established, preregister any evolution under the
alternative policy. Keep previously launched searches on their pinned binary.

## Results

All eight small integrity runs and18 frozen audits completed. Old/new PC defaults
and non-PC fixed feedback match exactly apart from schema/timing; new PC fixed
feedback is worker1/4 exact. All24 existing workspace tests and clippy pass.
No tests were added. The fixed policy produces nonzero hidden updates in all six
frozen genome/length combinations; its hidden lesion reduces them to zero.

| Genome seed | Length | Default exact | Fixed exact | Fixed-lesion exact | Fixed hidden updates |
|---:|---:|---:|---:|---:|---:|
| 7 | 1 | 47.266% | 47.266% | 47.266% | 501369 |
| 7 | 2 | 0.293% | 0.293% | 0.293% | 635663 |
| 27 | 1 | 58.105% | 57.031% | 58.105% | 882187 |
| 27 | 2 | 2.344% | 2.344% | 2.344% | 1106031 |
| 47 | 1 | 77.246% | 77.051% | 77.148% | 258309 |
| 47 | 2 | 13.477% | 13.184% | 13.379% | 335117 |

Frozen policy switching does not broadly improve these genomes. It changes the
hidden teaching route as intended, but the genomes were evolved using the other
route. These numbers do not establish how search behaves when the alternative
policy is used throughout training. Both policies remain local, critic-free
prediction-error learning with naturally emitted targets and no answer feedback.

## Decision

Run the separately preregistered fixed-feedback-search comparison on two-letter
copying at p128/g400 with three seeds. Preserve all task, founder and search settings;
change only the agent policy and use the saved default-policy400-generation runs
as controls. Test hidden-learning dependence in any apparent gain.

Artifacts: completed/2026-09-04-fixed-feedback-control/, before/after binaries,
source/hash, builds/tests/lint, eight integrity runs,18 frozen audits with raw
per-instance counters, integrity.json and summary.json. No confirmation90421.
