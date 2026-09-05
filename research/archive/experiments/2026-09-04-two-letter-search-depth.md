# 2026-09-04: two-letter copying at the established longer search budget

Status: completed; execution and minimum-benefit gates failed.

## Question

One-letter search improves with400 generations, but transfer to longer strings is
weak and traces often emit END early. Length transfer from fixed one-letter
training cannot establish a substrate incapacity. Does the same longer search
budget improve execution when two-letter outputs are themselves trained?

## Contract

Extend the context-enabled arm of the earlier context-trained-copy experiment
from100 to400 generations, with every other task/search parameter unchanged:
copy fixed, word_len2, distinct words, demos4/queries8/lp8, PC/autonomous,
context learning enabled, channels4, p128, seeds7/27/47, ti16/di32/si128,
audit25/workers14, canonical TOML and executed interface fraction1.0.
Pin the already validated schema11 binary. No code change or new architecture.

Three plans and finite runs, maximum30 minutes. Require exact first100 generation
evaluations against the stored shorter results. At generation99 only termination
and resulting reproduction metadata may differ; compare work/evaluations explicitly.

Fresh seed90511, si128, paired short/long selected genomes; also long no-demo and
long context-off controls. Audit the long genomes on length3 without evolution as
transfer discovery. Report content, END, exact and whole-instance paired intervals.
No confirmation90421. No retrospective gate changes or further automatic doubling.

## Decision

Same execution gate: >=80% exact in all three long-run seeds on run-sealed and
fresh panels. Search-depth benefit: all three paired fresh effects positive and
mean>=10 percentage points. Fixed copy remains execution calibration, not operation
induction. If it fails, use observed behavior to specify a new mechanism/contract
experiment; do not infer structural plasticity necessity from this result.

## Results

The initial seed7 process was stopped by a user-turn interruption at generation63,
before result persistence. Its log/plan are preserved under interrupted/attempt1-seed7.
After the user resumed, the identical finite suite restarted and all three runs
completed. There was no configuration or gate change. First100 generation
evaluations reproduce the stored100-generation controls; generation99 differs only
in terminal/reproduction bookkeeping. Final and interrupted work remain separate.

| Seed | Selected generation | Hidden nodes | Run-sealed exact | Fresh short exact | Fresh long letters | Fresh long END | Fresh long exact | No-demo exact | Context-off exact | Length3 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 374 | 90 | 2.246% | 0.586% | 19.580% | 93.359% | 1.855% | 1.855% | 0.000% | 0.000% |
| 27 | 324 | 55 | 0.488% | 0.195% | 7.715% | 99.414% | 0.293% | 0.293% | 0.000% | 0.000% |
| 47 | 399 | 76 | 8.301% | 2.734% | 38.232% | 81.152% | 7.031% | 7.227% | 0.000% | 0.391% |

Fresh exact gains in percentage points (95% paired whole-instance bootstrap,
10000 resamples, RNG905111):

- Seed 7: 1.270 [0.684, 1.953].
- Seed 27: 0.098 [0.000, 0.293].
- Seed 47: 4.297 [2.930, 5.762].

All point effects are positive, but their mean is only1.888 percentage points,
below the10-point rule. Neither execution nor minimum-benefit gate passes. Correct
and absent demos yield identical scored metrics in seeds7/27 and a slight no-demo
advantage in seed47. Context-off exact is zero for all three. Length3 transfer
is zero in two seeds and0.391% in seed47. Thus greater search depth does not repair
coordinated two-letter execution under this contract, despite helping one-letter
copying substantially. This still does not prove a substrate impossibility.

## Decision

Stop increasing the generation budget. The existing fixed random hidden-feedback
control was bypassed in PC mode; repair and validate that option, then compare
policies during evolution under the same400-generation budget. No new neural
representation or answer teacher is introduced. Fixed-copy gains remain execution
calibration, not S1 acquisition or co-evolutionary progress.

Artifacts: completed/2026-09-04-two-letter-search-depth/, interrupted attempt,
three final plans/results/analyses,15 paired/transfer audits, source/binary hashes,
exact prefix checks, timings and summary.json. No confirmation90421 inspected.
