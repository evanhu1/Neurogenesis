# 2026-09-04: can continued selection broaden elementary copying?

Status: completed; search-depth benefit passed, reproducible execution floor failed.

## Motivation

Existing one-character learners copy fixed subsets of 4–9 letters. Prefix-learning
lesions erase most success; hidden-learning lesions are null. All input/output
connections exist. Actual prediction traces show target logits rise after input
learning, but many targets remain below a recurring fallback output. Five separate
frozen parameter changes did not solve coordinated content/END prediction.

The question is evolutionary accessibility under the existing mechanism. Before
new representations or learning machinery, test whether the short 100-generation
search merely stopped before coordinated output parameters spread to more letters.

## Contract

Repeat exactly the default-relay (0.05) one-character study at generations400
instead of100: population128, seeds7/27/47, copy wl1 fixed, distinct words,
demos4/queries8/lp8, PC/autonomous, context learning enabled, channels4,
ti16/di32/si128, audit25/workers14, canonical seed TOML, all other defaults.
The executed symbolic interface fraction is1.0. No new founder wiring, seeded
memory, learning rule or task success definition. Pin the validated tracing binary;
normal old/new and worker1/4 results were exact for symbolic and next-token.

Run three plans, then three finite searches, maximum30 minutes after launch.
Verify the first100 generation evaluations reproduce the earlier short runs,
excluding timings and the generation99 terminal/reproduction flag. Earlier results
supply that checkpoint; do not rerun separate short controls.

Fresh audit seed90491, si128, queries8: evaluate short and long selected genomes
on identical words. Long genomes additionally get absent demos and context-off
lesions. Report per-instance metrics and all evolutionary seeds. Also audit long
selected genomes on length2 at the same new audit seed, without evolution, as
transfer discovery; this differs in task content and is not a paired length1 test.
No confirmation seed90421. No selecting a new search contract after reading results.

## Decision

Execution floor remains >=80% exact in every long-run seed on both run-sealed and
fresh audit. Search-depth benefit requires all three paired fresh exact gains
positive and mean >=10 percentage points; report paired whole-instance intervals.
Retain no-demo/lesion distinctions: fixed-copy success is execution, not acquired
operation meaning. Length2 transfer is descriptive, not an S1 gate.

If gains remain limited, record how character coverage and search trajectories
change. Do not infer structural-plasticity necessity, and do not continue doubling
search indefinitely. A larger encoding intervention needs a separate explicit
mechanism proposal grounded in these findings.

## Results

All three runs completed. The first100 generation evaluations, metrics, topology
counts and synaptic work match the earlier short runs. Generation99 differs only
in expected terminal/reproduction metadata: the long run selects parents and
creates128 offspring; the short run stops. Those differences are excluded from
the prefix comparison, not from the recorded work budget.

| Seed | Selected generation | Hidden nodes | Run-sealed exact | Fresh short exact | Fresh long letters | Fresh long END | Fresh long exact | No-demo exact | Context-off exact | Length2 exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 374 | 74 | 47.266% | 26.074% | 46.289% | 100.000% | 46.289% | 46.289% | 0.000% | 0.195% |
| 27 | 349 | 66 | 58.301% | 36.133% | 57.227% | 99.805% | 57.227% | 56.641% | 3.125% | 2.734% |
| 47 | 324 | 55 | 80.469% | 10.547% | 83.496% | 95.312% | 78.809% | 77.148% | 0.293% | 14.258% |

Paired fresh exact gains (percentage points; 95% whole-instance bootstrap,
10000 resamples, RNG904091):

- Seed 7: 20.215 [18.457, 22.070].
- Seed 27: 21.094 [18.945, 23.340].
- Seed 47: 68.262 [65.625, 70.996].

The mean gain is36.52 points, positive in all three seeds, so the search-depth
benefit rule passes. The80%-in-every-seed execution gate fails. Seed47 exceeds80%
on its run-sealed panel but reaches78.81% on the new panel; the other seeds remain
well below the floor. These intervals condition on the chosen genomes; there are
three evolutionary replications. No confirmation seed90421 was inspected.

No-demo scores remain similar, while context-off lesions nearly erase copying.
The result supports greater evolutionary accessibility of input-time execution,
not induction of operation meaning. One-letter-trained genomes transfer weakly
to length2, reaching at most14.26% exact. Fixed-length training itself could
encourage early termination, so this transfer result does not isolate a neural
capacity limit.

## Decision

Run the preregistered frozen transfer/mechanism diagnostic (lengths1–4,
repeated-letter strata, current hidden-learning lesions). Then give two-letter
training the same400-generation budget before proposing a new substrate. Do not
keep doubling search after that bounded comparison. Static copying is calibration;
S1 acquisition and retained co-evolutionary progress remain unestablished.

Artifacts: completed/2026-09-04-copy-search-depth/, three plans/results/analyses,
15 raw frozen audits, binary/source hashes, prefix-integrity records and summary.
Standalone plots: diagnostics/2026-09-04-execution-synthesis/search-depth.png and
search-depth.pdf, with plotting source and pinned library versions.
