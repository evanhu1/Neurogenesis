# 2026-09-04: evolve copying with query-context learning

Status: completed matched calibration; execution and minimum-benefit gates failed.

## Question

Can evolution coordinate content and END prediction when the same local learner
can write naturally observed query inputs to fast weights? A frozen genome showed
3.4%→36.1% content with prefix learning, but END collapsed. That is not exact
execution and did not meet the earlier all-genome positive-effect screen.

## Contract

Two arms --learn-from-probe-context false/true. Task copy only, fixed names,
word_len2, --distinct-words true, four demos/eight queries, lp8, PC, autonomous.
Channels4, p128/g100, seeds7/27/47, ti16/di32/si128, one rollout, audit25,
workers14. All other canonical defaults unchanged. Same words/panels across the
paired arms; answer/END labels never teach. The true arm has 64 additional local
updates on naturally supplied prefix tokens per lifetime; task/forward tick
budgets match, local-update compute does not. Count this difference explicitly.

Maximum six runs, 15 minutes after plans. Use the tested/pinned schema11 binary.
Earlier fixed-mode runs lack distinct query sampling and are historical context,
not the matched control. Existing workspace tests/lint and default-off/worker
checks have passed; retain those source/binary hashes.

Frozen audit seed90461, si128: match each arm's training context policy and compare
correct versus absent demos; also evaluate the true-arm genome with context off
as a mechanism lesion. All queries remain paired. Do not inspect seed90421.

## Decision rule

Execution floor: >=80% exact on both run-sealed and fresh audit in all three true
arm seeds. Context-learning discovery benefit: all three paired-seed exact effects
positive, mean >=10 percentage points on the fresh panel, without answer teaching.
No-demo success is inherited execution/input memory, not induced operation meaning.
Report per-instance uncertainty, every seed, content/END/exact, demo content, and
update counts. If the rule fails, record the result and reassess the mechanism;
do not claim a structural-plasticity necessity or an S1 acquisition pass.

## Results

All six runs completed under the15-minute cap. Each arm used the same distinct
query sampling, canonical founder configuration, and frozen schema11 binary.
Fresh audits used seed90461 and128 paired instances (1024 queries per genome).
During overlapping audits RAYON_NUM_THREADS=2, discovery workers=14; timing is
recorded for budgeting, not isolated performance comparison.

| Training context | Seed | Run-sealed exact | Fresh letters | Fresh END | Fresh exact | Fresh no-demo exact | Context-off lesion exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| False | 7 | 0.195% | 5.371% | 99.316% | 0.195% | 0.293% | — |
| False | 27 | 0.000% | 3.320% | 89.062% | 0.000% | 0.000% | — |
| False | 47 | 0.098% | 5.811% | 96.484% | 0.293% | 0.195% | — |
| True | 7 | 0.781% | 8.936% | 100.000% | 0.391% | 0.391% | 0.098% |
| True | 27 | 0.391% | 8.105% | 100.000% | 0.488% | 0.488% | 0.293% |
| True | 47 | 3.809% | 28.320% | 77.832% | 4.102% | 4.004% | 0.000% |

All paired-seed context-policy effects are positive, but their mean is only1.50
percentage points, below the preregistered10-point discovery benefit. Exact
paired effects (95% whole-instance bootstrap intervals,10000 resamples, RNG904061):
- Seed7: 0.195pp [0.000, 0.488].
- Seed27: 0.488pp [0.098, 1.074].
- Seed47: 3.809pp [2.539, 5.176].

These intervals condition on the selected genomes and sampled panel; three search
seeds remain the replication units for claims about evolution. No confirmation
seed90421 was inspected. Removing demonstrations leaves almost identical exact
performance in the enabled arm. Thus the gain concerns inherited execution/input
storage, not induction from demos. The stronger seed47 result falls from4.10%
to0% exact under the context-learning lesion, supporting that mechanism locally.

Enabled fresh audits performed8192 prefix-learning steps, disabled audits zero.
Demo learning remained45056 ticks per correct-demo panel in both arms. Local
update work is additional and not compute matched, despite equal forward tick
budgets. The run-sealed update diagnostics below count nonzero action/internal
edge updates; they are not synaptic forward-operation counts.

| Context | Seed | Demo-answer accuracy | Action edge updates | Internal edge updates |
|---|---:|---:|---:|---:|
| False | 7 | 3.906% | 2696663 | 136512 |
| False | 27 | 88.110% | 2165485 | 40957 |
| False | 47 | 6.152% | 1709654 | 172320 |
| True | 7 | 4.004% | 3429554 | 106052 |
| True | 27 | 3.613% | 1542736 | 144175 |
| True | 47 | 25.208% | 3497965 | 116172 |

## Decision

Neither arm meets the80% execution floor. Do not scale binding inference on this
result. Proceed to the one-character execution calibration, retaining natural
query-context learning in both arms, and compare the existing delay-relay search
operator at its default and a higher valid probability. No new neural mechanism
or task-owned state is justified by this failure alone.

Artifacts: completed/2026-09-04-context-trained-copy/, pinned binary and source
patch/hash, six plans/results/analyses,15 frozen audits with raw per-instance rows,
exact argv/environment/timing, and summary.json with paired intervals.
