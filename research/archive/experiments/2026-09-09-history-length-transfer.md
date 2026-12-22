# Length transfer of the acquired-operation architecture

Status: completed; original preregistration retained below.

Does the unchanged four-bank, locally learned readout acquire three-letter copy
and reverse from equally broad demonstrations? This tests a fresh lifetime at a
new length, not transfer of weights learned in a previous lifetime. It is easier
than zero-shot length generalization. Compare the four-bank architecture with a
six-bank diagnostic to distinguish the short history horizon from failure to
use more history. Increasing memory here is a controlled representational
intervention after replicated acquisition, not a search budget increase.

Fresh panel 93181, four instances for fixed copy and reverse, 256 distinct
demonstrations shown twice, 32 distinct autonomous queries, length 3, greedy PC,
query learning off. Equal-at-birth readouts, same .1 learning rate, no tuning.
Four total cells (two operations by two memory depths). Require >=50% exact
in every lifetime for a transfer lead; for a capacity rescue require six-bank
minus four-bank exact >=25 points in each reversal lifetime. Keep all failures.

Budget: four frozen evaluations plus plans, <=15 seconds and 160 million charged
synapse operations, one Rayon worker/process. No teacher-forced primary scoring.


## Results and decision

Each lifetime has 32 autonomous queries; learning is disabled throughout probes.

| Arm | Complete answers | Correct letters | Correct END | Complete by lifetime |
|---|---:|---:|---:|---|
| copy/four | 78/128 (60.94%) | 320/384 | 118/128 | 20,20,18,20 |
| copy/six | 62/128 (48.44%) | 304/384 | 116/128 | 16,17,14,15 |
| reve/four | 0/128 (0.00%) | 177/384 | 105/128 | 0,0,0,0 |
| reve/six | 4/128 (3.12%) | 197/384 | 122/128 | 0,2,0,2 |

Four-bank copying passes the >=50%-in-every-lifetime gate (20,20,18,20 of32).
Four-bank reversal fails completely. Six banks fail both the copying transfer
gate (16,17,14,15) and reversal rescue gate (0,2,0,2). Extra history capacity is
not sufficient to recover learned reversal under this contract. These are fresh
lifetimes trained at length three, not zero-shot transfer of previously acquired
weights. No general variable-length algorithm has been established.

All four cells completed, but the last whole cell crossed the nominal
160-million-operation cap by 1,862,072 operations (1.16%). The between-cell work
check permits this overrun; record it as a budget miss. No further cells ran.

Original batch accounting: 7.381 seconds and 161,862,072 charged synapse operations, including recorded plans and replays. Environment-only protocol audits and compilation are separate. Each CLI process uses one worker.

Artifacts: `artifacts/research/runs/completed/2026-09-09-history-length-transfer/`.
Commands preserve their original active paths; relocate that prefix to replay.
