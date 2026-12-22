# Fresh-panel demonstration coverage curve

Status: completed.

The previous screen failed its 50% exact gate. Nevertheless its generic linear
history readout produced 12/64 complete reversals (including non-palindromic
inputs in the captured trace), compared with 1/64 with one fewer bank. It remains
unclear whether this is a robust learned operation or fitting a few transitions.
Use the identical four-bank genome; no architecture, learning-rate or objective
changes. Investigate a data-coverage bottleneck before increasing model size.

Fresh panel seed 93131, four instances per fixed operation copy/reve, length 2,
distinct words, 32 autonomous queries, context learning off, greedy predictive
coding. Demo counts 4/16/64/256 with pass counts 128/32/8/2 respectively: exactly
512 demonstration presentations per cell. These are fresh word panels, not new
construction seeds. All 8 cells are reported; changing demo counts also changes
query draws, so do not treat corresponding queries as paired observations.
Maximum 288 distinct words stays within the environment's 338-word bound.

Primary: per-instance complete answers. Mechanism lead: 256-demo exact >=50%
in every instance and >=25 points above 4-demo exact in every instance. Report
content and END. If it passes, freeze the contract and test correct, absent and
misleading demonstrations on a fresh panel, plus opposite scoring to verify
which operation was induced. Only this subsequent causal test can establish
acquisition. If it fails, stop coverage scaling; no extra dose/parameter sweep.

Budget: eight evaluations plus matching plans, <=20 seconds and 250 million
charged synapse operations. One Rayon worker, one process, release CLI only.

## Results and decision

Completed in 10.137 s, charging 205,696,168 synapse operations. Every
cell has four independent lifetimes and 32 queries per lifetime. The same
frozen, symmetric-at-birth readout is used throughout; no search or weight tuning.

| Distinct demos | Passes | Copy exact | Reverse exact |
|---:|---:|---:|---:|
| 4 | 128 | 0/128 | 0/128 |
| 16 | 32 | 0/128 | 0/128 |
| 64 | 8 | 16/128 (12.50%) | 19/128 (14.84%) |
| 256 | 2 | 110/128 (85.94%) | 88/128 (68.75%) |

The 256-demo arm passes the lead gate in every lifetime: copy 25/30/27/28
complete out of 32; reverse 21/25/18/24. This shows a strong data-coverage effect
at equal demonstration presentations. It does not establish why coverage helps:
alphabet coverage, pair diversity and reduced repeated-stream overfitting covary.
Changing the demo count changes query draws. Proceed to the preregistered causal
randomized-binding audit before claiming acquired operation choice.

Artifacts: `artifacts/research/runs/completed/2026-09-09-demonstration-coverage-curve/`.
Commands retain their original active paths; relocate those prefixes to replay.
