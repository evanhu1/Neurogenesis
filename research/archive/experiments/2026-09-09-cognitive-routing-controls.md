# Matched routing and temporal-state controls

Status: completed.

Question: which components account for the small adaptive-readout learning lead?
Use the unchanged motif compiler, construction seeds 7/27/47, fresh generated
24-character passages, two instances at panel seed 93101, 16 passes, one rollout,
one Rayon worker. Freeze construction; no evolutionary search or parameter tuning.

Arms: adaptive output + grouped hidden learning (reference); hidden learning off;
one shared feedback channel (all readouts receive the original first channel);
balanced random permutation of the original readout receptor assignments (same
channel usage and parameter count); fast context (all 28 context tau=0.1);
feedback inhibition disabled; direct adaptive readout comparator. Pairing of
readouts has no independent compartment-specific wiring in this prototype, so
the permutation tests sensitivity to a random assignment, not biological grouping.
The single-channel control changes feedback dimensionality, not network size.

Primary: per-passage content differences from reference. Log END, complete
passages and exact integer work/update counters. A component lead requires a
>=10-point loss on removal in all three construction seeds. Report other
differences descriptively; do not promote an arm by selecting the best seed.
The faster-context arm retains residual dynamics and the inhibitory recurrence,
so it is not a strict memoryless control.

Budget: 21 frozen evaluations plus plan, <=15 seconds and 70 million charged
synapse operations, one process at a time. Retain all generated genomes, commands,
metrics and source identity. On budget exhaustion, mark missing cells explicitly.
Artifacts: `artifacts/research/runs/active/2026-09-09-cognitive-routing-controls/`.

Next: relate the surviving mechanism to symbolic execution on a small fixed
contract, rather than continuing passage-score optimization.

## Results and decision

The 21 cells completed in 1.574 s, charging 48,738,184 synapse operations.
Reference content was 70.83/70.83/68.75% for construction seeds 7/27/47.
The one-channel control scored 31.25/18.75/27.08%; hidden-off scored
39.58/43.75/45.83%. Both learning-signal interventions pass the stated loss gate.
Permutation scored 70.83/68.75/68.75%; fast context 68.75/70.83/68.75%;
no inhibition 70.83/70.83/68.75%. Those components show no accuracy benefit
under this tiny contract. Direct readout scored 75/70.83/75%. All arms produced
zero complete passages. Multiple feedback signals help this learner, but the
experiment does not demonstrate useful anatomical grouping or inhibition.

This surviving mechanism resembles [direct feedback alignment](https://arxiv.org/abs/1609.01596),
which uses independent fixed error feedback and adaptive forward weights.
It is not a new learning algorithm. The two passages are shared across construction
seeds, not six independent environments. Next: inspect sequence-memory demand
and actual symbolic execution before further passage optimization.

Artifacts: `artifacts/research/runs/completed/2026-09-09-cognitive-routing-controls/`.
Commands retain their original active paths; relocate those prefixes to replay.
