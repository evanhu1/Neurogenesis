# Context-gated associative readout pilot

Status: completed; original preregistration retained below.

The generic adaptive tanh readout failed the interleaved contract. Test fixed
mixed-selectivity features that condition associations on persistent context.
This is an engineered associative circuit hypothesis motivated by context-sensitive
learning, not a connectome reconstruction or a known fly algorithm.

Retain the four-bank generic history control and its direct readout. Add eight
word-agnostic random context units: each receives all 28 current symbol ports
with independent fixed +/-1 weights, step activation, zero bias, tau 8. For every
history feature and context unit add a step neuron with two weight-1 inputs and
bias -1.5, tau .1. Its activation is a conjunction of the history feature and
context gate. All such neurons project symmetrically to all 28 outputs with
equal .001 initial weights and plastic coefficient 1. No hidden learning; eta
.01 and maximum delta .01; all other learning parameters unchanged. Construction
seed 7, fixed before examining the panel. Total 1,016 hidden neurons. The larger
feature basis is a bounded mechanism intervention after replicated single-operation
acquisition, not a search or an anatomical-neuron simulation.

Arms: persistent gates; same gates at tau .1; persistent gates with learning rate
zero. Identical graph, weights and initialization otherwise. The fast-gate arm
still has tiny residual membrane dynamics; no strict memorylessness claim.
Changing tau affects both retained context and how quickly gates switch.

Fresh panel 93211, two independent lifetimes, interleaved copy/reverse, scrambled
bindings, 256 distinct demos twice, 32 withheld two-letter autonomous queries,
query learning off, greedy PC. Lead requires >=60% exact in both lifetimes,
>=25 points above fast gates and >=25 points above disabled learning. On success,
preregister fresh-panel construction-seed replication and misleading controls.
On failure, no larger feature bank or hyperparameter sweep in this pilot.

Budget: three frozen cells plus plan, <=20 seconds and 350 million charged
synapse operations, one worker/process. All simulation uses the release CLI.


## Results and decision

Each lifetime has 32 autonomous queries; learning is disabled throughout probes.

| Arm | Complete answers | Correct letters | Correct END | Complete by lifetime |
|---|---:|---:|---:|---|
| fast | 5/64 (7.81%) | 43/128 | 61/64 | 3,2 |
| off | 0/64 (0.00%) | 4/128 | 0/64 | 0,0 |
| slow | 11/64 (17.19%) | 54/128 | 57/64 | 6,5 |

Persistent gates yield 6/32 and5/32 complete answers versus3/32 and2/32 with
fast gates, and zero with learning disabled. This modest lead fails the >=60%
competence and >=25-point improvement gates in both lifetimes. The pilot closes
without larger feature banks or hyperparameter search. Changing gate time
constants also changes switching dynamics; this is not a pure memory lesion.
As in the preceding screen, per-operation demonstration coverage and missing
matched single-operation positive controls limit mechanism attribution. These
1,016 hidden neurons are a generic engineered feature construction, not an
imported or validated fruit-fly circuit.

Original batch accounting: 16.863 seconds and 117,644,792 charged synapse operations, including recorded plans and replays. Environment-only protocol audits and compilation are separate. Each CLI process uses one worker.

Artifacts: `artifacts/research/runs/completed/2026-09-09-context-gated-readout/`.
Commands preserve their original active paths; relocate that prefix to replay.
