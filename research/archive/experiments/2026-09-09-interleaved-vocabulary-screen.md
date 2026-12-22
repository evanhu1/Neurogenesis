# Interleaved vocabulary protocol and minimal nonlinear readout screen

Status: completed; original preregistration retained below.

Single-operation lifetimes do not establish a learned vocabulary. Add an opt-in
environment contract interleaving copy/reverse within one lifetime, with one
randomly swapped name binding. Generate all distinct words and all name choices
before controls. First two demos cover both names and are non-palindromic;
remaining demo/query names are independent random draws. Misleading demos swap
both meanings, opposite scoring swaps only evaluator targets. Dynamics still
reset at each query, so a previous query cannot reveal the next operation.
No new learner-facing phase, answer, representation or task-specific genome field.

Validate through environment traces that both names occur, each has a stable
meaning, names/words stay paired across correct/none/misleading/opposite, all
queries are excluded from demos, and demo-prefix keeps query draws fixed. Default
false must exactly replay the prior single-operation learner. Existing Rust tests
must pass; no new unit tests. Persist protocol diagnostics separately.

The four-bank readout cannot retain the name at answer time. Use six generic
delay banks with (a) direct adaptive readout and (b) 64 adaptive tanh readout
neurons receiving all 168 history features, projecting to 28 adaptive actions.
The nonlinear arm has 16 independent random sign feedback channels, four hidden
neurons per channel, feedback weights +/- .25, all other hidden receptors zero.
Hidden/input and output weights independently uniform +/- .05, bounded at birth;
eta .01, maximum delta .01, eligibility retention zero, tau .1. No operator-specific
weights, forward-weight transport, BPTT or feature installation by the task.
Construction seeds 7/27/47. This is a generic local-learning control, not actual
connectome wiring. The direct control uses the same eta/delta and six-bank basis.

Fresh panel 93201, four independent lifetimes, 256 distinct demos twice,
32 withheld two-letter autonomous queries, both names, scrambled bindings,
query learning off, greedy PC. Four evaluations (one direct and three nonlinear
constructions). Lead requires >=50% exact in every lifetime for all constructions;
otherwise report failures without selecting the best seed. Only after a lead
would fresh correct/absent/misleading/name lesions support vocabulary acquisition.

Budget: four frozen cells plus one old-contract replay, <=30 seconds and
800 million charged synapse operations; one worker/process. Protocol traces
<=3 seconds. Compilation/tests use two jobs and are reported separately.

Implementation clarification before evaluation: the runtime supports 16 feedback
channels; use that existing limit with four hidden neurons per channel. The
initial 32-channel draft was corrected before genome construction or runs.
The work ceiling was conservatively revised from 600 to 800 million before
evaluation to account for the dense nonlinear readout; the cell count and
30-second wall budget are unchanged.


## Results and decision

Each lifetime has 32 autonomous queries; learning is disabled throughout probes.

| Arm | Complete answers | Correct letters | Correct END | Complete by lifetime |
|---|---:|---:|---:|---|
| direct | 4/128 (3.12%) | 30/256 | 120/128 | 1,1,0,2 |
| nonlinear-27 | 1/128 (0.78%) | 7/256 | 128/128 | 0,0,0,1 |
| nonlinear-47 | 0/128 (0.00%) | 19/256 | 128/128 | 0,0,0,0 |
| nonlinear-7 | 1/128 (0.78%) | 10/256 | 128/128 | 0,0,0,1 |

Every arm fails the >=50%-in-every-lifetime gate. No vocabulary acquisition
claim or selected-construction follow-up is supported. Protocol checks establish
stable bindings, both names in the initial demonstrations, paired words/names
across controls, disjoint demo/query source words, paired prefixes, and exact
replay of the earlier single-operation learner. Existing Rust tests passed.

Interpretation is limited: 256 demos are shared between two operations, yielding
roughly half the per-operation exposure of the successful single-operation
contract. The exact nonlinear learners and the direct learner's smaller step
size lack matched single-operation positive controls. Their failures cannot be
attributed uniquely to binding, nonlinear capacity, or local credit assignment.
The analytical additive-context obstruction applies to separable readouts, not
to the nonlinear family. Do not increase construction count or select seed27.

Original batch accounting: 16.955 seconds and 554,998,968 charged synapse operations, including recorded plans and replays. Environment-only protocol audits and compilation are separate. Each CLI process uses one worker.

Artifacts: `artifacts/research/runs/completed/2026-09-09-interleaved-vocabulary-screen/`.
Commands preserve their original active paths; relocate that prefix to replay.
