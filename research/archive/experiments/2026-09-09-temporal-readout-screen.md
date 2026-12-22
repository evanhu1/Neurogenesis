# Separating temporal access, demonstration coverage and readout learning

Status: completed.

The motif's first symbolic answers were effectively independent of the new
input. Before attributing this to a missing biological recurrent mechanism,
test a generic history control with known ideal representational sufficiency.
It contains four 28-symbol delay banks (current observation and three lags),
each connected identically to all 28 actions through initially equal, plastic
weights. Delay copies are fixed; no operation-specific decoder or symbol-specific
weight is installed. No hidden learning, evolution or Python brain simulation.
This uses the same delay mechanism already present in the generic search.

Fresh panel 93121, two instances per fixed operation (copy/reve), distinct
two-letter words, 32 autonomous queries, greedy actions and predictive coding.
Learning rate .1, retention zero, maximum update .1, fixed copy nodes at minimum
tau; other plasticity parameters canonical. Probe-context learning off to isolate
what demonstrations acquired. This is calibration, not a fly wiring model.

Four arms: 64 demonstrations repeated eight times; four demonstrations repeated
128 times (same 512 demonstration presentations); 64 demonstrations/eight passes
with learning rate zero; 64 demonstrations/eight passes with only three banks.
The two exposure arms differ in input coverage and distribution, not nominal
training duration. Distinct queries are excluded from each arm's demonstrations;
changing demo count changes sampled queries, so the coverage contrast is a panel
comparison rather than a paired-query causal effect. The three-bank and disabled
controls retain paired words. Report all cells, content/END/complete answers.

A follow-up lead requires >=50% exact in both instances of an operation and
>=25 percentage points above disabled learning. A memory claim additionally
requires a >=10-point loss from removing the fourth bank for reversal. If a lead
appears, preregister confirmation with correct/absent/misleading demonstrations
on fresh panels before claiming acquisition. Otherwise diagnose the actual
training/answer trace before attempting more complex reservoirs.

Budget: eight frozen evaluations and up to two traces; <=20 seconds and
250 million charged synapse operations, one Rayon worker. All evaluation uses
the unchanged CLI. Exact runtime work counters are retained.

## Results and decision

Completed in 5.552 s, charging 104,030,508 synapse operations.

| Operation | 64 demos, four banks | 4 demos, four banks | Learning off | 64 demos, three banks |
|---|---:|---:|---:|---:|
| Copy exact | 11/64 (17.19%) | 0/64 | 0/64 | 19/64 (29.69%) |
| Reverse exact | 12/64 (18.75%) | 0/64 | 0/64 | 1/64 (1.56%) |
| Copy content | 73/128 | 18/128 | 7/128 | 82/128 |
| Reverse content | 62/128 | 18/128 | 7/128 | 44/128 |

Neither operation meets the 50% lead gate. The actual reversal trace includes
complete answers for non-palindromic inputs, ruling out an exclusively repeated-
letter explanation for this pilot. Increased coverage merits one fixed-compute
curve, not architecture scaling. The three-bank result is consistent with the
prior ideal-history collision analysis but does not by itself establish that
information was perfectly preserved by the floating-point four-bank runtime.

Artifacts: `artifacts/research/runs/completed/2026-09-09-temporal-readout-screen/`.
Commands retain their original active paths; relocate those prefixes to replay.
