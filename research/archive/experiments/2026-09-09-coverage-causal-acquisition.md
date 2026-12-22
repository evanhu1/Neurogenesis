# Causal acquisition after broad demonstration coverage

Status: completed.

The fixed four-bank learner crossed the coverage lead gate on all four fresh
instances: copy 78–94% complete, reverse 56–78%, with 256 distinct demonstrations
shown twice. Four demonstrations shown 128 times gave zero complete answers.
The genome has no operator-specific weights or evolutionary training. Now test
whether demonstrations actually determine which operation it executes.

Use exactly the same frozen four-bank genome, 256 demonstrations, two passes,
32 distinct two-letter autonomous queries, context learning off, greedy PC.
Fresh panel 93141 with eight independent instances, both operation names and
randomized copy/reverse bindings (`--ops copy,reve --bindings scrambled`).
Four arms: correct demonstrations; absent demonstrations; misleading
demonstrations scored on the bound operation; the identical misleading learner
stream scored on the opposite operation. The last two must have identical
observations/actions in captured first-instance traces. No probe answer teaches.

Primary gate: correct exact >=50% in all eight instances, exceeds absent by
>=25 points in every instance, and misleading opposite exact exceeds misleading
bound exact by >=25 points in every instance. Report numerator/denominator,
content and END, operation-independent aggregate, per-instance rates and exact
paired trace equality. Trace instance 0 in every arm and repeat the correct
evaluation once to check deterministic metrics and actual actions.

Passing is causal acquisition under this generous, length-2, single-operation-
per-lifetime contract. It does not meet S1's transfer-length gate, demonstrate
two operations in one lifetime, or establish a connectome advantage. A separate
length and architecture control follows only after examining the causal result.

Budget: four cells plus one deterministic repeat, matching plan, <=25 seconds
and 300 million charged synapse operations, one Rayon worker/process.

## Results and decision

Completed in 10.972 s, charging 227,803,696 synapse operations, including
a deterministic repeat and all diagnostic re-evaluations. Eight independent
lifetimes share the same genome; each has 32 queries excluded from its demos.

| Demonstrations | Scored operation | Complete queries |
|---|---|---:|
| Correct | Bound | 211/256 (82.42%) |
| Absent | Bound | 0/256 |
| Misleading | Bound | 8/256 (3.12%) |
| Misleading | Opposite, as demonstrated | 205/256 (80.08%) |

All eight lifetimes pass the registered gate. Correct rates range from 68.75%
to 100%. Misleading-opposite rates range from 65.63% to 87.50%. Correct evaluation
is bit-identical on replay. The two misleading first-instance traces have
identical learner-visible observations, actions, logits, probabilities and
teaching targets. Scoring alone changes. Every probe tick has learning disabled.

This is causal acquisition of which length-2 operation to perform from broad
in-stream demonstrations, followed by autonomous execution on withheld words.
It is a generic engineered history basis with locally learned readout, not an
evolved genome, imported fly connectome, or a trained operation-specific decoder.
Random names are supported, but each lifetime contains only one operation: the
learner need not infer or use a vocabulary binding. S1 remains incomplete until
length transfer and stronger within-lifetime vocabulary controls are established.
The data-rich result does not retroactively invalidate the earlier four-demo
failures; it identifies a different, much more generous learnable contract.

Artifacts: `artifacts/research/runs/completed/2026-09-09-coverage-causal-acquisition/`.
Commands retain their original active paths; relocate those prefixes to replay.
