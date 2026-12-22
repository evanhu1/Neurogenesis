# Passage ceiling and symbolic execution screen

Status: completed.

The routing study's null temporal lesions suggest that teacher-forced passage
accuracy may mostly reflect a learned table of adjacent-token transitions.
First recover the two inspected routing passages with actual CLI agent traces,
using reference construction seed 7 at panel 93101. Compute an oracle ceiling
for deterministic predictors keyed by the previous 1, 2, or 3 observed tokens.
The oracle may use the entire training passage, which the learner also receives;
it is a representational bound, not another trained neural controller. Report
content separately from all tokens, and ambiguity positions separately. No
additional confirmation claim on this already inspected panel.

Then screen unchanged reference, hidden-off and direct genomes (seeds 7/27/47)
on fixed copy and reverse separately: fresh panel 93111, two instances, four
distinct demonstrations, four distinct queries, length 2, eight learning passes,
autonomous answers, greedy actions, predictive coding, query-context learning on.
The three constructions share the same instances. Report content, END, and
complete answers. This is a failure-localization screen, not a test of randomized
binding acquisition. Proceed to a fresh, larger causal demonstration audit only
if all constructions of an arm exceed 25% complete answers. Never promote a
single favorable seed. If execution fails, inspect one actual trace per operation
before changing the architecture; no extra search or dose sweep in this study.

Budget: two passage trace evaluations, 18 symbolic cells and at most two failure
traces; <=20 seconds CLI time, <=180 million charged synapse operations, one
Rayon worker and one process. All simulation runs through the existing CLI.
Preserve genomes, commands, exact counters and source hashes. No Rust changes.

## Results and decision

Completed in 1.735 s with 44,223,887 charged synapse operations.
The two routing passages permit 17/24 and 19/24 content predictions from a
per-passage deterministic current-token table, respectively (75% aggregate).
Reference seed 7 obtains 16/24 and 18/24 (70.83%). Two-token context ceilings
are 23/24 and 24/24; three-token contexts separate every target. These are
independently optimized content ceilings; a content-optimal table need not also
predict END. Being below a ceiling does not prove the actual network is memoryless.

All 18 symbolic cells produce zero complete answers on 8 queries each; content
is 0 or 1 correct letter out of 16 per cell. The same queries recur across
constructions and arms; do not count them as 144 independent query samples.
Actual failure traces show recurrent fallback answers unrelated to the requested
letters, with no probe-answer teaching. The proposed execution lead fails.

Decision: a passage-learning benefit has not transferred to operation execution.
Use the existing generic history control to separate accessible state from
learning and demonstration coverage. Do not infer a biological circuit advantage.

Artifacts: `artifacts/research/runs/completed/2026-09-09-cognitive-execution-screen/`.
Commands retain their original active paths; relocate those prefixes to replay.
