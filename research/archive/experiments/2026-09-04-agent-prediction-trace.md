# 2026-09-04: trace actual predictions during input-time learning

Status: completed; trace instrumentation validated and partial-copy behavior localized.

## Question

Generic frozen parameter perturbations failed to improve copying across all six
genomes. We need the actual prediction sequence and output probabilities to
locate failed storage, retrieval, or termination decisions.

## Instrumentation contract

Add ecology TASK evaluate RESULT --trace-instance N: repeat one specified sealed
instance's first rollout and return ordered learning/probe observations, actions,
logits/probabilities, evaluator expected_action, naturally supplied teaching_target,
whether learning ran, and trial boundaries. Use the same generic adapter execution
path. A compile-time disabled trace must leave normal evolution/evaluation arithmetic
unchanged and add no trace allocation in the hot path. The task sees no brain state.
This is audit-only; reject the option in evolutionary runs. No new learning rule,
target exposure, search objective, or result-schema change is required.

Compare the preceding binary with trace-disabled symbolic and next-token p8/g3
runs. Require worker1/4 equality, traced/untraced aggregate audit equality, trace
integer counts agreeing with the selected instance, and zero learning on scored
probe answers. Run existing workspace tests/lint; add no test cases.

## Scientific reads

Freeze the same six original one-character genomes. On seed90471, queries1,
si128, correct demos4/lp8, PC, autonomous, context learning on, trace one instance
for each letter in the nominated default-relay seed27 genome; use the first
occurrence of each letter from the prior raw panel traces. For each other genome,
trace the alphabetically first copied and failed character. If a chosen index
exceeds128, raise only the audit panel count to cover it. No further evolution.
Inspect logits and prediction sequence; do not claim a neural cause solely from
correlation or perturb additional genomes without recording the next contract.
Maximum36 frozen traced audits, five minutes after build, plus integrity smokes.
No confirmation seed90421.

## Validation and findings

Both tasks' old/new trace-disabled p8/g3 results match exactly apart from timing
and workers, and workers1/4 agree. A traced audit's aggregate/per-instance results
match the untraced audit. All36 traced instances have consistent tick/scored/
learning counts, normalized probabilities, and zero learning on scored answers.
The trace allocates only for its requested instance; normal execution instantiates
a compile-time false capture branch. All24 existing tests and clippy pass.
No tests were added. A second release build included the single-instance
allocation optimization; the persisted binary is that final revision.

The nominated default-relay seed27 genome predicts the requested letter correctly
for9 of26 character traces. For the17 failures,15 produce `b`, one produces `end`,
and one produces `h`. All26 emit END at the final answer position. Its requested
letter logit rises between the input-prefix prediction and answer retrieval in
all26 traces; most increases are around0.2–0.3. Yet failed targets remain below a
competitor by0.43–2.90 raw logit units. These are different time steps with changing
hidden state, so the logit difference is not an isolated synaptic-update effect.
The separately paired prefix-learning lesion establishes that input learning is
load-bearing; traces explain the observed competition without proving every edge's
causal contribution.

For example, query `a` raises its target logit from1.251 to1.510 and beats the
runner-up by0.079. Query `e` raises its target from0.746 to1.001 but loses to `b`
by0.428. Query `p` remains2.899 below `b`. The failure is at the content choice;
termination succeeds for all these nominated first-query examples. Other genomes
still have termination errors, as the full-panel results document.

## Decision

A matched100→400-generation calibration will test whether continued selection
broadens execution before any new representation. The existing mechanism already
stores a partial alphabet; prior frozen generic parameter changes did not solve
coordinated behavior. No task-owned memory or new plasticity rule was introduced.

Artifacts: completed/2026-09-04-agent-prediction-trace/, before/after binary hashes,
source patch/head, build/tests/lint, six deterministic smokes,36 traced audits and
one untraced equality control, integrity.json, summary.json and answer-margins.json.
No confirmation seed90421 inspected.
