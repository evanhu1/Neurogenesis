# 2026-09-04: locate errors in trained two-letter retrieval

Status: completed 2026-09-05; retrieval, continuation, and termination all remain weak.

## Question

The prior sequence-transfer audit used genomes trained only at length 1. That
training restriction confounded interpretation of their length-2 failures.
Inspect genomes trained at length 2, using actual-agent traces, to distinguish
first-letter retrieval, continuation after a correct first letter, and END.
This diagnostic can run independently of the neuron-mutation comparison.

## Contract

Freeze the three default-policy 400-generation two-letter selected genomes
(seeds 7, 27, 47). Copy fixed, length 2, distinct words, four demonstrations,
eight queries, eight learning passes, PC, autonomous feedback, context learning
on, default evolved hidden feedback. Do not evolve, select, or edit any genome.
Use the pinned schema-13 CLI and its existing audit trace path.

Evaluate 128 paired single-instance panels at CLI seeds 90600 through 90727,
with `--sealed-instances 1 --per-instance true --trace-instance 0`. This is 128
independently keyed panels, rather than one panel with 128 indexed instances;
report that distinction. All three genomes see the same generated words.
The traces provide all eight query answers, including content position and END.
No answer target teaches; assert this from every trace. At most 384 small CLI
evaluations, five minutes. No confirmation seed 90421, no new source or tests.

## Analysis and decision

For every genome report exact, each content position, END, second-letter
accuracy conditional on a correct first letter, and END conditional on correct
content. Stratify repeated versus distinct letters; report counts and rates.
Preserve per-instance and per-query rows. Summarize errors as early END, repeated
first output, wrong letter, or space. These descriptive groups are not causal
mechanisms. Nominate the first correct and first failed query in each stratum
for a concise trace example; no best-case selection.

Inspect whether current-token ambiguity is a plausible limitation of a learned
adjacency strategy: a repeated input requires two identical outputs followed by
END, so identical observations require different position-dependent outputs.
A non-recurrent bigram model cannot do this reliably. The actual brain has
hidden dynamics, efference copies, and plastic weights; failure alone does not
prove it lacks memory or uses that particular shortcut.

If continuation is poor even after correct first retrieval, prioritize a
mechanism that preserves sequence position over another broad learning-rate
or search-budget sweep. If first retrieval dominates instead, revisit input
encoding and interference. Neither outcome establishes S1 acquisition.

## Results

All 384 evaluations completed. Paired words match across genomes, trace exact
counts match aggregate metrics, and no scored answer or END teaches. Each genome
saw 1,024 queries: 983 distinct-letter words and 41 repeated-letter words.

| Seed | First letter | Second letter | Both letters | END | Exact | Second given correct first | END given correct content |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 9.180% | 30.371% | 2.344% | 93.652% | 1.465% | 25.532% | 62.500% |
| 27 | 6.055% | 11.230% | 0.488% | 99.219% | 0.488% | 8.065% | 100.000% |
| 47 | 41.113% | 34.082% | 17.285% | 81.445% | 8.203% | 42.043% | 47.458% |

There is no single isolated failure. First retrieval is weak in every genome,
continuation after correct retrieval is also weak, and the strongest genome
loses more than half of its correct-content answers at END. High unconditional
END accuracy conceals this failure on the cases where content is actually right.
The conditional sample is small in seeds 7 and 27 (24 and 5 correct-content
queries), so their percentages should not be generalized precisely.

All three genomes complete zero of 41 repeated-letter queries. Seeds 7 and 47
produce both repeated letters correctly on 1 and 18 queries respectively, then
emit that same letter again instead of END in every such case. Seed 27 never
produces both repeated letters correctly. The first qualifying failures are
seed 7 / panel 90665 / query 5: `vv` → `v v v`; and seed 47 / panel 90603 /
query 6: `qq` → `q q q` (query indices zero-based).

Distinct-letter correct-content queries terminate correctly on 15/23, 5/5,
and 84/159 cases. Thus the repeated-letter result is consistent with failure to
use position when the current observation repeats, but it is not the whole
execution problem. Actual outputs and logits are retained for every query. Repeated-letter
second/third-step logits are never identical in the 19 correct-content failures;
the maximum change is 0.692. This rejects an exact fixed-point description at
those steps, without showing that the changing state encodes useful position.
A learned adjacency shortcut remains a hypothesis, not an identified circuit.

## Decision

Do not treat stronger unconditional END accuracy as adequate termination, or
character accuracy as successful retrieval of a sequence. Preserve complete
answers and conditional termination in the next mechanism study. Generic
position or delay dynamics warrant an explicit attainable-execution control;
broad learning-rate sweeps and another budget doubling remain deprioritized.
The pending neuron-mutation experiment remains independently preregistered.
No claim of acquisition or co-evolutionary progress follows from this diagnostic.

Artifacts: `artifacts/research/runs/completed/2026-09-04-two-letter-retrieval-trace/`:
384 compressed actual-agent traces, commands, per-query and per-instance rows,
summary, examples, conditional termination counts, source/binary identity.
