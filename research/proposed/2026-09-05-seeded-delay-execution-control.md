# 2026-09-05: accessible temporal state as an execution control

Status: preregistered control using an existing generic founder option.

## Rationale

Neuron-level plasticity mutation failed its benefit gate. Traces of the default
length-2-trained genomes show weak first retrieval, weak continuation, and
termination failures even after correct content. The strongest genome emitted
both repeated letters correctly on 18 queries and then repeated the letter at
END in every case. Hidden logits still changed, so a fully memoryless circuit
has not been established.

The existing `input_delay_line_depth` initializer can make recent observations
explicitly available. A depth of 3 supplies the current observation plus its two
predecessors to generic plastic readout edges. At the first answer step, those
lags span the two-letter input and its delimiter. The researcher chooses this
bounded memory span; the environment still installs no symbol mapping, position
selector, answer decoder, or operation circuit. This is an attainable-execution
control, not a demonstration that evolution discovered temporal representation.

## Contract and limits

Three p128/g100 searches, seeds 7, 27, 47, matching the context-enabled arms of
`2026-09-04-context-trained-copy`: fixed copy, length 2, distinct words, demos 4,
queries 8, learning passes 8, PC, autonomous, context learning on, four evolved
feedback channels, ti16/di32/si128, audit25/workers14, canonical configuration.
Only `--param input_delay_line_depth=3` changes. Neuron-level mutation remains
false; no parameter combinations or new source changes. Pin schema 13 binary.

The delay initializer adds 84 nodes at founding and changes RNG use for readout
initialization. Founder genotypes and generation-0 scores need not match the
minimal controls. This is a whole-initializer comparison, not a capacity-matched
causal estimate of temporal depth. Record synapse operations, elapsed time, and
realized graph size; do not equate equal generations with equal compute.

Before full runs, inspect plans, run p8/g3 with workers 1 and 4, require semantic
equality excluding worker count and timing, and verify the founder has three
28-sensor banks and 56 previous-tick copy edges. Use a p8/g1 saved founder
population for this wiring check. Budget at most 15 minutes for all three full
searches; if the first run projects beyond the budget, stop and retain it as a
cost diagnostic without silently changing population, generations, or depth.

## Fresh audit and decision

Fresh CLI seed 90751, si128, paired minimal-control and delay-genome evaluations.
For each delay genome also audit absent demonstrations, context learning off,
and a frozen genetic lesion disabling every outgoing edge from the original
seeded delayed banks (banks 1 and 2; current-observation bank 0 stays). Verify
that only those enabled flags changed and record affected edge counts. This
lesion tests dependence on access to the seeded delay banks; other evolved
memory mechanisms remain possible. Audit length 3 transfer without evolution.
Six audits per seed, per-instance metrics. No confirmation seed 90421.

Execution floor: at least 80% exact in every seed on run-sealed and fresh panels.
Initializer benefit: all fresh paired exact gains positive, mean at least 10
percentage points. A memory-access claim additionally requires at least a
10-point exact loss under the bank lesion in every genome. Report 95% paired
whole-instance bootstrap intervals, content and END separately, and all seeds.
No-demo success remains inherited fixed-copy execution, not S1 acquisition.
If a useful mechanism emerges, next require causality and transfer before
returning to randomized operation bindings. A negative result does not prove
that more memory or this substrate is intrinsically insufficient.
