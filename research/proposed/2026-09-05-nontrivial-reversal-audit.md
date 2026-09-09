# 2026-09-05: do apparent reversals extend beyond repeated letters?

Status: preregistered frozen trace audit of five completed reversal genomes.

## Question

The history-span comparison is budget-limited. Its strongest completed genome
scores 3.71% fresh exact reversal, close to the 1/26 frequency of repeated-letter
words under independent uniform letter draws (distinct-word sampling changes
joint draws, not each word's symmetry). Copying a repeated word also reverses
it. Classify actual autonomous outputs before treating this as a second primitive.

## Contract

All five completed selected genomes: depth 3 seeds 7/27/47 and depth 4 seeds
7/27. Do not use or impute the truncated depth-4 seed-47 run. Fixed reve, length 2,
distinct words, demos4/queries8/lp8, PC/autonomous/context learning, default evolved
hidden feedback. Pin schema 14, no source or genotype changes, no new evolution.

For each genome trace 128 independent one-instance panels at CLI seeds 91200
through 91327, `--sealed-instances 1 --per-instance true --trace-instance 0`.
This gives 1,024 queries per genome. All genomes must receive identical words.
At most 640 CLI evaluations and three minutes. Preserve compressed traces,
commands, per-instance and per-query rows. No confirmation seed 90421.

## Analysis and decision

Recover the input word by reversing the scored target characters (the task is
fixed reversal). Score the actual three-token answer against reverse+END and
copy+END. Also classify repeats of the first or last input letter. Distinct-letter
words make these four patterns distinguishable; report repeated-letter counts
separately. Check aggregate exact counts against traced outcomes and verify no
scored target teaches. Report first/second/END and conditional completion.

Compute paired exact-reversal differences for deep versus shallow genomes over
distinct-letter queries in the two completed seed pairs. Bootstrap whole panels,
10,000 resamples with RNG 912051, using pooled counts in each resample. Report
counts even if no event occurs. No operation-induction claim follows from this.

If a genome's complete reversals are confined to repeated words, describe that
as degenerate success and do not use its aggregate rate as evidence of nontrivial
reversal. A few nontrivial successes remain a weak capability unless they generalize
broadly; the prior 80% floor is not replaced by a lower post-hoc success gate.
