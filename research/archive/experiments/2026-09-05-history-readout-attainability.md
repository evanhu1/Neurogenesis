# 2026-09-05: analytical attainability of copying and reversal from history

Status: completed; both ideal-history readout witnesses pass.

## Question and scope

The history-span searches can fail because recent observations omit information,
or because evolution/local learning fails to use information that is available.
Establish a narrow representational witness for fixed two-letter tasks. This
analysis neither trains a brain nor supplies a decoder to an organism. The
researcher-designed readout is an analytical baseline and must never be counted
as evolved competence or injected into the experiment.

## Contract

Use the pinned schema-14 CLI environment trace in teacher-forced diagnostic mode
for fixed copy and reve, length 2, distinct words, demos 4, queries 8, one pass.
Raw panel seed 91100, instance indices from 0 upward, at most 2,048 instances per
operation and three minutes total. Stop collecting an operation once all 676
possible two-letter query inputs have appeared. Preserve CLI argv and compressed
trace output. Never call brain/genome construction code or modify a genome.

Teacher-forced observations describe the trajectory of a correct autonomous
answer. They are permissible for an expressivity witness only: if the candidate
readout emits the expected next symbol at every scored step, its own previous
outputs reproduce that observation trajectory by induction. This is not the
primary research scoring protocol, which remains autonomous for organisms.

Maintain history h0=current observation, h1=previous observation, and so on,
reset at query boundaries. Evaluate these explicitly designed, fixed readouts
on each recorded query, without using the target in the readout calculation:

- Copy: a letter receives score 1 when h2 is that letter; END receives score 1
  when h2 is space. Other scores are zero.
- Reverse: a letter receives score `(1[h1=letter] + 1[h3=letter]) / 3`; END
  receives score `1[h2=space]`. Other scores are zero.

These weights lie in [0,1]. They operate on ideal discrete history banks; they
do not validate exact floating-point expression, runtime learning stability,
search probability, or any arbitrary-length program. Record the minimum winning
margin and all mismatches, with separate repeated-letter counts.

For reversal, group second-answer states by their three-bank tuple (h0,h1,h2).
If identical tuples require different first source letters, no deterministic
readout of only those tuples can solve every case. Additional hidden dynamics
and plastic weights are expressly outside that impossibility statement.

## Decision

A witness passes only with complete coverage of all 676 input words and zero
scored mismatches, including END. If four-bank reversal passes but evolutionary
reversal fails, the tested shortfall is not explained by absence of the needed
information from those ideal banks alone. Investigate readout discovery and
interference before expanding temporal capacity again. This proof does not
justify a hand-wired task representation or decoder in the actual learner.

## Results

Each operation reaches complete coverage after 548 instances: 4,384 queries,
including 172 repeated-letter queries. Every one of the 676 two-letter source
words appears. Copying and reversal each have zero mismatches over 13,152 scored
positions, including END. The minimum winning margins are 1 and 1/3 respectively.
No organism genome, runtime state, or search trajectory is changed.

| Operation | Ideal banks used | Covered inputs | Scored errors | Minimum margin |
|---|---:|---:|---:|---:|
| Copy | 3 | 676 / 676 | 0 / 13,152 | 1 |
| Reverse | 4 | 676 / 676 | 0 / 13,152 | 1/3 |

All 26 three-bank second-answer reversal states have all 26 possible required
outputs in the trace corpus. For input `xy`, the state at that answer is
`(y, space, y)`, regardless of x; the fourth history value supplies x. This is
an information collision for a deterministic readout of those three values.
It is not an impossibility result for the actual three-bank brain, whose other
dynamics and plastic weights may carry additional information.

The witness does not score prefix predictions. In particular, a fixed readout
may make wrong predictions on naturally emitted prefixes even while giving
perfect scored answers. The actual prediction-error learner continues updating
on those prefixes, so interference with an otherwise adequate answer readout
remains a separate mechanism question. Nor does the ideal-history witness
validate the floating-point implementation of delay banks or learning stability.

## Decision

The four-bank fixed-reversal comparison has an explicit ideal representational
witness. If its searches fail, do not infer that a further bank is necessary
from low accuracy alone. Investigate discovery of useful readout structure and
interference under the local learning rule. No analytical decoder is adopted,
seeded into a genome, or counted toward the north-star milestones.

Artifacts: `artifacts/research/runs/completed/2026-09-05-history-readout-attainability/`:
1,096 compressed CLI environment traces and argv records, full-coverage and
margin counts, collision groups, source/binary identity, and `summary.json`.
