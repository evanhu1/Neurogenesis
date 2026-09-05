# 2026-09-04: mechanism of partial one-character copying

Status: completed; input-time plasticity supports a fixed partial alphabet.

## Question

One-character copying reaches 12.5–34.5% fresh exact answers and is unaffected by
removing demonstrations. Increasing relay mutation probability does not reliably
help. Does partial execution depend on input-time plasticity, and is success
spread across the alphabet or restricted to a few reliably copied characters?

## Contract

Use all six selected genomes from the one-character study without evolution.
Keep its task, dose, and natural prefix-learning policy except for stated lesions.
On the already inspected seed 90441, si128, eight queries, correct demos, evaluate
context-learning off and internal-plasticity lesion separately. Use prior intact
results as paired controls. The hidden lesion removes both receptor families;
context-off disables all query-prefix updates while preserving demo learning.

For character coverage, use seed 90471, si1024, one query per instance, correct
demos, context learning on. Trace those same raw environment instances to recover
the queried character, then group per-instance answer-letter and exact rates by
character. One-query lifetimes differ from the parent study: they specifically
measure the first query, before interference or learning from earlier queries.
Compare a separate same-genome query8 audit on seed90471, si1024 to quantify that
contract difference before attributing a pattern to character coverage.
No confirmation seed90421, genome edits, task-owned representations, or code change.

## Analysis and budget

Report all seeds and both relay arms, whole-instance paired lesion differences,
update counts, and per-character sample sizes/rates. Describe coverage as an
exploratory mechanism result, not a new competence gate. A character with >=80%
observed content accuracy is a descriptive category, not a confidence claim.
Persist commands, source/binary hashes, traces and raw metrics. Maximum24 frozen
audits plus1024 environment traces, three minutes of CLI work; no evolutionary
search. Choose the next intervention from this result rather than expanding the
relay budget on its failed primary gate.

## Results

All 24 frozen audits and 1024 environment traces completed within budget. Every
character had 25–52 first-query examples. Within each genome, character content
accuracy was exactly 0% or 100% in this panel; there were no intermediate letters.
These finite sample results do not establish population-perfect accuracy.

| Relay | Seed | Copied characters | Intact exact (seed90441) | Context-off exact | Hidden-plasticity lesion exact | First-query exact (seed90471) | Query8 exact (seed90471) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0.05 | 7 | dloqtuwx | 26.758% | 0.000% | 26.758% | 28.516% | 26.941% |
| 0.05 | 27 | abcdghoux | 34.473% | 1.562% | 34.473% | 37.988% | 34.570% |
| 0.05 | 47 | fios | 12.500% | 3.320% | 12.500% | 9.961% | 11.450% |
| 0.4 | 7 | dlopqtuw | 30.957% | 0.000% | 30.957% | 33.594% | 30.737% |
| 0.4 | 27 | abcdghou | 29.785% | 1.270% | 29.785% | 33.789% | 30.701% |
| 0.4 | 47 | bcmny | 18.848% | 0.000% | 18.848% | 19.434% | 19.324% |

Input-time learning is load-bearing in every genome. Internal-plasticity lesions
zero hidden updates but change no scored outputs. This does not show inherited
hidden dynamics are irrelevant; output plasticity and fixed internal dynamics
remain intact. Correct/no-demo scores from the parent study are identical.
First-query versus eight-query differences are small relative to the overall
shortfall, and some reflect query-character sampling differences.

A subsequent read-only wiring audit rejects a missing-edge explanation: every
genome has all 26 space-sensor-to-letter-output edges enabled. The CLI plans use
initial_connection_fraction=1.0, also for symbolic tasks; help/docs had described
this preset incompletely. No default was changed. Exact wiring summaries are
saved. Partial coverage therefore is a behavioral limitation despite available
connections; inherited weights, local update strength and retention are candidate
mechanisms, not established causes. Run a bounded generic parameter-sensitivity
screen before changing structure or launching more evolution.

Artifacts: completed/2026-09-04-one-character-mechanism/, pinned source/binary,
all original genomes, raw traces/audits, per-character sample counts and scores,
summary.json and wiring-summary.json. No confirmation seed90421 inspected.
