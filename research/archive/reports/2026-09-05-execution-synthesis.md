# Execution evidence after the measurement reset

Date: 2026-09-05. This synthesis follows the revised research brief; individual
contracts, numerical gates, and full results remain in the linked records.

The project now has one reliable fixed-length copying lineage, measured with
autonomous answers and reproduced on independent inputs. It does not yet have
evidence that a brain acquires flexible operation meanings from demonstrations.
This is progress on an execution prerequisite, with a clear remaining gap.

![Execution evidence](../../../artifacts/research/runs/diagnostics/2026-09-05-execution-synthesis/execution-synthesis.png)

## What changed in our confidence

The [measurement foundation](../experiments/2026-09-04-measurement-foundation.md)
removed prefix scoring and correct-answer feedback from the primary symbolic
metric. Historical champions largely failed under the corrected protocol. This
makes the current negative results interpretable and the new positive result
substantially more useful than a higher historical aggregate prediction score.

More evolution improved [one-letter copying](../experiments/2026-09-04-copy-search-depth.md),
but [two-letter copying](../experiments/2026-09-04-two-letter-search-depth.md)
remained weak after 400 generations. Alternative hidden feedback and coordinated
plasticity mutations did not provide a replicated improvement. Updates in hidden
synapses were not sufficient evidence of a useful hidden-learning mechanism.

The [existing generic delay initializer](../experiments/2026-09-05-seeded-delay-execution-control.md)
made recent inputs accessible at founding. One of three searches reached 85.84%
fresh exact two-letter copying; the other two stayed below 1%. The larger graphs
used 6.5–11.6 times the controls' synapse operations. All preregistered all-seed
gates failed. This is a useful lineage and an attainable-execution control, not
proof that the initializer is a reliable default or that evolution discovered
its temporal representation.

## What the successful lineage does

The [frozen mechanism audit](../experiments/2026-09-05-delay-demonstration-mechanism.md)
replicates about 85% exact copying on two independent panel constructions. It
completes 30/35 repeated-letter queries, overcoming the repeated-letter failures
of earlier genomes. Disabling access to its seeded delay banks nearly erases
complete answers; disabling query-context learning also erases them. Hidden
plasticity lesions do not reduce copying. The evidence supports useful temporal
access plus output adaptation under the existing local prediction-error rule.

Demonstrations matter, but their effect must be described precisely. Without
them the genome still copies about 96% of letters and never terminates correctly.
Reverse demonstrations reduce copying but elicit zero correct reversals on 989
distinct-letter queries. Demonstrations therefore influence execution state and
termination without establishing acquisition of the demonstrated transformation.
Length transfer is weak: about 30%, 86%, 13%, and 1.5% exact at lengths 1–4.

## Where to take the project

The subsequent comparison is [fixed reversal with different history spans]
(../experiments/2026-09-05-reversal-history-span.md). It tests a second primitive
under the same learning rule before attributing randomized-binding failure to
naming. If a second operation becomes executable, frozen wrong-demo controls
must show that behavior follows the demonstrated transformation before promoting
an acquisition mechanism. Replication across query panels must remain distinct
from replication across independent evolutionary searches.

Further budget doubling, broad learning-rate sweeps, and hidden-update counts
alone are poor next steps. Compact encodings and larger connectomes remain part
of the north star, but their benefit should be judged against a demonstrated
mechanism and explicit compute costs. Accessible-memory controls are diagnostic;
the eventual architecture must still support discovery and scaling.

Static copying and reversal are calibration. The long-term mechanism remains a
selected co-evolving environment, with compute-matched static/random controls
and retention of earlier challenges. No current result establishes that ratchet,
composition, flexible operation binding, or English understanding. The revised
sequence of milestones in [BRIEF.md](../../BRIEF.md) remains appropriate.
