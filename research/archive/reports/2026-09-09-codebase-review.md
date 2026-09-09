# Whole-codebase simplification review

Date: 2026-09-09. Baseline: `5e8a602`, a checkpoint preserving all pending
research records. Git status was clean before reviewing the implementation.

The immediate objective is trustworthy autonomous execution, followed by causal
operation acquisition. Larger brains, lifetime structural plasticity, and a
capability ratchet remain hypotheses. The brief's scaling requirement contradicted
its evidence-first milestones; it now preserves scaling options without declaring
an unproved prerequisite. The reversal comparison is closed at its budget, with
one missing result; the next frozen answer audit remains proposed.

## What was removed

- Implicit `GenomeTask` policy defaults and their otherwise unused
  `temporal_credit_enabled` indirection. Every implementation must now state
  its brain-interface and learning policies explicitly.
- `PopulationOutcome`, which duplicated `ResourceLifetimeOutcome` and forced
  the generic task contract to depend on a concrete adapter type.
- `ResourceLifetimeContext`: generation and tick-budget fields were never read;
  co-evolution only needs the individual ID. The now-unused `lifetime_ticks`
  trait method is also gone. Task-defined execution bounds are unchanged.
- The flat evaluator's redundant per-genome index lists. Indexed parallel
  collection already preserves contiguous equal-size panels and merge order.
- The no-op `resolve_for_population` method, unnecessary reference-counted
  ownership around forge state, and the obsolete `make neat` command.
- Stale metric documentation describing a retired Parquet evaluation path.

The world simulator remains an explicit project requirement. The forge remains
the selected-environment mechanism to investigate. Autonomous/teacher-forced,
content/END, demonstration, and lesion controls remain necessary for causal
interpretation. No new architecture, optimizer, automation, or test is added.

## Correctness consequence: co-evolution policy mismatch

`CoEvolutionaryTask` forwarded sensor/action availability but inherited false
values for action feedback, value prediction, lifetime learning, and predictive
coding. The wrapper therefore suppressed action-feedback wiring, critic wiring
in reward-based runs, learning-parameter mutation, and predictive-coding channel
initialization/mutation. The inner evaluator still performed lifetime learning;
this was a mismatch between search policy and evaluation, not a total absence
of runtime plasticity.

Forwarding all policies to the inner adapter fixes that mismatch. Removing the
trait defaults makes a future incomplete implementation fail compilation.
Schema 15 distinguishes this corrected search contract. Earlier forge/static
comparisons remain historical observations and need remeasurement; this repair
alone establishes no co-evolutionary capability gain.

## Verification

- `cargo check --workspace`, `cargo test --workspace` (24 existing tests), and
  `make lint` pass. No new tests were written.
- Ten baseline/revised release comparisons: seeds 7 and 27 across reward-based
  next-token, predictive-coding next-token with 32 training instances, symbolic
  context learning, symbolic scrambled bindings with 16 instances x 2 rollouts,
  and teacher-forced symbolic diagnostics. Each uses population 8, generations
  3, and four workers. All persisted genomes, selection, work, integer metrics,
  and floating diagnostics match exactly after excluding wall time and schema.
- Two co-evolution worker comparisons (seeds 7/27, population 8, generations 3,
  two forges) match exactly with one versus four workers, including forge
  trajectories; only recorded worker count and timing are excluded.
- Four founder comparisons (seeds 7/27, predictive coding off/on, population 8,
  generation 1) match all 32 genomes between ordinary and repaired co-evolution.
  With four requested predictive-coding channels, old co-evolution founders have
  zero channel coefficients; repaired founders have 112 (4 x 28), exactly as
  ordinary search. Non-predictive-coding founders retain zero coefficients.
- Changed Rust files pass formatting. Global formatting still reports existing
  differences in untouched `brain/src/learning.rs`, `brain/src/lib.rs`, and
  `cli/src/ecology.rs`; these were not folded into this review.

Artifacts: `artifacts/research/runs/diagnostics/2026-09-09-codebase-review/`:
preserved baseline executable, exact plans/commands, compressed results, forge
trajectories, comparison summary, and check logs. These are bounded regression
diagnostics, not a new acquisition experiment or performance claim.
