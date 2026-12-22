# Demonstration coverage separates sequence adaptation from symbolic execution in locally plastic controllers

Working paper, 2026-09-09. Status: reproducible project result, not a submission
or a claim of a new learning algorithm. The vocabulary, evolution, and length
generalization goals remain open.

## Abstract

We investigate whether a small locally plastic neural controller can acquire a
string transformation from naturally emitted demonstrations and autonomously
execute it on withheld words. A generic 112-neuron temporal basis with an
initially uniform adaptive readout succeeds without an operation-specific
decoder. Holding total demonstration presentations at 512 and pairing all query
words, expanding the distinct demonstration set from 4 to 256 increases complete
two-letter answers from 0/256 to 210/256 across eight fresh lifetimes. On an
independent panel, correct demonstrations yield 211/256 complete answers;
removing demonstrations yields zero. Misleading demonstrations produce 205/256
answers consistent with the demonstrated opposite operation, versus 8/256
consistent with the original binding. These controls support causal acquisition
under a data-rich, single-operation contract. Three-letter reversal, interleaved
vocabulary, and a hand-designed mushroom-body-inspired motif fail their
prespecified gates. An additive-separability argument explains why simply
retaining instruction context does not guarantee operation selection. The result
supports controlled study of temporal access, demonstration statistics, and
context-dependent readout before connectome-based scaling.

## 1. Research question and biological scope

The project's goal is evolved symbolic controllers that acquire instruction
vocabularies through local lifetime learning, then compose operations and retain
progress in a selected environment ecology. The immediate question is narrower:
can the current local rule learn autonomous execution at all, and does recovering
a fruit-fly associative circuit provide an advantageous starting architecture?

The male-CNS connectome supplies structural evidence, not a complete dynamical
controller or a learning rule. The released dataset and its anatomical scope are
described in the [Cell paper](https://doi.org/10.1016/j.cell.2026.08.015).
Our [boundary audit](../experiments/2026-09-09-mushroom-body-feasibility.md), using
[pinned author tables](https://github.com/flyconnectome/2025malecns/tree/67767d2233657983993ff6c2be48e836a935863c),
identifies 4,503 candidate cells: 4,064 Kenyon cells, 97 MBONs, 340 candidate
PAM/PPL dopaminergic neurons, and two APL cells. Four lack cross-table mappings.
The remaining cells map to 75 type groups with 2,726 internal type-level edges.
In this represented graph, 24.4% of incoming and 13.5% of outgoing contacts
cross the candidate boundary. Candidate DAN names do not verify compartment
membership, and type aggregation does not preserve individual KC wiring.

These observations argue against treating this cut as an isolated cognitive
core. The adult mushroom-body literature motivates sparse expansion, inhibition,
plastic readout and recurrent feedback as hypotheses; it does not establish that
those mechanisms implement arbitrary symbolic operations.
[Adult mushroom-body connectome](https://elifesciences.org/articles/62576).

The simulated 125-node motif is hand-designed. It does not import the anatomical
edges, infer neurotransmitter signs, or equate synapse counts with functional
weights. Its multi-channel hidden error routing resembles established direct
feedback alignment, and is not a recovered DAN learning algorithm.
[Nøkland, 2016](https://arxiv.org/abs/1609.01596).

## 2. Experimental contract

All evaluations use the existing Rust CLI, task-independent adapter and local
plasticity implementation. No evolutionary search runs in these studies. Each
lifetime starts with fresh weights from one frozen genome; the lifetime, rather
than each query, is the replication unit. Operations act on lowercase letters,
with explicit space and END symbols. Demonstration streams include instruction,
input, answer and END. The learner predicts the next naturally emitted token.
On probes it receives only the instruction and input before producing its own
answer; subsequent answer observations echo its own actions. No probe tick
updates weights. Dynamics reset at query boundaries, while acquired weights
remain available. Success requires the entire answer and correct termination.

The positive control contains four generic 28-symbol history banks, 112 hidden
neurons and 3,248 edges. The first bank receives current inputs; subsequent banks
receive previous-tick bank activity. Fixed weight-one relays use saturating-linear
activation and time constant 0.1. Every history feature projects plastically to
every action, with all output weights initially 0.001 and no action preference.
The basis contains no copy/reversal output assignment. Output adaptation uses
the existing categorical prediction error and local eligibility, with base
learning rate 0.1, eligibility retention zero, maximum per-tick delta 0.1,
temperature one and canonical juvenile learning modulation. Hidden learning is
disabled. Greedy actions determine all reported autonomous answers. See the
[genome constructor](../../scripts/temporal_readout_screen.py).

For the paired coverage study, each lifetime samples 256 distinct demonstration
source words and 32 distinct query words. Queries are excluded from the full
demo pool, including hidden demos. Prefixes of 4, 16, 64 or 256 demonstrations
are shown 128, 32, 8 or 2 times respectively. This fixes both total exposure and
query identities. The opt-in `--demo-prefix` control changes only environment
visibility after sampling. The other new opt-in control interleaves two names
within one lifetime. Default protocol replay retains identical prior metrics
and actions. Source snapshots record schema 16/17 changes.

The principal panels use seeds 93161 (paired coverage) and 93141 (causal controls),
eight lifetimes and 32 queries per lifetime. They were registered before their
outcomes were inspected. Both select one operation per lifetime and randomize
its name binding. They do **not** require vocabulary use within a lifetime.
The paired panel contains six copy and two reverse instances; the separate fixed
reversal architecture panel provides additional reversal evidence.

## 3. Results

### 3.1 Coverage beats repetition on paired queries

| Distinct demos | Passes | Complete answers | Correct letters | Correct END |
|---:|---:|---:|---:|---:|
| 4 | 128 | 0/256 (0%) | 64/512 | 233/256 |
| 16 | 32 | 1/256 (0.39%) | 183/512 | 239/256 |
| 64 | 8 | 30/256 (11.72%) | 265/512 | 237/256 |
| 256 | 2 | 210/256 (82.03%) | 463/512 | 238/256 |

Every lifetime exceeds the registered 50% competence floor at 256 demos and
improves by at least 25 percentage points over four demos. Per-lifetime complete
counts are 24,27,28,30,26,24,24,27 out of 32. The result confirms a prior
[discovery curve](../experiments/2026-09-09-demonstration-coverage-curve.md) whose
query draws changed with demo count; the [paired confirmation](../experiments/2026-09-09-paired-coverage-confirmation.md)
removes that confound. The large content gain alongside nearly unchanged END
accuracy distinguishes this effect from learning termination alone.

Posthoc environment-trace analysis shows that every 64-demo prefix already
contains all 26 letters. Moreover, 215/256 queries use letters seen in their
respective source positions. Since only 30 total queries succeed, at least 185
of those 215 position-covered queries still fail. Simple presence is insufficient;
frequency, diversity, ordering, recency and interference remain coupled.
This is an explanatory audit, not a prespecified intervention isolating one of
those mechanisms.

### 3.2 Demonstrations determine the acquired operation

| Demonstration stream | Evaluator target | Complete answers |
|---|---|---:|
| Correct | Bound operation | 211/256 (82.42%) |
| Absent | Bound operation | 0/256 |
| Misleading | Bound operation | 8/256 (3.12%) |
| Identical misleading stream | Opposite operation | 205/256 (80.08%) |

All eight lifetimes pass the registered correct-versus-absent and
misleading-opposite-versus-bound gates. Repeating the correct evaluation gives
identical results. Captured first-instance misleading traces have identical
observations, actions, logits, probabilities and teaching targets under the two
scoring rules. Scoring changes without changing the learner's stream. The
opposite-operation effect therefore goes beyond demonstration-dependent END
learning. Details: [causal acquisition](../experiments/2026-09-09-coverage-causal-acquisition.md).

![Paired coverage and causal controls](../../../artifacts/research/runs/diagnostics/2026-09-09-coverage-paper-evidence/coverage-and-causality.svg)

Figure 1. Thin lines connect the eight lifetimes within each independent panel;
thick lines show means. Queries within a lifetime share learned weights.
[PDF figure](../../../artifacts/research/runs/diagnostics/2026-09-09-coverage-paper-evidence/coverage-and-causality.pdf).

For descriptive uncertainty, 10,000 fixed-seed bootstrap resamples of whole
lifetimes give a 95% percentile interval of 77.73–86.72 percentage points for the
paired 256-versus-4 contrast, and 70.31–83.20 points for misleading opposite
versus bound scoring. These small-panel intervals are conditional on this
frozen architecture and selected experimental program. They are not evidence
across evolutionary seeds or a correction for all exploratory comparisons.

### 3.3 Architecture, length and vocabulary limits

| Experiment | Complete answers | Registered decision |
|---|---|---|
| Two-letter reversal, four-bank control | 97/128 | Reference and temporal-access gates pass |
| Same panel, three banks | 0/128 | No acquisition lead |
| Same panel, 125-node motif seeds 7/27/47 | 0/128 each | Motif advantage fails |
| Three-letter copy, four/six banks | 78/128; 62/128 | Only four-bank copy passes all lifetimes |
| Three-letter reverse, four/six banks | 0/128; 4/128 | Transfer and capacity rescue fail |
| Three-letter reverse, low-temperature controls | 12/128; 9/128 | Confidence rescue fails |
| Interleaved names, direct/small adaptive nonlinear readout | 4/128; 1/128,1/128,0/128 | Vocabulary screen fails |
| Interleaved names, persistent/fast context gates | 11/64; 5/64 | Competence and improvement gates fail |

Records: [architecture](../experiments/2026-09-09-coverage-architecture-controls.md),
[length](../experiments/2026-09-09-history-length-transfer.md),
[confidence](../experiments/2026-09-09-bounded-readout-confidence.md),
[interleaved vocabulary](../experiments/2026-09-09-interleaved-vocabulary-screen.md),
[context gates](../experiments/2026-09-09-context-gated-readout.md).
The length study retrains fresh lifetimes at length three; it is not zero-shot
transfer of weights. The vocabulary studies divide 256 demos across two
operations and use modified learning rates/architectures without matched
single-operation positive controls. Their failures do not isolate a vocabulary
mechanism. The confidence study's clipping counter combines multiple causes.
No larger architecture or parameter sweep is justified by these pilots.

The motif's earlier teacher-forced passage benefit does not establish symbolic
execution. [Routing controls](../experiments/2026-09-09-cognitive-routing-controls.md)
found no benefit specific to the original compartment assignment, context time
constant or inhibition. [Execution screening](../experiments/2026-09-09-cognitive-execution-screen.md)
failed, while [temporal controls](../experiments/2026-09-09-temporal-readout-screen.md)
motivated the subsequent coverage study. These are included as negative evidence.

## 4. Why retaining a name is insufficient

Consider a learner with frozen probe weights whose first-answer logit for letter
k is additively separable: `z_k(name, word) = U_k(word) + V_k(name)`. The word
representation may be arbitrarily rich; the restriction is absence of an
interaction between name and word. For distinct letters a,b, let
`d(w)=U_a(w)-U_b(w)` and `v(n)=V_a(n)-V_b(n)`. Perfect selection requires:

| Query | Required target | Required margin |
|---|---|---|
| copy ab | a | d(ab) + v(copy) > 0 |
| reve ab | b | −d(ab) − v(reve) > 0 |
| copy ba | b | −d(ba) − v(copy) > 0 |
| reve ba | a | d(ba) + v(reve) > 0 |

The four left sides sum to zero, contradicting four positive margins. A fixed
tie-breaking order does not help: choosing the lower-priority letter requires
strict inequality in two cases; the other inequalities may be non-strict and
the contradiction remains. At least one of each four cases must fail. On a
uniform full domain of both names and all 676 words, 325 distinct unordered
letter pairs therefore allow at most 975 correct cases, plus at most 52
same-letter cases: an upper bound of **1027/1352 = 75.96%** first-letter accuracy.
Complete-answer accuracy cannot exceed first-letter accuracy. Attainability of
this bound is not asserted, and it is not a bound on an arbitrary 32-query sample.

This is an application of the familiar additive/XOR obstruction, not a new
theorem. Nonlinear mixed selectivity can make context-dependent classifications
accessible to linear downstream readouts; this principle has prior experimental
and theoretical treatment in [Rigotti et al., 2013](https://www.cns.nyu.edu/wanglab/publications/pdf/rigotti_2013.pdf).
The proof excludes nonlinear context interactions, multiplicative gating and
query-time plasticity. Ideal linear history with additive readout falls within
its scope even when the name is retained; floating-point residual dynamics have
not been certified as exactly separable. It neither proves why the nonlinear
pilots failed nor attributes this capacity to a particular fly circuit.

## 5. Compute, reproducibility and limitations

The eight studies from the coverage curve through context gates consume 87.747
recorded CLI seconds and 1,913,528,306 charged synapse operations, including
plans, repeat evaluations, traces charged by those runners, and the separate
architecture completion. These totals exclude earlier motif pilots, anatomical
downloads/extraction, compilation, tests and environment-only audits. The paired
and causal studies together consume 23.773 seconds and 489,775,696 operations.
Each CLI process uses one worker; builds use two jobs. Wall seconds are summed
call durations, not CPU accounting or a total project turnaround claim.

Two work budgets were exceeded because the harness checks work between whole
evaluation cells. The architecture batch used 179,707,362 operations against
160 million and stopped before its fifth cell; a separately preregistered
completion used another 70,594,728. The length batch completed its last cell at
161,862,072 against 160 million. These are budget misses, not compliant hard
caps. Future studies need conservative per-cell reservation before execution.
The invalid initial motif pilot remains excluded and documented in its own
[record](../experiments/2026-09-09-mushroom-body-feasibility.md).

The [analysis script](../../scripts/coverage_paper_evidence.py) reconstructs
counts, lifetime intervals, a positional-coverage audit, an exact-integer proof
certificate, figures and a source checksum manifest from saved CLI outputs.
Rebuild the numerical audit with `python3 research/scripts/coverage_paper_evidence.py
artifacts/research/runs/diagnostics/2026-09-09-coverage-paper-evidence` from the
repository root. Add `--plot` with matplotlib 3.9.2 available to render the figure.
Generated outputs are in
`artifacts/research/runs/diagnostics/2026-09-09-coverage-paper-evidence/`;
individual study artifacts are in `artifacts/research/runs/completed/`.
Commands retain original active paths, which must be relocated for replay.
No new tests were added; the 24 existing workspace tests passed after the
environment changes. Full-source diffs and genome snapshots accompany studies
that changed the environment contract.

The main limitation is scope. Demonstrating 256 of 676 possible source words is
38% of a tiny finite input space, not few-shot learning. There is no evolved
architecture, no zero-shot length generalization, no learned multi-operation
vocabulary, no composition, no selected forge ratchet and no anatomical
advantage. Repeated source words with different instructions require a stronger
evaluation contract than the current disjoint-word pilots. The contribution is
a controlled, reproducible acquisition result and a diagnosis of what remains
unmeasured. External novelty and publication suitability need further review.

## 6. Consequence for the research program

Keep the north star and retain the fly connectome as a source of constrained
mechanistic hypotheses. Do not replace the runtime with a scaled anatomical
simulation on present evidence. The working reference should combine generic
temporal state, local predictive adaptation and an explicitly testable mechanism
for instruction-dependent symbol selection.

Before another vocabulary architecture comparison, establish that the exact
candidate learns each operation alone under the same per-operation exposure,
learning rate and sequence order. Then compare both names within a lifetime,
including matched words under opposing names, paired binding swaps, absent and
misleading demonstrations, and autonomous complete answers. A separate small
coverage intervention should distinguish balanced letter-position evidence from
random-pair diversity without changing held-out words or total presentations.
Only after a candidate clears those controls should evolutionary discovery or
additional biological circuitry receive more compute. S1 remains incomplete.
