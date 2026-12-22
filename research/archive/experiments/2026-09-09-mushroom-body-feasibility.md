# Mushroom-body extraction and minimal learning feasibility

Status: completed 2026-09-09; corrected pilot fails the learning gate.
The contract below was registered before inspecting connectivity or scores.

## Question

Can a small mushroom-body-inspired circuit express useful lifetime prediction
learning through the existing generic brain runtime, and what does the published
male CNS data actually let us extract?

This is an engineering feasibility study, not a test of biological fidelity or
symbolic acquisition. The user explicitly requires minimal compute. There is no
evolutionary search in this study and no architecture promotion from these results.

## Source audit

Use the public male CNS v1.0 neuron annotations and the authors' cross-matched
central-brain type-to-type edge table, pinned to a Git commit. Preserve checksums.
Inventory Kenyon cells, mushroom-body output neurons, APL, and candidate PAM/PPL
modulatory populations. Report internal and boundary synapse counts for an
explicitly labelled candidate core. PAM/PPL membership alone does not establish
mushroom-body innervation. The comparison table aggregates neurons, excludes VNC
connections, and has cross-matched labels: it is not a neuron-resolved connectome.
No conversion of an entire Kenyon-cell population to a single simulated cell.
Download at most 150 MB of source tables; use one analysis thread.

Sources: [male CNS dataset](https://male-cns.janelia.org/download/),
[authors' derived data](https://github.com/flyconnectome/2025malecns), and
[adult mushroom-body circuit study](https://elifesciences.org/articles/62576).

## Frozen prototype contract

Source baseline: `0aebc7c`; result schema 15. No Rust execution or learning changes.
Generic JSON genomes are evaluated only through `cli ecology ... evaluate`.
The motif prototype is hand-specified, not extracted biological wiring:

- 28 leaky context units; 64 sparse expansion units; one feedback inhibitor;
  32 plastic readout units in 16 groups sharing a modulatory channel.
- Each expansion unit samples six current-token/context input ports, using
  seeded random connectivity. Each readout receives all expansion units.
- Independent random readout-to-action weights and categorical-error channel
  projections: no transported forward weights or symbol-aligned hidden targets.
- Fixed encoding and recurrent edges. Only expansion-to-readout connections
  adapt. No direct sensory-to-action shortcut; no probe-answer teaching.
- Deterministic construction seeds 7, 27, 47. All parameters and emitted genomes
  are persisted. Fixed parameters are engineering choices, not estimates from EM.

Controls: identical circuit with learning disabled; identical circuit with
feedback inhibition disabled; a direct plastic readout of the same expansion
units (an attainable local-learning comparator, not a matched-size treatment).
No parameter sweep after inspecting outcomes. A software correction may be made
only for a documented implementation/protocol error and must rerun affected arms.

Evaluate generated next-token passages of length 24, eight sealed instances,
at 1, 4 and 16 learning passes (seeds 93001 and 93002 for discovery and separate
confirmation). The confirmation panel is run only if the discovery signal passes.
Then a small symbolic fixed-copy/reverse screen: length 2, four distinct demos,
four queries, eight learning passes, eight sealed instances at seed 93003,
autonomous outputs, context learning enabled; correct/absent/misleading demos.
This symbolic screen is diagnostic, not evidence of induction without randomized
bindings and length transfer. Omit it if the prototype fails the learning gate;
run the comparator if it passes, explicitly as comparator evidence only.

One CLI process/worker at a time; 60 seconds cumulative evaluation wall time,
10 seconds maximum per invocation, at most 100 million reported synapse operations
(a completed invocation may cross the limit; stop before the next). Compilation
uses at most two jobs and is reported separately. No new tests are added.

## Measurements and decision rule

Primary feasibility endpoint: next-token probe content accuracy at 16 versus 1
passes and versus the no-learning control. Also report END, exact strings,
cross-entropy, hidden/output update counts and work separately.

Learning lead: at least 10 percentage points of content improvement in all three
construction seeds at 16 versus 1 passes, and versus the corresponding disabled
learning control. Require finite traces, zero disabled-path updates, identical
replays, and absence of probe answer targets in learning. Replicate on the second
panel before calling the frozen learning effect reproducible. These are
construction seeds, not evolved lineages. An inhibition effect is descriptive.

Failure directs work toward signal routing/representation diagnostics rather than
more neurons or more generations. Structural extraction results cannot by
themselves pass the learning gate. All exclusions and incomplete runs remain
explicit. Artifacts: `artifacts/research/runs/active/2026-09-09-mushroom-body-feasibility/`.

## Results

Source audit: 121,574,352 bytes of tables; Git data revision
`67767d2233657983993ff6c2be48e836a935863c`. Analysis took 4.61 seconds.
The explicitly defined candidate set contains 4,503 neurons: 4,064 KCs, 97 MBONs,
two APLs and 340 candidate PAM/PPL DANs. Four neurons have no comparison-graph
mapping and are listed in the artifact. The other 4,499 map to 75 cross-matched
groups. No mapped group mixes candidate and non-candidate neurons.

There are 2,726 internal type edges representing 2,643,583 synaptic contacts.
Incoming boundary contacts are 854,765 (24.43% of represented input to the core);
outgoing boundary contacts are 413,836 (13.54% of represented core output).
These ratios include only this comparison table and do not estimate anatomical
completeness. There are 880 outside type groups on candidate two-hop MBON-to-DAN
paths with >=10 contacts in each leg. Their functional roles are unverified.
The extracted graph cannot be simulated faithfully by treating each type as one
neuron, especially the sparse, diverse KC population.

Corrected frozen pilot, four passages / 96 scored content positions per seed:

| Construction seed | Grouped 1 pass | Grouped 16 passes | No learning | No inhibition, 16 passes | Direct readout, 16 passes |
|---|---:|---:|---:|---:|---:|
| 7 | 2.08% | 8.33% | 0.00% | 7.29% | 73.96% |
| 27 | 5.21% | 4.17% | 1.04% | 4.17% | 75.00% |
| 47 | 5.21% | 3.12% | 3.12% | 3.12% | 77.08% |

Both preregistered dose gates fail. The direct readout already reaches
70.83–72.92% after one pass, so failure of its 10-point extra-dose gate must not
be interpreted as failure to learn. The later readout probe adds its missing
no-learning control. No symbolic screen or confirmation panel was triggered here.
Grouped outputs have zero END and exact passage success. Direct END is 50–75%,
with zero complete passages. No symbolic operation competence was measured.

Corrected evaluations took 2.51 seconds on one worker, charging 75,060,456 synapse
operations including repeated per-instance evaluations and traces. Exact replay,
finite output, zero fixed-action-edge updates, zero no-learning updates, and no
probe learning passed. Each grouped seed has >1.1 million hidden edge updates
at 16 passes; update activity alone is not competence. No hidden activation trace
was collected, so actual activation sparsity is not established.

`cargo test --workspace -j 2`: all 24 existing tests pass; no tests added and no
Rust/runtime changes. The CLI release build was already current (0.33 seconds).

## Harness correction, before corrected-panel evaluation

The initial pilot completed in 7.36 seconds but is not valid evidence: the
compiler emitted some weights below the runtime's nonzero 0.001 floor, so even
zero-plasticity edges changed on learning ticks. Also, the runner looked for
work in the CLI's compact summary instead of the full per-instance metrics.
Reconstruction from persisted counters charges 149,038,436 synapse operations,
including repeated audits and traces, exceeding the registered 100-million work
cap. This is an accounting failure, not permission to increase compute. Original
outputs remain under `prototype/` and are excluded from conclusions.

The compiler now constrains weights at birth. Accounting reads required integer
per-instance counters, charges repeated evaluations, and fails closed when
counters are absent. Before the corrected run, reduce each panel from eight to
four instances and rotate seeds to 93010 (integrity), 93011 (discovery), 93012
(confirmation), 93013 (symbolic). Keep every network parameter and gate fixed.
The smaller pilot is explicitly exploratory; eight-instance scores do not mix
with it. The corrected run has the original 60-second / 100-million work ceiling.
Add pre-run checks for zero fixed-readout updates, zero disabled-learning updates,
and no probe learning. Corrected artifacts are under `corrected-prototype/`.

## Interpretation and next decision

The structural audit supports starting from a bounded MB population while keeping
its input/output boundary explicit. It does not supply a complete learning circuit.
The motif pilot rejects this independently randomized feedback plus fixed-decoder
configuration, not mushroom-body organization. See the [readout adaptation probe](2026-09-09-mushroom-body-readout-probe.md)
for the next bounded causal intervention. A compact expansion representation can
be useful, but the full connectome has not been imported into the runtime.

## Reproduction and artifacts

Tracked implementations: `research/scripts/extract_mushroom_body.py` (pyarrow
19.0.1, one thread) and `research/scripts/mushroom_body_feasibility.py` (stdlib;
CLI-only evaluation). Source URLs, checksums, extraction, generated genomes,
commands, metrics, traces, invalid pilot, correction accounting, final scripts
and workspace-test log are under
`artifacts/research/runs/completed/2026-09-09-mushroom-body-feasibility/`.
Recorded execution argv retain their original active paths; substitute the
completed directory when replaying after archival. `RAYON_NUM_THREADS=1` is
explicit because frozen audits use the global Rayon pool; `--workers` configures
search evaluation and by itself would not bound frozen-audit parallelism.
