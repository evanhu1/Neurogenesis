# Starting a connectome-informed controller

Subsequent experiments and the current direction are consolidated in
[Coverage before connectome scaling](2026-09-09-coverage-before-connectome-scaling.md).
This starting report retains the conclusions at the first two studies.

The user authorized work on a fly-based cognitive architecture on 2026-09-09,
then explicitly required small experiments with minimal compute. Two frozen
studies and an anatomical boundary audit are now complete. No evolutionary search,
runtime rewrite, biological emulation, or symbolic competence claim was made.

## What is implemented

- A reproducible [source-table extractor](../../scripts/extract_mushroom_body.py)
  produces candidate-cell membership, observed type-to-type synapse counts,
  boundary contacts and candidate feedback intermediates from pinned male CNS
  tables. It keeps missing mappings explicit.
- A [small genome compiler and evaluator](../../scripts/mushroom_body_feasibility.py)
  creates ordinary genomes with sparse input fan-in, leaky context, feedback
  inhibition and grouped plastic readouts. No task-dependent representations or
  answer decoder are installed. This motif is hand-specified, not biological
  wiring recovered from the source graph.
- A [readout-adaptation probe](../../scripts/mushroom_body_readout_probe.py)
  isolates the effect of allowing output adaptation and then removing hidden
  learning. Every agent evaluation uses the existing CLI and local learning rule.

## Findings

The [extraction and feasibility record](../experiments/2026-09-09-mushroom-body-feasibility.md)
identifies 4,503 candidate neurons (4,064 KC, 97 MBON, 340 candidate DAN, 2 APL).
Four lack comparison-table mappings. The retained type graph has 75 groups and
2,726 internal edges. About 24.4% of represented incoming contacts and 13.5% of
represented outgoing contacts cross this candidate boundary. Many external
MBON-to-DAN feedback routes remain; this is not a closed cognitive core.

The first corrected 125-hidden-node motif fails passage learning with its fixed
random decoder. An adaptive decoder makes hidden plasticity useful in the
[follow-up](../experiments/2026-09-09-mushroom-body-readout-probe.md): gains of
19–29 percentage points on two discovery passages, then 17–28 points on four
fresh passages, across all three construction seeds. Every confirmation passage
improves. No-learning controls and exact lesion comparisons support a causal
learning contribution under this narrow contract.

These scores measure teacher-forced prediction after exposure. Complete passage
success is zero. The direct plastic-readout comparator performs better in the
discovery panel. Neither biological topology nor compartment grouping has yet
shown a causal benefit, and dynamics/weight alignment remain unmeasured.

## Next decisions

1. Keep the 125-node prototype as a cheap learning control. Compare grouped
   feedback with matched routing controls; remove context state without otherwise
   changing the network. Require tiny independent panels before any search.
2. Refine the biological boundary using verified compartment annotations and
   actual neuron-level feedback partners. Cross-matched cell-type aggregates
   cannot preserve individual KC representations, synapse placement or sparsity.
   Do not equate PAM/PPL naming with verified compartment-specific modulation.
3. Map source evidence to runtime support explicitly. Current channels are
   categorical-error broadcasts, not dynamic DAN neurons. Current context units
   are leaky filters, not recovered central-complex attractors. Inhibitory feedback
   has not yet demonstrated a benefit here. Those gaps need experiments, not labels.
4. Retain autonomous symbolic acquisition as the promotion gate. Passage learning
   permits the next diagnostic; it does not justify larger evolution budgets.

## Resource use and integrity

Valid agent evaluation took 4.41 seconds in total on one Rayon worker. Source
analysis took 4.61 seconds and downloaded tables total 121.6 MB. An earlier invalid
pilot took 7.36 seconds and exceeded its work cap because the harness read the
wrong counter field; its exact 149.0M work reconstruction and exclusions are
preserved. Corrected studies used 75.1M, 28.9M and 30.8M operations and respected
their bounds. Imported weights now obey the runtime floor before evaluation.
No Rust code changed; all 24 existing workspace tests passed with two build jobs.

Biological references: [male CNS data](https://male-cns.janelia.org/download/),
[authors' comparison tables](https://github.com/flyconnectome/2025malecns/tree/67767d2233657983993ff6c2be48e836a935863c),
[adult mushroom-body circuit analysis](https://elifesciences.org/articles/62576).
These motivate anatomical hypotheses; the new performance results are local
engineering experiments, not claims made by those papers.
