# Mushroom-body prototype: readout adaptation probe

Status: completed 2026-09-09; small passage-learning mechanism lead replicated.
The contract below was preregistered after the feasibility pilot, before this probe.

## Question

The first motif had independently random hidden feedback and a frozen random
action decoder. Failure therefore cannot isolate compartmental organization:
there is no reason for those two maps to align at birth. Does allowing the
generic local output rule to adapt that decoder recover passage learning, and
does hidden plasticity then contribute?

Use the same 125-hidden-node prototype and construction seeds 7/27/47. Change
only readout-to-action plasticity coefficients from 0 to 1. Compare that circuit
with its internal receptors zeroed, and with all learning disabled. Also compare
the original direct-readout circuit with its learning disabled. No change to the
runtime, no transpose of forward weights, no task/genome coupling, no evolution.

Fresh discovery panel 93021: generated next-token passages of length 24, two
instances, one rollout each, 16 learning passes, per-instance metrics. Five arms
times three construction seeds = 15 evaluations. One worker and CLI process;
15-second and 40-million-synapse-operation cap including repeated metric audits.
Use the CLI plan before evaluation. No parameter retuning or confirmation claim.

Primary: content accuracy with adaptive decoder versus the otherwise identical
hidden-plasticity lesion. Secondary: each learning arm versus its no-learning
control, END and exact strings, active/disabled update counts and work.

Hidden-learning lead requires >=10 percentage points of benefit in all three
construction seeds; any negative seed fails this screen. Output-learning lead
requires >=10 points versus no-learning in all three seeds. No symbolic screen
or larger search is triggered by these small passage panels. Next work should
target observed signal-routing behavior or a better specified biological circuit.
Artifacts: `artifacts/research/runs/active/2026-09-09-mushroom-body-readout-probe/`.

## Fresh-panel check registered after discovery, before its evaluation

Discovery passes the hidden-learning screen (+29.17, +18.75, +22.92 points),
but consists of only two passages shared across construction seeds. This justifies
one small replication, not symbolic/evolutionary scaling. Keep all genomes and
parameters identical; compare adaptive versus hidden-off only on seed 93031,
four instances, 16 passes, one rollout, one worker, 15-second / 40-million work
cap. Six evaluations, under `confirmation/`. Require the same >=10-point gain
in each construction seed and report the four individual passage differences.
The shared passages are the sampling units; do not count three construction seeds
as three independent sets of passages. No confidence claim about a population
from four passages. The next larger mechanism study remains unapproved by evidence.

## Results

All numbers are next-token probe content accuracy. Discovery contains two fresh
24-character passages; confirmation contains four different passages. Each panel
is shared across all construction seeds, not 6/12 independent passages.

| Construction seed | Adaptive decoder + hidden learning | Hidden learning off | No learning | Direct readout | Direct readout, no learning |
|---|---:|---:|---:|---:|---:|
| 7 | 68.75% | 39.58% | 0.00% | 81.25% | 4.17% |
| 27 | 66.67% | 47.92% | 0.00% | 70.83% | 4.17% |
| 47 | 66.67% | 43.75% | 0.00% | 77.08% | 4.17% |

Hidden learning contributes +29.17, +18.75 and +22.92 percentage points. Both
output-learning and hidden-learning gates pass. The direct-readout learning gate
also passes, but this smaller comparator differs in architecture and parameter
count. The grouped prototype does not outperform it.

| Construction seed | Fresh adaptive | Fresh hidden-off | Paired gain | Individual passage gains |
|---|---:|---:|---:|---|
| 7 | 66.67% | 44.79% | +21.88 points | +25.00, +20.83, +25.00, +16.67 |
| 27 | 66.67% | 38.54% | +28.12 points | +33.33, +16.67, +12.50, +50.00 |
| 47 | 68.75% | 52.08% | +16.67 points | +16.67, +12.50, +16.67, +20.83 |

The same >=10-point gate passes on the independent four-passage panel. Every
passage improves in each construction seed. Adaptive END is 100% in both panels,
but **complete passage accuracy is zero**. This is teacher-forced passage
prediction after exposure, not autonomous symbolic execution or operation binding.

Discovery: 1.12 seconds, 28,914,178 charged synapse operations. Confirmation:
0.78 seconds, 30,751,368 operations. One process and one Rayon worker throughout.
All no-learning updates are zero; hidden-off keeps output learning and has zero
hidden updates. Genomes differ only in the intended coefficients/receptors, and
confirmation reuses byte-equivalent discovery genomes. Source and runtime are
unchanged from the feasibility pilot; only generated genome values differ.

## Interpretation and next decision

Unlike the first frozen random decoder, an adaptive decoder permits this
particular local hidden learning pathway to contribute causally. This does not
prove feedback alignment is the mechanism; there are no weight-alignment or
hidden-state measurements. It also does not show a benefit from pairing readouts
into modulatory groups, from biological connectivity, or from feedback inhibition.

Retain this small prototype as an instrumented learning lead. Before additional
search, compare its grouped feedback with matched receptor-routing controls and
measure the effect of context-state removal on fresh tiny panels. Use the direct
readout as a strong comparator. Audit actual biological compartment membership
and retained feedback partners before calling a future model connectome-derived.
Do not enlarge populations or claim S1 from these results.

Artifacts: `artifacts/research/runs/completed/2026-09-09-mushroom-body-readout-probe/`.
Implementation: `research/scripts/mushroom_body_readout_probe.py`; defaults replay
discovery, `--panel-seed 93031 --instances 4 --paired-only` replays confirmation.
Use a new destination. Commands in the artifact retain original active paths.
