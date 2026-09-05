# 2026-09-04: frozen input-learning sensitivity

Status: completed; no perturbation passes the all-genome positive-effect screen.

## Motivation

Six one-character copying genomes succeed on fixed subsets of 4–9 letters. All
26 space-sensor-to-letter-output edges are present; the CLI already presets a
fully connected interface for symbolic as well as next-token. Sparse interface
coverage is therefore rejected as the immediate explanation. Prefix-learning
lesions nearly erase copying, whereas hidden-plasticity lesions change no scores.

Hypothesis: inherited weight competition and local update/retention parameters
limit one-observation storage. Test generic parameter sensitivity before adding
neural structure or increasing search budget.

## Contract

Use all six frozen genomes from the one-character study. Five separate
perturbations, always starting from the original genome, never cumulative:

- initial_learning_rate = 1;
- max_weight_delta_per_tick = 1;
- fast_weight_retention = 1;
- eligibility_retention = 0;
- multiply inherited weights of all plastic edges by 0.25 (all endpoints/timings;
  preserve nonplastic edges, biases, graph, and plasticity coefficients).

These are explicit diagnostic genome interventions, not evolved achievements.
They add no task representation, memory register, answer feedback, or new learning
rule. Save each altered genome with its exact transformation and source hash.
Evaluate through the sole research CLI, using seed90441, si128, copy wl1,
distinct words, correct demos4/lp8/queries8, PC, autonomous, context learning on,
per-instance metrics. Copy prior intact audits as controls; all queries paired.
No confirmation seed90421. Pin the same behavior binary; the later help-text
correction does not affect these runs.

## Decision and budget

Report every perturbation and every genome, content/END/exact, and paired
whole-instance effects. This is an exploratory multiple-intervention screen;
intervals are descriptive and not multiplicity-adjusted. A follow-up candidate
requires positive exact effects in all six genomes and >=20 percentage points
mean gain. It does not establish evolutionary accessibility or operation induction.
At most30 frozen evaluations, five minutes CLI work, no evolution. Reassess if
none qualifies; do not combine the best knobs and call it an evolved solution.

## Results

All 30 audits completed. No knob is a follow-up candidate under the preregistered
all-positive / 20-point mean rule. Exact rates below are percentages. These are
manually perturbed diagnostic genomes, not evolutionary achievements.

| Relay | Seed | Intact | Learning rate1 | Clamp1 | Fast retention1 | Eligibility0 | Plastic weight scale0.25 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 7 | 26.758 | 3.320 | 26.758 | 0.000 | 26.758 | 0.000 |
| 0.05 | 27 | 34.473 | 34.473 | 3.516 | 0.000 | 34.473 | 3.711 |
| 0.05 | 47 | 12.500 | 0.000 | 12.500 | 0.586 | 12.500 | 0.000 |
| 0.4 | 7 | 30.957 | 3.320 | 30.957 | 0.000 | 30.957 | 3.320 |
| 0.4 | 27 | 29.785 | 25.977 | 26.855 | 0.098 | 29.785 | 7.422 |
| 0.4 | 47 | 18.848 | 18.848 | 0.000 | 0.000 | 18.848 | 4.395 |

Changing eligibility retention leaves all scored results unchanged. Source
inspection explains the limited interpretation: categorical action updates use
instantaneous presynaptic eligibility and zero trace retention
(brain/src/learning.rs::set_pending_for_edges and update_edges); the knob primarily
affects hidden eligibility here. Hidden-plasticity lesions were already null.

Higher fast-weight retention improves letter accuracy in one genome (default
relay/seed27,34.5% to47.6%), but END falls to6.84% and exact to zero. Other generic
perturbations also damage content or termination. This does not establish that
no jointly tuned learner can work; the chosen one-knob frozen changes fail to
improve coordinated execution. Do not combine hand-selected settings and present
them as an evolved solution.

## Decision

Add an optional generic audit trace of actual observations, actions and output
probabilities. Inspect the failing prediction sequence before spending on more
parameter search. Current evidence supports input-time output plasticity for a
partial alphabet, not reliable general memory or induced operation meaning.

Artifacts: completed/2026-09-04-input-learning-sensitivity/, source/binary hashes,
original intact audits, all transformed genomes and exact intervention manifests,
30 raw paired audits, per-instance bootstrap effects (10000 resamples, RNG9040411,
unadjusted descriptive intervals), commands and timing. No confirmation90421.
