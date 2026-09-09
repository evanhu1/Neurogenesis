# NeuroGenesis

**Goal:** evolve brains capable of symbolic computation, grounded in English,
so that researcher and organism share a common language. A population of small
recurrent plastic networks whose entire sensor/motor interface is lowercase
English text must acquire — within a single lifetime, from in-stream
demonstrations — string operations named by English words (`copy`, `reve`,
`rota`, `dupl`, `cyph`), then execute them on queries it has never seen. The
endgame is a lineage that reads instructions we write and computes what they
mean, with nothing hand-wired between us and it.

## Method

Three coupled mechanisms, one per axis of open-endedness:

1. **Bottomless learning signal.** Lifetime learning is self-supervised
   predictive coding: the learner's own prediction against the next observed
   character. No saturating scalar reward, no teacher signal the environment
   did not emit, no BPTT, no weight transport. Plasticity is three-factor and
   strictly local (eligibility traces × postsynaptic signal).
2. **Co-evolutionary difficulty ratchet.** The environment evolves under
   selection alongside the brains: an adversarial *forge* population
   (word-distribution genomes over a shared 64-word English lexicon, plus a
   long-range repetition knob that injects exact-repeat memory demands)
   biases each generation's training panels toward text the brains have not
   mastered. Development and sealed audits always evaluate the neutral
   generator, so measurement integrity is preserved. No hand-authored
   curriculum.
3. **Genome complexification under selection.** Search is fitness-scalar-free
   asexual ecology over WANN-NEAT genomes: atomic task success events compete
   for a finite population of offspring slots; exact elites plus fixed-K
   tournaments allocate reproduction; structural mutation (add/delete node and
   connection, delay-relay operator, ten heritable bounded activation
   functions) complexifies topology without any complexity objective.

The hex-grid ecological world simulator (`world-sim`, `sim-server`,
`web-client`) is retained as the long-term grounding substrate beyond text.
Determinism is absolute: fixed config + seed = bit-identical results.

## Achieved to date

- **Lifetime adaptation supported.** Archived hard-passage results improve
  from 95 to 101 to 105 to 112 targets at 32/64/96/192 passes. Marginal gains
  diminish; unbounded or linear capability scaling is not established.
- **Generated-passage prediction.** Archived sealed accuracy is 63–73% on
  newly sampled snippets. Frozen-genome exposure sweeps rise from 17% at one
  pass to 78% at 32 passes. One pass is not a no-learning control, and passage
  adaptation does not establish acquisition of a reusable operation.
- **Context-integration ceiling mapped.** Exact-task Markov ceilings on the
  hard passage: k=1 → 64/150, k=2 → 120, k=3 → 141. Champions at 112 already
  exceed the 1-char ceiling via leaky-membrane temporal integration — with
  zero recurrent edges.
- **Co-evolution machinery exists; v1 interpretation revised.** The original
  forge scorer used a different learning-rule default from learner evaluation,
  and its repetition draw was incorrectly scaled. Repaired v1 inherits learner
  settings and records learning-update telemetry. Demonstrating a retained
  capability ratchet remains an open research goal. Schema 15 also repairs
  co-evolution's genome-policy forwarding; earlier comparisons need remeasurement.
- **Symbolic measurement repaired.** Schema v9 measures answer content, END,
  and complete answers separately. Autonomous probes are the default;
  teacher-forced prediction remains diagnostic. Demonstrations repeat across
  passes. Historical scores do not establish a memory wall, and the canonical
  cipher lacks enough demonstration coverage for the old 90% gate. New randomized
  binding studies failed acquisition; fixed-copy controls also failed execution.
- **Fixed copying replicated; acquisition remains unestablished.** One frozen
  lineage with seeded generic history copies about 85% of fresh two-letter
  queries, including repeats. Opposite demonstrations induce no nontrivial
  reversals. The budget-limited deeper-history comparison fails the reversal
  execution floor. An ideal readout proves four-bank representational sufficiency
  only; learned operation meaning remains unproved.
- **Engine performance.** ~1.35 G-synapse-ops/s aggregate on 14 cores (~80%
  utilization ceiling at current job sizes, cause measured: rayon join
  plumbing between short generation phases); four profile-guided bit-exact
  optimizations worth −26% wall time on full-scale runs; `target-cpu=native`
  verified bit-exact at an additional −8%.

## Next

Follow the [revised brief](research/BRIEF.md): establish elementary autonomous
execution, then causal operation acquisition with randomized bindings and paired
demonstration controls; establish composition; then demonstrate retained co-evolutionary
progress. Test existing hidden-learning mechanisms before adding structural
plasticity. Preserve compact encodings and batch-friendly evaluation, and scale
a mechanism only after reproducible acquisition gains.

Full decision ledger and experiment records: [`research/`](research/).
Current objective and constraints: [`research/BRIEF.md`](research/BRIEF.md).

## Structure

- `task-library/`: brain- and optimizer-independent environments —
  `next_token_prediction` (English acquisition; forge substrate) and
  `symbolic_compute` (English-named operations taught by demonstration).
- `brain/`: WANN-NEAT genome encoding/expression, leaky-integrator recurrent
  evaluation, three-factor local plasticity, predictive-coding mode.
- `evolution/`: the sole generic task adapter; asexual ticket ecology;
  adversarial co-evolution (`co_ecology`).
- `types/`, `config/`: shared symbolic/genome/runtime types; canonical
  configuration.
- `cli/`: sole headless research interface (`ecology` + `world` namespaces).
- `world-sim/`, `metrics/`, `views/`, `sim-server/`, `web-client/`: the
  deterministic hex-grid ecological simulator and visualization stack.

## Run

```bash
cargo build -p cli --release

# Generated-passage adaptation (self-supervised)
./target/release/cli ecology next-token \
  --seed 101 --population 512 --generations 200 \
  --predictive-coding true --learning-passes 32 \
  --generalize true --snippet-length 32 \
  --training-instances 8 --out-dir artifacts/research/runs

# Symbolic operations from demonstration (north star)
./target/release/cli ecology symbolic \
  --seed 7 --population 512 --generations 200 \
  --predictive-coding true --learning-passes 8 \
  --ops copy,reve,rota,dupl,cyph --word-len 4 \
  --training-instances 8 --out-dir artifacts/research/runs

# Co-evolutionary forging (adversarial environment)
./target/release/cli ecology next-token \
  --seed 7 --population 1024 --generations 200 \
  --predictive-coding true --learning-passes 12 \
  --generalize true --snippet-length 48 --training-instances 8 \
  --coevolve true --forge-population 24 --out-dir artifacts/research/runs

# Hex-grid world simulator (stateless, world-as-file)
./target/release/cli world new --seed 7 --out artifacts/worlds/base.bin
./target/release/cli world run-to 500 --in artifacts/worlds/base.bin
```

Read [docs/cli.md](docs/cli.md) before using the CLI. See
[docs/evaluation-tasks.md](docs/evaluation-tasks.md) for the task boundary.

## Development

```bash
cargo check --workspace
cargo test --workspace
make fmt
make lint
cd web-client && npm run typecheck && npm run build
```

Generated outputs belong under `artifacts/`. Durable hypotheses, methods, and
conclusions belong under `research/`.
