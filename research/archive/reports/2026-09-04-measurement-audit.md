# Measurement audit and revised research direction

Date: 2026-09-04. Source: dc1640e plus the recorded foundation patch.
Status: source audit; empirical validation is recorded separately.

The user approved a change of emphasis: establish one causal acquisition result
before investing in a new structural substrate, forge objective, or deep-dose
passage benchmark. Keep all six BRIEF constraints and the hex-grid simulator.

## Findings

1. `task-library/src/symbolic_compute.rs::start` duplicates a fixed set of demo
   words across passes. `TaskEcology::initialize_lifetime` holds ordinary training
   panels fixed across generations. Claims that training streams never repeat
   and therefore exclude memorization are withdrawn. Query words are independently
   sampled but collisions are not rejected; this matters especially at length two.
2. Symbolic v0 reports correctness for instruction/input positions, while success
   events apply only to answer positions. The adapter formerly counted every
   probe tick in accuracy. For archived copy@wl4 seed 7, 15/240 = 6.25% was a
   whole-stream metric; the 14 answer tickets imply 14/80 = 17.5% answer accuracy,
   including END. This rederivation does not identify letter versus END success.
3. V0 probe observations expose previous correct answer characters. Teacher-forced
   accuracy and even teacher-forced exact-trial success are not autonomous answer
   execution. The repaired default echoes the emitted character; teacher-forced
   mode remains explicit. The environment still supplies a fixed answer window
   and END slot; early END does not terminate the trial successfully.
4. Probe boundaries previously did not apply the adapter's configured dynamics
   reset. The repair applies the same policy at learning and probe boundaries.
5. `co_ecology::score_forge_against_brain` constructed `AgentEvaluationConfig`
   with its reward-prediction default while setting predictive coding true.
   The adapter then supplied zero reward surprise; categorical output learning
   was absent. Thus the claimed matched lifetime-acquisition hardness was not
   established. The repair inherits learner settings and validates critic-free
   learning-rule compatibility. Only scoring panel size/rollout count differ.
6. The forge repetition draw divided a full-width hash by 2^24 rather than
   extracting a 24-bit fraction. Values almost always exceeded one. The repair
   uses the same top-24-bit midpoint convention as other probability draws.
   This is an intentional distribution change, not a bit-exact optimization.
7. Forge panel splitting used total lifetimes as instance counts and then applied
   rollouts again. Splitting instances preserves the requested instance x rollout
   budget. The original published one-rollout arms did not encounter this defect.
8. Zero feedback channels gives no hidden predictive-coding teaching signal.
   This does not preclude evolved dynamics or output adaptation. It does prevent
   interpreting an output-only baseline as evidence that the existing local
   internal-learning machinery cannot learn a memory code.

## Cipher identifiability calculation

The default cipher is a uniform random permutation of 26 letters. There are
four demonstrations of length four, hence 16 independent source-letter draws.
Repeating them provides no new mappings. After n revealed draws (n < 26),
expected known-map coverage is 1 - (25/26)^n. An ideal observer guesses a mapping
for a fresh letter with expected accuracy 1 - (25/26)^n + 1/26: known mappings
are exact; unknown mappings are uniform among the remaining symbols.

For two length-four teacher-forced probes, average this over n=16,...,23:
57.1155% expected letter accuracy. Perfect END prediction yields 65.6924% across
all ten answer positions. For autonomous probes with no mapping feedback,
letter accuracy remains 50.4553%, or 60.3643% including END. These are distribution
expectations, not hard bounds on a particular small sampled panel. They assume
perfect memory/inference and the current independently sampled query protocol.
The old 90% cipher gate is not an attainable expectation under this information
contract. More passes cannot repair absent information.

## Interpretation

The archived dose sweep supports passage adaptation, not unbounded scaling.
95/101/105/112 correct targets at 32/64/96/192 passes has decreasing marginal
returns, not a linear response through 192. The 17% one-pass point is not a
no-learning inherited-prior measurement. The fixed-name operation task does not
by itself require learning a binding from demonstrations. Repaired measurement
precedes any claim of a localized memory wall or an open-ended ratchet.

## Verification boundary

No architecture, genome representation, learning rule, or world-sim semantics
are added by this patch. Schema v9 marks changed probe measurement and protocol.
The old binary is preserved with checksums for matched diagnostic comparison.
No new test-suite cases are added; existing workspace tests plus persisted CLI
experiments provide validation. See the foundation experiment for actual outcomes.
