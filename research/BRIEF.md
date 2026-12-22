# NeuroGenesis research brief

## Goal

**Evolve brains capable of symbolic computation, grounded in English, so that
researcher and organism share a common language.**

Concretely: populations of small recurrent plastic brains whose entire sensor
and motor interface is lowercase English text (`a`–`z`, space, `end`). A brain
must acquire — within its own lifetime, from in-stream demonstrations —
symbol-manipulation operations whose names are English words (`copy`, `reve`,
`rota`, `dupl`, `cyph`), then execute them on fresh queries it has never seen.
The endgame is a lineage that reads English instructions we write and computes
what they mean, with nothing hand-wired between us and it.

### Subgoals (revised 2026-09-04)

| Stage | Milestone | Gate |
|---|---|---|
| S0 | Trustworthy measurement and attainable environment contracts | Answer content, termination, and complete autonomous answers measured separately; learner/forge evaluation aligned; deterministic replay; simple baselines and information ceilings documented |
| S1 | Causal acquisition of a small operation vocabulary with randomized name bindings | Informative demonstrations improve autonomous exact answers on unseen inputs over absent and misleading demonstrations; replicate across evolutionary seeds and transfer lengths; preregister numerical gates per contract |
| S2 | Composition of acquired operations | Exact autonomous execution on held-out instruction combinations and increasing program depth; exceed non-compositional baselines |
| S3 | Selected forge produces increasingly demanding, learnable operations | Beat compute-matched static and randomly varying environments; retain competence on an archive of earlier challenges; operation-generation language and identifiability specified before claims |

Fixed-name tasks and teacher-forced prediction remain calibration tools. English
operation labels are a shared interface, not evidence of English understanding.
Working memory is a candidate bottleneck; lifetime structural plasticity is a
candidate intervention, not an established prerequisite. Test the existing
hidden learning pathways before adding new substrate machinery.

### Constraints (inviolable)

1. **Co-evolutionary EA structure.** Open-endedness comes from the competitive
   environment evolving alongside the brains — a difficulty ratchet that no
   human authors. The forge side must be under selection (fitness derived
   from brain failure/progress), deterministic, and instrumented. Hand-tuned
   difficulty schedules are for calibration only, never the mechanism.
2. **Bottomless learning signal.** Lifetime learning is self-supervised
   prediction error (predictive coding): the learner's own prediction against
   the next observation. No saturating scalar reward, no teacher signal the
   environment did not naturally emit, no BPTT, no transported forward
   weights.
3. **Architecture bar.** Tasks define environment semantics only — no
   task-installed representations, no inspection of genomes or neurons, no
   selection coupling inside evaluation. One generic adapter
   (`evolution::TaskEcology`) is the only bridge. Search remains
   fitness-scalar-free: atomic task success events compete for finite
   offspring slots.
4. **Preserve a path to scale.** Keep compact encodings and batch-friendly
   evaluation possible, but do not assume larger brains or lifetime structural
   plasticity are prerequisites for symbolic competence. Require reproducible
   acquisition gains before scaling a mechanism. The [historical scaling sketch](archive/reports/2026-08-25-scaling-beyond-neat.md) is a set of hypotheses,
   not an adopted architecture.
5. **Determinism.** Fixed config + seed = bit-identical results. All
   tie-breaking by organism ID ordering; all sampling from hash-mixed seeds.
   Optimizations must be verified bit-exact (or documented-exact for
   multi-instance diagnostic floats) before adoption.
6. **The hex-grid world simulator stays.** `world-sim` (with its Axum server
   and web client) is the ecological substrate and long-term home for
   grounding beyond text; the symbolic track is its cognition engine, not a
   replacement for it.
7. **Small experiments first (user direction, 2026-09-09).** Minimize compute
   load. Preregister small evaluation budgets, explicitly bound worker counts,
   and use frozen mechanism comparisons before evolutionary searches or scaling.

## Current system inventory

- `task-library`: `next_token_prediction` (English acquisition; forge
  substrate) and `symbolic_compute` (north-star task). Legacy
  reaction/memory/continual benchmarks retired 2026-08-25 after their gates
  were re-established; history in `research/`.
- `evolution`: the generic task adapter + asexual ticket ecology
  (`run_resource_ecology`) and adversarial co-evolution
  (`co_ecology`: word-distribution forge population with repetition knob,
  champion-forge panel biasing, hardness telemetry).
- `brain`: WANN-NEAT genomes (heritable activation functions, minimal
  founders), expression, leaky-integrator evaluation, three-factor local
  plasticity (eligibility × postsynaptic signal), predictive-coding mode.
- `cli`: `ecology` (next-token, symbolic, evaluate, analyze, --coevolve) and
  `world` (stateless hex-grid world-as-file tools, TUI, sweeps).
- `world-sim`/`sim-server`/`web-client`/`metrics`/`views`: the deterministic
  hex-grid ecology and its human-facing stack, unchanged by the symbolic track.
- Historical performance measurements (not re-established on this revision): ~1.35 G-synops/s aggregate on 14 cores (~80% utilization
  ceiling at current job sizes; rayon join plumbing is the residual); four
  bit-exact brain optimizations in place (−26% wall on E1-scale runs);
  `target-cpu=native` gives an additional −8% and is verified bit-exact.

## Evidence and its limits

1. **Lifetime adaptation is supported.** Archived frozen-genome pass sweeps
   rise from about 17% at one pass to 78% at 32 passes on newly generated text.
   One pass is not a no-learning control. This demonstrates improved passage
   prediction with exposure, not acquisition of a reusable transformation.
2. **More dose helped over the measured range.** Hard-passage results were
   95/101/105/112 per 150 at 32/64/96/192 passes. The increments per added pass
   diminish; these results do not establish indefinite or linear scaling.
   Renewable prediction error is the required learning signal, not a guarantee
   of unbounded capability.
3. **Temporal context exists.** Leaky dynamics can integrate context without
   explicit recurrent edges. A lack of recurrent edges alone does not diagnose
   a lack of memory, nor does it establish the mechanism needed for execution.
4. **Symbolic v0 conclusions need revision.** Demonstrations repeat across
   passes; ordinary training panels stay fixed across generations. Historical
   probe accuracy counted instruction/input predictions, and probes supplied
   previous correct answer characters. These are not autonomous execution
   scores. Cipher demonstrations do not reveal enough mappings for a 90% gate
   under the canonical four-demo contract.
5. **Forge v1 failure is confounded.** Archived hardness and learner results
   remain historical observations, but forge scoring selected the wrong
   learning-rule default. Its repetition draw was also incorrectly scaled.
   Correct and remeasure v1 before attributing saturation to unlearnability or
   adopting a new forge objective. A changing text distribution is not itself
   evidence of an open-ended capability ratchet.
6. **Hidden learning is a controlled variable.** Zero feedback channels disables
   the predictive-coding hidden teaching pathway in the current substrate.
   Output adaptation and evolved internal dynamics remain possible. Compare
   existing nonzero-channel configurations before inferring that structural
   learning is required.

Evidence corrections and source pointers: [measurement audit]
(archive/reports/2026-09-04-measurement-audit.md). Historical scores must retain
their original protocol labels; do not compare v8 and v9 accuracy directly.

## Current findings and active work

The [current working paper, 2026-09-09](archive/reports/2026-09-09-coverage-before-connectome-scaling.md)
supersedes the earlier claim that learned reversal remains unestablished.
A generic four-bank history control now learns autonomous two-letter execution
from broad demonstrations: 210/256 complete answers on paired withheld queries,
versus zero with four demos repeated to the same exposure. Independent causal
controls produce 211/256 with correct demonstrations, zero without demos, and
205/256 opposite-operation answers after misleading demos. This is a frozen,
engineered representation with locally learned readout, not an evolved solution.
Each positive lifetime contains only one operation. **S1 remains incomplete.**

The immediate work is to separate coverage statistics from interference, then
establish instruction-dependent execution under matched per-operation exposure.
An additive instruction bias cannot implement perfect copy/reverse selection;
generic interactions between context and stored symbols are a concrete capacity
requirement. Small nonlinear pilots failed and lack matched single-operation
positive controls. Establish those controls before another architecture screen.
The fly motif has no demonstrated symbolic advantage, and the anatomical
candidate boundary is not closed. Keep connectome-guided hypotheses, without
scaling the imported graph or replacing the runtime on present evidence.

The numbered entries below retain the chronology and scope of earlier findings.

1. **S0 foundation is complete.** Autonomous probes, scored-only metrics,
   content/END breakdown, probe resets, aligned forge scoring, and protocol
   traces passed persisted deterministic diagnostics. Archived copy/reve/mixed
   champions produced zero correct letters on a fresh panel. See the
   [validation record](archive/experiments/2026-09-04-measurement-foundation.md).
2. **S1 has not passed.** Six randomized-binding searches (population128,
   generations100, three seeds, feedback channels0/4) failed the preregistered
   acquisition and transfer gates. Absent/misleading demonstrations had negligible
   effects. Enabled hidden plasticity produced updates but no reliable execution.
   See [causal acquisition](archive/experiments/2026-09-04-causal-acquisition.md).
3. **Execution is the immediate calibration target.** Fixed copy-only and
   fixed copy/reverse searches also stayed below1% exact on two-letter inputs.
   This failure does not isolate binding induction as the bottleneck. See
   [execution controls](archive/experiments/2026-09-04-execution-versus-binding.md).
4. **Demonstration fitting is real in one lineage.** Its demonstration-answer
   accuracy rose from34% to95% with1 to32 passes, while frozen-query letters
   stayed below4%. This is answer fitting, not merely predictable instruction
   syntax. See [content diagnostic](archive/experiments/2026-09-04-demo-content-diagnostic.md).
5. **Input-time learning is a mechanism lead, not solved memory.** Permitting
   the existing local rule to learn from naturally supplied query-prefix tokens
   raised that genome's answer letters from3.4% to36.1%, but END collapsed and
   complete answers remained rare. No answer/END target teaches the probe.
   The all-genome effect screen failed. See [query-context diagnostic]
   (archive/experiments/2026-09-04-query-context-learning.md).
6. **Training with input learning helps, but execution is still weak.** The
   matched [context-trained copying study]
   (archive/experiments/2026-09-04-context-trained-copy.md) reached fresh exact
   scores of 0.39%, 0.49%, and 4.10% with input learning versus 0.20%, 0%, and
   0.29% frozen. Both gates failed; removing demos barely changed results.
7. **One-character execution reveals a partial alphabet.** Six searches reached
   12.5–34.5% fresh exact. Higher delay-relay mutation produced larger brains
   without consistent benefit. Each genome perfectly copied only 4–9 letters in
   a first-query panel and failed the others; input-learning lesions nearly
   erased success, hidden-learning lesions were null. All input/output edges
   already exist (symbolic's executed interface fraction is 1.0). See
   [execution](archive/experiments/2026-09-04-one-character-memory.md) and
   [mechanism](archive/experiments/2026-09-04-one-character-mechanism.md).
8. **Neither a missing edge nor one frozen learning knob explains a fix.** Five
   generic parameter perturbations failed the all-genome improvement screen.
   [Actual prediction traces](archive/experiments/2026-09-04-agent-prediction-trace.md)
   show requested letter scores rise but often remain below a recurring fallback
   output. These traces localize the content choice, not every causal edge. See
   [sensitivity](archive/experiments/2026-09-04-input-learning-sensitivity.md).
9. **More search improves the existing one-letter mechanism.** The matched
   [100-to-400-generation study](archive/experiments/2026-09-04-copy-search-depth.md)
   raised fresh exact from 26%, 36%, and 11% to 46%, 57%, and 79%. Its
   search-depth benefit gate passed; the execution gate still failed. The
   [transfer audit](archive/experiments/2026-09-04-copy-transfer-mechanism.md)
   found weak longer-string execution, no complete repeated-letter answers in
   the first-query panel, and frequent early END emissions. One-letter-only
   training remains a confound for interpreting longer-string failure.
10. **More search barely helps two-letter execution.** The matched
   [400-generation study](archive/experiments/2026-09-04-two-letter-search-depth.md)
   reached 1.86%, 0.29%, and 7.03% fresh exact. Mean gain over 100 generations
   was 1.89 points; both gates failed. Input-learning lesions erased exact
   success, demonstrations barely mattered, and length-3 transfer was at most
   0.39%. Stop increasing the generation budget under this contract.
11. **An alternative hidden-feedback policy is not a replicated solution.** The
   [option repair](archive/experiments/2026-09-04-fixed-feedback-control.md) makes
   fixed random categorical feedback selectable in PC mode while preserving
   default behavior. Its [matched searches](archive/experiments/2026-09-04-fixed-feedback-search.md)
   improved only one seed; fresh exact was 1.76%, 0.78%, and 11.04%. Hidden
   updates were present, but disabling them changed no complete answers.
12. **Completion-only reproduction is not ready at founding.** A
   [population census](archive/experiments/2026-09-04-completion-signal-census.md)
   found only 0, 1, and 3 of 128 founders with any complete answer. Terminal
   token leaders already attain the best exact count in five of six populations
   and trail by one answer in the sixth. Keep the current atomic event rule.
13. **Coordinated genetic mutation did not improve execution.** The
   [neuron-level mutation study](archive/experiments/2026-09-04-neuron-plasticity-mutations.md)
   reached 1.86%, 1.07%, and 7.71% fresh exact versus 1.86%, 1.27%, and 8.89%
   for controls. Keep the operator experimental and default-off.
14. **Termination must be measured conditional on correct content.** The
   [two-letter retrieval traces](archive/experiments/2026-09-04-two-letter-retrieval-trace.md)
   show first retrieval and continuation both weak. The strongest genome copied
   both repeated letters on 18 queries, then emitted a third repetition instead
   of END every time. Its logits changed; exact memorylessness is not established.
15. **Accessible delay state yields one strong execution lineage.** The
   [seeded-delay control](archive/experiments/2026-09-05-seeded-delay-execution-control.md)
   reaches 0.29%, 85.84%, and 0.98% fresh exact at 6.5–11.6 times the controls'
   synapse operations. All-seed gates fail. In seed 27, no-demo and context-off
   exact are zero and disabling access to seeded delay banks leaves 0.10%.
   However, no-demo letters remain 96.24% while END falls to zero. Demonstration
   dependence may primarily concern termination, not operation meaning.
16. **Fixed copying replicates, but reversal is not induced.** The
   [frozen demonstration audit](archive/experiments/2026-09-05-delay-demonstration-mechanism.md)
   reaches 85.45% and 85.86% exact on independent panels, including 30/35
   repeated-letter queries. No-demo letters remain about 96% but END is zero.
   Reverse demonstrations damage copying yet produce zero reversals on 989
   distinct-letter queries. Hidden-learning lesions do not reduce copying;
   longer-length transfer is weak. This is one reliable fixed-copy lineage,
   not all-seed execution or S1 success.
17. **More history has not established reversal.** The [history-span comparison](archive/experiments/2026-09-05-reversal-history-span.md) closed at its budget:
   five searches completed and one was truncated. Neither completed four-bank
   genome approached the execution floor. The [ideal-history readout witness](archive/experiments/2026-09-05-history-readout-attainability.md) expresses
   reversal on all 676 two-letter inputs; learning and discovery remain unproved.
   The next [frozen answer audit](proposed/2026-09-05-nontrivial-reversal-audit.md)
   distinguishes nontrivial reversal from success on repeated letters.
18. The repaired forge's small calibration still trails static controls, but a
   [codebase review](archive/reports/2026-09-09-codebase-review.md) found another
   confound: its search wrapper disabled parts of the inner brain policy.
   Schema 15 aligns those policies. Earlier comparisons need remeasurement. A proper
   static/random-environment comparison with forge-scoring compute included and
   retention of older challenges remains necessary before a ratchet claim.
   Static execution calibration is not the open-ended mechanism.
19. Scale only after a reproducible acquisition mechanism is demonstrated,
   preserving compact encodings, local structural plasticity options, and
   batch/GPU portability. Deep-dose passage chasing remains deprioritized.
20. **Connectome-informed architecture work has begun.** The [starting report](archive/reports/2026-09-09-connectome-controller-start.md)
   separates an actual male-CNS boundary extraction from a hand-specified 125-node
   motif prototype. With an adaptive output decoder, hidden plasticity improves
   passage content by 17–28 points on four fresh passages across three construction
   seeds. Complete passages remain zero, a direct-readout comparator is stronger,
   and no symbolic or biological-topology advantage is established. Subsequent
   [routing controls](archive/experiments/2026-09-09-cognitive-routing-controls.md)
   find no advantage specific to the original grouping, context or inhibition.
21. **Causal single-operation acquisition now replicates under broad coverage.**
   The [coverage curve](archive/experiments/2026-09-09-demonstration-coverage-curve.md),
   [paired confirmation](archive/experiments/2026-09-09-paired-coverage-confirmation.md)
   and [causal controls](archive/experiments/2026-09-09-coverage-causal-acquisition.md)
   support learned two-letter execution with 256 distinct demos shown twice.
   This does not invalidate the earlier four-demo failures or establish vocabulary
   use. END accuracy alone cannot explain the new content gains.
22. **More history and generic context gates do not yet solve the next stage.**
   [Architecture controls](archive/experiments/2026-09-09-coverage-architecture-controls.md)
   replicate reversal at 97/128 for four banks and zero for three banks or the motif.
   [Length transfer](archive/experiments/2026-09-09-history-length-transfer.md)
   fails for reversal even with six banks. The [confidence diagnostic](archive/experiments/2026-09-09-bounded-readout-confidence.md),
   [interleaved screen](archive/experiments/2026-09-09-interleaved-vocabulary-screen.md)
   and [context-gate pilot](archive/experiments/2026-09-09-context-gated-readout.md)
   fail their gates. All completed cells and the two work-budget misses are archived.

## Records

Experiment index and decision ledger: [INDEX.md](INDEX.md). Complete numerical
history lives in the linked archive records; generated artifacts under
`artifacts/research/runs/` (git-ignored).
