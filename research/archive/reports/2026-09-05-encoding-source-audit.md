# Compact encoding options under the current constraints

Date: 2026-09-05. Bounded primary-source audit of three papers named or implied
by the historical scaling sketch; this is not an exhaustive literature review.
No new architecture is implemented or adopted by this report.

## What the cited approaches actually establish

**HyperNEAT.** Stanley, D'Ambrosio, and Gauci generate connection weights from
the coordinates of their endpoints through an evolved CPPN. Shared geometric
patterns can express symmetry and repetition, and the paper demonstrates large
visual-discrimination networks. The supplied node geometry is part of the
method's assumptions; this is not evidence of operation acquisition from text.
[Original paper, 2009, sections 3 and 8](https://www.ncheney.com/teaching/robotics_readings/AHypercubeBasedIndirectEncodingForEvolvingLargeScaleNeuralNetworks%28StanleyDAmbrosioGauci2009%29.pdf).

**Neural Developmental Programs.** Najarro, Sudhakaran, and Risi's 2023 paper
uses a neural growth program with local communication. It studies both
CMA-ES optimization and differentiable variants. The latter propagate losses
through the grown network into the developmental program, so those variants do
not satisfy our no-backpropagation constraint. Local development remains a
separate concept from the optimizer used to discover it.
[Original paper, 2023, optimization sections](https://arxiv.org/html/2307.08197v1).

**Lifelong NDP.** Plantec and colleagues' 2024 implementation uses graph-transformer
node communication, shared GRU models for nodes and edges, and lifetime edge
addition/removal. The demonstrated implementation keeps the hidden-node count
fixed; it should not be cited as unbounded neuron growth. Its updates consume
environmental rewards. The reported search uses CMA-ES for 10,000 generations,
usually population 128, with five evolutionary runs. These experiments address
reward-dependent control and adaptation, not our critic-free prediction-error
contract. Replacing their reward input with our local prediction errors would
be a new hypothesis, not an already validated transfer.
[Original paper, 2024, implementation and training sections](https://arxiv.org/html/2406.09787v1).

## Implications for NeuroGenesis — project inferences

The [ideal-history witness](../experiments/2026-09-05-history-readout-attainability.md)
shows that coordinated readout patterns can express fixed copying and reversal
without large decoder depth. That makes compact genetic reuse relevant to
*discovery* of patterns, not just storage of more edges. It does not establish
that a particular indirect encoding will discover those patterns, or that
readout discovery is the sole remaining bottleneck. The actual learner updates
on prefixes that an answer-only witness does not need to predict correctly.

The next encoding prototype, if warranted by the readout diagnosis, should
change the birth encoding while preserving the current runtime, local learning,
and ticket ecology. It should express reusable connectivity or plasticity
patterns from a small heritable program and retain an explicit expansion into
the existing deterministic graph. A graph-transformer lifetime-development port
would change too many mechanisms at once for the current evidence.

Before an encoding comparison, specify these points concretely:

- How neuron coordinates or groups are assigned. A convenient input/output
  alignment must not silently supply a task decoder. Include port-permutation
  controls and distinguish structural priors from acquired operation meaning.
- Which genes are shared and which remain independent. The failed neuron-level
  coefficient mutation altered perturbation granularity; it did not test a
  compact generative encoding or reuse across an entire projection.
- How expression, development, and evaluation work are counted. Compare compute
  as well as generation counts; seeded history already costs substantially more
  synapse work despite equal generations.
- What must generalize: fresh inputs, operation bindings, lengths, and retention
  under selected changing environments. A regular fixed-copy solution alone
  cannot establish the north star.

Keep structural plasticity as a hypothesis, not a required missing component.
The existing learner now has a reproducible fixed-copy lineage whose hidden
plasticity lesion does not reduce execution. The most useful next architecture
change will explain and extend that evidence, with a bounded causal comparison.
