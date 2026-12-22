# Learning from examples

A small, offline visual replay of training and evaluation from the
[causal acquisition study](../archive/experiments/2026-09-09-coverage-causal-acquisition.md).
The page uses actual CLI predictions from panel 93141, lifetime 0. It does not
run a new simulation or substitute an animation for measured learning.

Build from the saved study artifacts, using only Python's standard library:

```sh
python3 research/scripts/build_learning_demo.py artifacts/research/runs/diagnostics/2026-09-09-learning-demo
```

Open the generated
[index.html](../../artifacts/research/runs/diagnostics/2026-09-09-learning-demo/index.html)
directly in a browser. It is a self-contained file with no external dependencies
or network requests. `learning.html` is the tracked template; generated data and
rendered screenshots belong in the diagnostic artifact directory.

Controls:

- Choose copy, reverse, or absent demonstrations; the starting genome and query
  words stay fixed. Changing the condition restarts playback.
- Play the experiment, pause, step through one example/query, or scrub the timeline.
  Playback advances eight training examples per frame and one query per frame.
- Skip to evaluation, show all results, or click a query to inspect its answer.

Training shows predictions before each naturally emitted target. The curve is
answer-letter prediction accuracy over the latest 32 demonstrations; it is not
held-out accuracy. Evaluation shows autonomous predictions, including END and
failures. The original evaluator asks for copying in all conditions; with reverse
demonstrations the explanation also counts answers that follow reversal.

This single lifetime gives 28/32 exact copying answers after correct demos,
0/32 after no demos, and 23/32 reversed answers after misleading demos (0/32
against the original copying target). These differ from the paper's eight-lifetime
aggregate and are labeled accordingly. The builder verifies query pairing,
absence of query-time learning, aggregate agreement and source-word exclusion,
and saves input SHA-256 hashes in `provenance.json`.
