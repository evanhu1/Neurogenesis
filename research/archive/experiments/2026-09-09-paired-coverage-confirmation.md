# Paired coverage confirmation and protocol validation

Status: completed; original preregistration retained below.

The original coverage curve changed query draws when demo count changed. Add
an environment-only `--demo-prefix` control: draw the same full demonstration
pool and queries, then expose only its first N demonstrations. Queries remain
excluded from the entire pool. Adjust learning passes to preserve 512 observed
demonstration episodes. No learner, plasticity, representation or selection change.

Before measurement, use CLI traces to verify: omitted prefix equals full prefix
in all observations and events; prefixes 4/16/64/256 retain identical query
words and operation bindings, differ only in which demos repeat, and all yield
512 demonstration episodes; no demo/query overlap; invalid prefixes 0 and 257
fail validation; no-demo produces zero learning steps. Verify a prior correct
frozen evaluation retains identical metrics/actions after rebuilding, ignoring
the added task-configuration field and source path. Run existing Rust tests.

Then freeze the same four-bank genome. Fresh panel 93161, eight lifetimes,
randomized copy/reverse name bindings, 256-word demo pool, 32 distinct autonomous
queries, no context learning, greedy PC. Prefix counts 4/16/64/256 and passes
128/32/8/2. Primary: paired per-lifetime exact answers. Confirmation gate:
256-demo exact >=50% and >=25 points above four-demo exact in every lifetime.
Report all points without selecting a favorable subset. If this passes, the
coverage contrast is no longer explained by different query samples, though
alphabet coverage and pair diversity still covary.

Budget: four evaluations plus one pre-change replay, <=25 seconds and
300 million charged synapse operations. Environment-only traces <=3 seconds,
one process. Rust compilation/tests are tracked separately; two build jobs.


## Results and decision

Each lifetime has 32 autonomous queries; learning is disabled throughout probes.

| Arm | Complete answers | Correct letters | Correct END | Complete by lifetime |
|---|---:|---:|---:|---|
| 16 | 1/256 (0.39%) | 183/512 | 239/256 | 1,0,0,0,0,0,0,0 |
| 256 | 210/256 (82.03%) | 463/512 | 238/256 | 24,27,28,30,26,24,24,27 |
| 4 | 0/256 (0.00%) | 64/512 | 233/256 | 0,0,0,0,0,0,0,0 |
| 64 | 30/256 (11.72%) | 265/512 | 237/256 | 7,4,2,5,0,5,1,6 |

All eight lifetimes pass the registered gate: the 256-demo arm exceeds 50%
exact and beats four demos by at least 25 percentage points in each lifetime.
This confirms the coverage effect on identical withheld queries with equal
512-demo presentation counts. It does not isolate diversity from frequency,
ordering, recency, or interference. The default/full-prefix traces are identical,
all query prefixes are paired, hidden pool words remain excluded, invalid
prefixes fail, and absent demonstrations produce no learning episodes. The
previous revision's correct evaluation reproduces identical metrics and actions.
Protocol tracing used 2.355 seconds; its exact time is recorded
separately in `protocol/summary.json`.

Posthoc saved environment traces show this panel contains six copying and two
reversal lifetimes. At 64 demos every lifetime has seen all 26 letters, and
215/256 queries contain letter-position pairs already observed in demonstrations.
Only 30/256 queries succeed. Global or positional alphabet presence alone is
therefore insufficient. This characterization was not a preregistered mechanism
test. See the paper's reanalysis script and diagnostic artifacts.

Original batch accounting: 12.801 seconds and 261,972,000 charged synapse operations, including recorded plans and replays. Environment-only protocol audits and compilation are separate. Each CLI process uses one worker.

Artifacts: `artifacts/research/runs/completed/2026-09-09-paired-coverage-confirmation/`.
Commands preserve their original active paths; relocate that prefix to replay.
