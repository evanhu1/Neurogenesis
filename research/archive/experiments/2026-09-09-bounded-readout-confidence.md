# Bounded readout confidence diagnostic

Status: completed; original preregistration retained below.

Six history banks did not rescue three-letter reversal (4/128 exact). Action
weights are restricted to [-1.5,1.5], while categorical prediction at temperature
1 continues updating even when an answer's argmax is already correct. A candidate
problem is interference from pursuing confidence within these weight bounds.
This is a hypothesis; the current combined clipped-update counter does not
separate the delta clamp, weight bounds and minimum-weight floor.

Use the unchanged generic six-bank readout, fresh panel 93191, fixed reverse,
length 3, four lifetimes, 256 distinct demos twice, 32 withheld autonomous queries,
no query learning. Compare three prespecified arms: temperature 1 and eta .1;
temperature .1 and eta .1; temperature .1 and eta .01 with maximum per-tick delta
.01. The last arm matches eta/temperature and delta-cap/temperature to baseline,
so it controls the nominal update size in logit units. The weight floor and
bounds do not scale, and the juvenile learning multiplier stays canonical.
Readout weights start equal in every action, so their initial common offset
does not favor any target. Delay weights/dynamics remain fixed and unchanged.

Primary: exact complete answers by lifetime. A rescue lead requires >=50% exact
and >=25 points above baseline in all four lifetimes. Report both low-temperature
arms, content, END, target probabilities, updates and combined clipping counts.
Only the matched-update arm can support a capacity/confidence interpretation,
and even then it cannot isolate weight bounds from the minimum-weight floor.
If neither passes, stop this direction without a parameter sweep.

Budget: three frozen evaluations plus plan, <=10 seconds and 140 million charged
synapse operations, one worker/process. No new brain algorithm or learned decoder.


## Results and decision

Each lifetime has 32 autonomous queries; learning is disabled throughout probes.

| Arm | Complete answers | Correct letters | Correct END | Complete by lifetime |
|---|---:|---:|---:|---|
| baseline | 6/128 (4.69%) | 197/384 | 124/128 | 1,3,1,1 |
| low | 12/128 (9.38%) | 193/384 | 128/128 | 2,4,3,3 |
| matched | 9/128 (7.03%) | 209/384 | 127/128 | 2,4,2,1 |

Neither low-temperature arm passes the registered rescue gate. Lowering
temperature changes calibration and END accuracy without reliable complete
reversal. The matched-update arm also fails, so this pilot does not support
confidence chasing as an actionable explanation. The combined clipping counter
cannot distinguish weight bounds, the minimum-weight floor, and per-tick delta
clamping. Stop this parameter direction without an expanded sweep.

Original batch accounting: 6.692 seconds and 133,248,520 charged synapse operations, including recorded plans and replays. Environment-only protocol audits and compilation are separate. Each CLI process uses one worker.

Artifacts: `artifacts/research/runs/completed/2026-09-09-bounded-readout-confidence/`.
Commands preserve their original active paths; relocate that prefix to replay.
