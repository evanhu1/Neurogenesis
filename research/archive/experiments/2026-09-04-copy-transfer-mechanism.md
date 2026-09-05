# 2026-09-04: what generalizes from the longer copying search?

Status: completed; alphabet coverage broadens, sequence transfer remains weak.

## Question

At400 generations, three one-character lineages reach46%,57%,79% fresh exact,
and one reaches14% exact on length2 without training there. Determine whether
transfer is limited by alphabet coverage, repeated symbols, or sequence completion.
Also recheck hidden-learning dependence in these longer-evolved genomes; earlier
null lesions cannot be assumed to hold after further evolution.

A deterministic, memoryless first-order decoder with frozen answer weights cannot
emit a complete finite copied string containing a repeated letter: the same
previous symbol would require distinct successors at some point before END.
Success on such strings therefore rejects that restricted explanation, though it
does not establish general algorithms or induced operation meaning.

## Contract and analysis

Use all three400-generation selected genomes, no edits/evolution. Seed90501,
si1024, copy fixed, distinct demo/query words, demos4/lp8, PC/autonomous, context
learning on. Cross word lengths1/2/3/4 with queries1/8 (24 frozen audits).
For each genome, additionally lesion internal plasticity at lengths1/2 with
queries8 (six audits), preserving all other settings and validating zero updates.

Trace1024 raw environment instances at lengths2/3/4, queries1, to recover the
source words. The trace may use one demo pass because the RNG/queries are dose
independent. Group one-query per-instance accuracy by unique/repeated letters and
whether all queried letters belong to that genome's >=80%-observed length1
content set. Report group sample sizes, content/END/exact rates, and all genomes.
Compare one-query and eight-query contracts separately; only lesion pairs have
identical full lifetimes. Do not treat correlated queries as independent replicates.

Use actual-agent traces for the first unique-letter and first repeated-letter
query at lengths2/3, each genome, to inspect actual emission (12 traced audits).
These are fixed instance rules, not selected successful examples. All traces use
the same generic adapter. No target is taught during answers. No confirmation90421.

Budget:42 frozen/traced audits and3072 environment traces, five minutes of CLI
work after the pinned binary. This is descriptive mechanism discovery; no new S1
gate. Any subsequent intervention requires its own contract rather than tuning on
this panel and reusing it as confirmation.

Pre-analysis correction: the alphabet-coverage grouping also needs the1024
length1 query characters under seed90501; these were omitted from the trace count.
Add those environment-only traces (4096 total), keeping the same five-minute
compute limit and42 frozen audits. No genome, panel, gate, or biological arm changes.

## Results

All42 frozen/traced audits and4096 environment traces completed. One-query
length1 character coverage (>=80% observed content) is12,15,21 letters in
seeds7,27,47 respectively, compared with4–9 across the earlier short-run study.
This coverage threshold is descriptive, not proof of perfect character competence.

Eight-query fresh audit results (percentages):

| Seed | Query length | Letters | END | Exact | Hidden-lesion exact |
|---:|---:|---:|---:|---:|---:|
| 7 | 1 | 46.118 | 100.000 | 46.118 | 46.118 |
| 7 | 2 | 6.909 | 0.159 | 0.159 | 0.159 |
| 7 | 3 | 3.149 | 88.403 | 0.000 | — |
| 7 | 4 | 2.029 | 15.283 | 0.000 | — |
| 27 | 1 | 58.191 | 99.524 | 57.971 | 57.959 |
| 27 | 2 | 17.590 | 48.218 | 2.698 | 2.686 |
| 27 | 3 | 8.565 | 33.960 | 0.073 | — |
| 27 | 4 | 4.965 | 50.659 | 0.000 | — |
| 47 | 1 | 83.411 | 95.886 | 79.297 | 79.346 |
| 47 | 2 | 39.056 | 16.907 | 15.027 | 14.905 |
| 47 | 3 | 24.634 | 71.130 | 2.942 | — |
| 47 | 4 | 14.526 | 16.602 | 0.330 | — |

Hidden-lesion update counts are zero as required. Unlike some short-run null
lesions, small score differences now occur; the largest exact difference is
0.122 percentage points (10 answers among8192) at seed47/length2. Hidden learning
still does not explain the large execution gains in these evaluated panels.
No-demo and context-off controls in the parent study support input-time output
plasticity as the principal measured learning dependence.

One-query complete successes by source repetition:

| Seed | Length | All letters distinct | Contains a repeated letter |
|---:|---:|---:|---:|
| 7 | 2 | 2/991 | 0/33 |
| 7 | 3 | 0/913 | 0/111 |
| 7 | 4 | 0/784 | 0/240 |
| 27 | 2 | 32/991 | 0/33 |
| 27 | 3 | 0/913 | 0/111 |
| 27 | 4 | 0/784 | 0/240 |
| 47 | 2 | 154/991 | 0/33 |
| 47 | 3 | 24/913 | 0/111 |
| 47 | 4 | 3/784 | 0/240 |

No repeated-letter string was copied completely in these finite first-query
panels. This is consistent with a limited associative replay mechanism, but does
not establish that mechanism or prove the substrate cannot represent repetitions.
The repeated groups at length2 contain only33 instances each. Even when all
letters belong to the genome's strong one-letter set, transfer stays weak: seed47
copies147/660 distinct-letter pairs,20/470 distinct-letter triples, and2/303
length-four words. Alphabet coverage alone does not explain the sequence gap.

The fixed trace examples often emit END early. For seed47, query `mz` becomes
`m end o`, while `dd` becomes `d end o`. Query `n v n` in seed27 emits
`n end n end`. These observations are compatible with behavior selected for
one-character answers. They do not isolate an order-memory defect from the
fixed-length training contract.

## Decision

Proceed with the already preregistered100→400-generation two-letter training
comparison. Test execution on a trained length before concluding a substrate
bottleneck. No new memory representation or plasticity rule is justified solely
by this out-of-distribution transfer failure. Acquisition remains unestablished.

Artifacts: completed/2026-09-04-copy-transfer-mechanism/, frozen genomes and
binary/source hashes, exact argv/timing, raw traces/audits, query words/characters,
per-character coverage, stratified counts and summary.json. No confirmation90421.
