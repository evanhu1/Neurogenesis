# ADR 004 · Give each generated run a stable home

**Status** Accepted

## Context

Multiple workers can generate worlds and reports from one checkout. A shared
scratch filename can silently replace evidence from another run.

## Decision

Use the [research ledger](../../research/INDEX.md) to choose the experiment
slug. Store outputs below the corresponding lifecycle directory. Use distinct
destinations for concurrent runs and retain the settings needed for replay.

## Consequences

This directory contains untracked machine outputs. The git-tracked research
ledger, proposals, and conclusions live in [`../../research/`](../../research/).

```text
runs/
  active/       experiments currently running
  completed/    completed and deliberately aborted experiment outputs
  diagnostics/  smokes, calibration, determinism, and integration checks
visualizations/ generated screenshots and superseded rendered reports
```

Use the stable experiment slug from `research/INDEX.md` as the run directory.
Each run should contain its exact commands, resolved configuration, Git
revision, result schema, stdout/stderr, and checksums. Raw worlds,
Parquet data, and JSON results remain ignored by Git.

`cargo cli score` keeps `kinds.jsonl` and the source of every scored program
in `programs/` here. Deleting them loses the score history. `scores.jsonl`
holds scores by the count used until 2026-12-23, which cannot be compared.

Historical output paths remain useful for interpreting archived records.

- `artifacts/evaluation/`: ordinary `sim-evaluation` datasets and reports.
- `artifacts/runs/`: ad-hoc `cli` output that is not a registered research
  experiment.
