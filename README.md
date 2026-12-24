# ADR 001 · NeuroGenesis runs one continuous 3D ecology

**Status** Accepted

## Context

A saved population must behave the same in a headless experiment and an
interactive viewer. Earlier versions included a grid world and a separate
symbolic task engine. Those experiments remain useful evidence, but they use
different world and controller representations.

## Decision

Use one deterministic Rust simulation, a [`universe`](universe/) program that
runs on a [`kernel`](kernel/). Expose it through a command line and a browser
viewer. Keep experiments and their [evidence](research/README.md) separate
from runtime policy.

The code and `--help` explain themselves. Write no guides. Record a decision
and its reasons in an ADR.

## Consequences

NeuroGenesis simulates small animals in a continuous three-dimensional sea.
The first ones have no instincts at all. Mutation, birth and death turn them
into kinds that follow scents, hunt each other, remember danger and disguise
themselves from it.
A population that goes extinct stays extinct.

For the command line:

```sh
cargo cli help
```

For the browser, with the server and client in separate terminals:

```sh
make start
cd web-client && npm ci && npm run dev
```

`make verify` runs the CI checks. The [ownership map](docs/adr/005-governance.md)
says what each component may depend on. [ADR 010](docs/adr/010-universe-tuning.md)
defines the score and logs the results of tuning.
