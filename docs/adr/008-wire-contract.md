# ADR 008 · Check browser contracts against the Rust wire types

**Status** Accepted on 2026-12-22

## Context

The server sends a full population snapshot, ordered updates and focused
organism details. The browser expands the compact vitals tuple and moves the
reproduction flag onto the organism. Numeric IDs already have the same JSON
representation in each layer. Parallel sets of generic ID declarations made it
hard to see which values actually change at the boundary.

## Decision

Rust owns the wire vocabulary. Keep one concrete TypeScript declaration for
each unchanged shape in `web-client/src/types.ts`. Give an incoming shape an
`Api` name when normalization changes it. Derive the corresponding UI type
from the original fields. Requests, stream tags, tuples and responses stay
at the transport boundary. The endpoint adapter is the only consumer of raw
data outside the normalizers.

Use `make lint-wire` to walk request, response and stream declarations from
`sim-server` through `kernel` and `universe`. Compare field names, translated
types, optional inputs, tagged variants and ordered tuples with TypeScript.
For vitals, compare the producer's field order with the tuple labels even
when consecutive fields share a numeric type. A genome is opaque: the client
stores it and sends it back, and reads named traits instead. Keep instrumentation required
because the server depends on the instrumented reporting path.

The view field enum, sample columns, outcome rate table, interval
population and default series determine the browser query vocabulary.
Derive TypeScript request keys and the Find hint from those checked lists.
Keep free-form predicates as input to the Rust expression parser. The
search table selects positions in addition to the CLI defaults.

Keep saved scorecard, ecology, genome and generation reports typed through
the view layer. The text and JSON paths share their statistics. JSON output
retains its sorted keys and final newline for file and command consumers.
A missing trajectory is null. Its explanatory note is absent when the
trajectory exists. A partial scorecard keeps the original start of recording
as the lower bound of its reporting window. A genome read omits both
drift fields unless requested. Without a baseline the turn is null. The
whole-population response then has an empty change map, while a single
gene has a null change.

A turn's vitals carry position and facing for every organism, since nearly all
of them move, and no other list repeats them. The server rounds the numbers in
a turn to three decimals. Together these halved the message. Snapshots, saved
worlds and genomes keep full precision.

Use the existing source parsers for this check. Deriving bindings with a
new Rust code generator would require annotations across domain crates and
special handling for geometry and UI-only types.

## Consequences

Change the Rust owner, the client declaration and any affected normalizer in
one commit. Update the supported mappings in `scripts/check-wire.py` if the
encoding changes. The check covers the typed HTTP bodies and stream variants
used by the controls and the typed saved reports. Dynamic projections,
query encoding, numeric ranges, runtime values and unsupported custom Serde
encodings still require review. Replay actual frames after changes to the
normalizers, compare the reconstructed snapshot with a saved read and check
the gap and survivor-order errors.
