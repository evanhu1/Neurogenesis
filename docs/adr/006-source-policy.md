# ADR 006 · Express policy in code and decision records

**Status** Accepted

## Context

A source comment can explain a design choice without guaranteeing that the
next edit follows it. A comment-looking token can also be a URL, a CSS color,
integer division, shell expansion or part of a literal. Some Rust doc comments
were used to generate command-line help.

## Decision

Keep source and configuration free of comments. Express constraints with
types, names, validation and checks. Record cross-module rationale in ADRs.
Keep help in option metadata and executable interpreter directives intact.

Run `make lint-comments` alone or `make lint` with Clippy. The check uses
`uv` to run a pinned Tree-sitter parser and grammar package against tracked
and non-ignored new files. It inspects Rust, TypeScript, JavaScript, JSX,
Python, shell, Make, TOML, JSON, YAML, CSS and HTML including embedded styles
and scripts. It checks shell recipes, YAML run blocks, Git ignore lines
and Markdown HTML comments too.

The context collector keeps its output filenames, headers and literal
file delimiters for existing readers. These are generated text under
`artifacts/llm-context/`. Use `npm run gather:llm-context` to produce it.
For the four bundled libraries, resolve file declarations in module order
under the declaring module's directory. Both `name.rs` and `name/mod.rs`
own their children under `name/`. The architecture lint checks for missing,
ambiguous and omitted library files without writing bundles. A new layout
using inline file modules or path overrides needs explicit support before
it enters these bundles.

## Consequences

The initial lint needs a Python runtime and parser wheels, which uv caches.
Cargo restores its boilerplate when allowed to update the lockfile. Locked
builds leave the file untouched. The check rejects every lockfile comment.
After a dependency change or an unlocked build, run `make fmt`. It removes
only Cargo's exact generated two-line prefix. Other comments remain visible
to the lint. Program strings used by help, output formatting and archival
replay remain data.

The following invariants explain changes that would otherwise look local.

- Keep inherited synapses sorted and unique by source then destination.
  Mutation, partitioned expression and runtime updates rely on that order.
  Validate founders before expression. World-level settings govern mutation.
  A zero global modifier preserves inherited genes. Mutation draws depend on
  the world seed, parent ID and number of prior births by that parent.
- Motor order is thrust, yaw, pitch, mouth and reproduction. Motion uses the
  bounded activations directly. Independent draws for mouth and reproduction
  keep the cost proportional to the number of issued discrete commands.
  Use one local rotation and the new heading for thrust. Reserve birth sites
  before movement and resolve mouth targets after movement.
- Preserve the serialized learning traces and means across checkpoint loads.
  Worker scratch, spatial acceleration and thread pools can be rebuilt.
  Join observations by organism ID because deaths compact the population.
  Serialize unordered ledger entries by ID to make forks reproducible.
- The last observed decision, the current ability to reproduce and eligibility
  after prior reservations answer different questions. Preserve all three.
  Present direct kills and scavenging separately in the scorecard while
  lifetime prey counts include both.
