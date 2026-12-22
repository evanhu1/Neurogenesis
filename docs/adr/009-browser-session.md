# ADR 009 · Keep one live world per browser session

**Status** Accepted on 2026-12-22

## Context

Stream ticks, rendered poses, sampled panels and saved reports advance on
different schedules. Previously the renderer applied deltas while mounted.
A second path applied them when a canvas was absent. Event handlers also
read mutable copies of React state. Two synchronous step calls could both
pass the same pending check and race the server writer.

## Decision

Create one local session per mounted app. React observes its stable snapshot
through `useSyncExternalStore`. The session publishes changes synchronously
and guards file operations with a single activity state.

| Activity | Allowed progress |
| --- | --- |
| Idle | Start a file operation or a stream |
| Pending | Finish the current file operation and its detail refresh |
| Running | Apply consecutive frames, change speed or focus, request pause |
| Pausing | Receive final frames and wait for the server to finish |

The connection belongs to the running and pausing states. A close without
an acknowledgement leaves the prior saved revision intact. A focused HTTP
response must belong to the current selection and snapshot. The normalized
organism and its motor commands always travel together.

`world.ts` owns the transition between complete snapshots and the binary
search over ordered IDs. The session feeds the display every tick. Only
the display interpolates poses. On attachment it receives the latest
complete snapshot and current focus. React samples the overview at most
every 200 ms while running, with a final sample on close.

Saved reports used to freeze during a run. The server now registers the
streaming world, and every read of that name renders it under its lock instead
of loading the file. Reports refresh every two seconds while running and after
each successful file operation. The file is still written only when a run stops.

Each mounted report owns one saved read. Changing its key, selected columns
or revision retires the previous request. The saved-world list and manual
searches keep their last result while loading. Search takes a snapshot of
the submitted predicate and limit, and resets on a world switch. This needs
neither a shared cache nor retries for failed commands.

The world renderer owns camera mode. It reports the mode after focus or
a camera reset so the controls reflect the view after a world switch.
The layer toggles share one immutable default with the renderer. The brain
renderer computes its node positions and outgoing connections once for
each new set of inputs. Pan, zoom and resize reuse that layout.

The interface and the space around the organisms are neutral. Color carries
information only: lineage, sensed channels, the followed or primary item, and
one contrast hue for deaths, attacks and inhibition. Distant bodies fade into
the background. The renderer softens body colors for display. The simulation
and the vision readings keep the true values.

Mean body colors were tried for lineages and rejected. Evolution produces
near-identical hues that no contrast rule can separate. The session gives the
leading lineages one of eight fixed palette slots instead. A lineage needs two
percent of the population to earn a slot and keeps it when it shrinks or dies.
A leader without a slot takes the smallest holder's once it is a quarter
larger, which prevents flicker. All other lineages share one neutral. Bands
stack in slot order because the palette separates neighboring slots under
color vision deficiency. The chart shows shares, since population size has its
own chart.

The metric sidecar records lineage counts. It starts with a sample every ten
turns and doubles the spacing whenever it would exceed 256 samples, which
bounds its size and spans the whole recording. The lineage report returns
lineages that ever held two percent. The browser replays that history when it
opens a world so that colors include past leaders, then follows live counts.

A pending file operation names its command so the controls can say what is
happening. If the server cannot be reached on startup, keep the remembered
world name for a retry. Forget it only when the server rejects the world.

The side panel stays mounted while an organism replaces it, which preserves
the open tab and search. Reads pause while it is hidden. The brain renderer
has a static mode for the panel, which leaves the wheel to the page, and an
interactive mode for the expanded view.

Classify every browser module by its responsibility. Model code depends
only on other pure model code. Transport can also use other transport
modules. The session uses the model and transport. Rendering depends on
the model and other rendering code. Components and hooks compose these
layers. Only the client and the pure world transition call normalizers.
Resolve type imports, re-exports and literal dynamic imports in the same
graph so a shared helper cannot pull UI code back into a lower layer.

## Consequences

There is no process-wide store or UI library dependency in the session.
A canvas can be replaced without transferring state. The latest world and
the sampled overview may temporarily have different turns. The architecture check rejects
dependencies from the session to UI modules and from renderers to tick
processing.
