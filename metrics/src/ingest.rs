//! Shared ingestion for the server, headless runs and parameter sweeps.
use crate::{IntervalSeries, Ledger};
use types::{ActionRecord, EntityId, OrganismState, TickDelta};

/// Register the initial population before the first tick.
pub fn register_founders(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.birth(organism.id, 0);
    }
}

/// Register an already-alive population when recording starts mid-run, inferring
/// each organism's origin from its `generation` (see [`Ledger::birth`]).
/// Resulting lifetime windows are partial and should be labelled as such.
pub fn register_existing(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.register_existing(organism);
    }
}

/// Action records are in sensing order. Join them on organism id, since
/// deaths compact the live population before births append to it.
pub fn ingest_tick(
    ledger: &mut Ledger,
    intervals: &mut IntervalSeries,
    delta: &TickDelta,
    action_records: &[ActionRecord],
) {
    for record in action_records {
        ledger.record_action(record);
        intervals.record_action(record);
    }
    for event in &delta.reproduction_events {
        ledger.record_reproduction(event);
    }
    for spawned in &delta.spawned {
        ledger.record_newborn(spawned, delta.turn);
    }
    for removed in &delta.removed_positions {
        if let EntityId::Organism(id) = removed.entity_id {
            if let Some(row) = ledger.death(id, delta.turn) {
                intervals.record_death(delta.turn, row.birth_tick);
            }
        }
    }
    intervals.finish_tick(
        delta.turn,
        ledger.descendant_population(),
        delta.spawned.len() as u64,
        delta.metrics.predations_last_turn,
    );
}
