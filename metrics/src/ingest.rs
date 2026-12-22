use crate::{IntervalSeries, Ledger};
use types::{ActionRecord, EntityId, OrganismState, TickDelta};

pub fn register_founders(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.birth(organism.id, 0);
    }
}

pub fn register_existing(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.register_existing(organism);
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct EcoSample {
    pub population: u32,
    pub descendants: u32,
    pub food: u32,
    pub births: u32,
    pub deaths: u32,
    pub starvations: u32,
    pub age_deaths: u32,
    pub predations: u32,
    pub consumptions: u32,
    pub reproductions: u32,
}

pub fn ingest_tick(
    ledger: &mut Ledger,
    intervals: &mut IntervalSeries,
    delta: &TickDelta,
    action_records: &[ActionRecord],
    food_count: usize,
) -> EcoSample {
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
    let mut deaths = 0;
    for removed in &delta.removed_positions {
        if let EntityId::Organism(id) = removed.entity_id {
            deaths += 1;
            if let Some(row) = ledger.death(id, delta.turn) {
                intervals.record_death(delta.turn, row.birth_tick);
            }
        }
    }
    let descendants = ledger.descendant_population();
    intervals.finish_tick(
        delta.turn,
        descendants,
        delta.spawned.len() as u64,
        delta.metrics.predations_last_turn,
    );
    EcoSample {
        population: delta.metrics.organisms,
        descendants,
        food: food_count as u32,
        births: delta.spawned.len() as u32,
        deaths,
        starvations: delta.metrics.starvations_last_turn as u32,
        age_deaths: delta.metrics.age_deaths_last_turn as u32,
        predations: delta.metrics.predations_last_turn as u32,
        consumptions: delta.metrics.consumptions_last_turn as u32,
        reproductions: delta.metrics.reproductions_last_turn as u32,
    }
}
