use crate::{IntervalSeries, Ledger, Lives};
use universe::parts::Meals;
use universe::{OrganismState, TickDelta};

pub fn register_founders(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.birth(organism.id, 0);
    }
}

pub fn register_existing(ledger: &mut Ledger, organisms: &[OrganismState]) {
    for organism in organisms {
        ledger.birth(organism.id, organism.generation).meals = organism.life.meals;
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct EcoSample {
    pub population: u32,
    pub descendants: u32,
    pub births: u32,
    pub deaths: u32,
    pub starvations: u32,
    pub predations: u32,
    pub meals: Meals,
}

pub fn ingest_tick(
    ledger: &mut Ledger,
    intervals: &mut IntervalSeries,
    mut lives: Option<&mut Lives>,
    delta: &TickDelta,
    organisms: &[OrganismState],
) -> EcoSample {
    for event in &delta.reproduction_events {
        ledger.record_reproduction(event, delta.turn);
    }
    let mut meals = Meals::default();
    for organism in organisms.iter().chain(&delta.deaths) {
        let eaten = ledger.record_action(organism.id, organism.life.meals);
        meals.water += eaten.water;
        meals.prey += eaten.prey;
    }
    for dead in &delta.deaths {
        if let Some(row) = ledger.death(dead.id, delta.turn) {
            intervals.record_death(delta.turn, row.birth_tick);
            if let Some(lives) = &mut lives {
                lives.ate(dead.id.0, row.meals);
            }
        }
    }
    let wounded = |dead: &&OrganismState| dead.life.wound > 0.0;
    let predations = delta.deaths.iter().filter(wounded).count() as u32;
    let sample = EcoSample {
        population: organisms.len() as u32,
        descendants: ledger.descendant_population(),
        births: delta.reproduction_events.len() as u32,
        deaths: delta.deaths.len() as u32,
        starvations: delta.deaths.len() as u32 - predations,
        predations,
        meals,
    };
    intervals.finish_tick(delta.turn, &sample);
    sample
}
