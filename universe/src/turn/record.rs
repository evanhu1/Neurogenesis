use super::*;
use crate::parts::Brain as _;
use crate::Life;

const INTER_EMA_ALPHA: f32 = 0.05;
const UTILIZATION_THRESHOLD: f32 = 0.03;

impl ActionRecord {
    pub(super) fn new(
        organism: &mut OrganismState,
        space: &Space,
        limits: &Limits,
        choice: &Choice,
    ) -> Self {
        Self {
            organism_id: organism.id,
            motors: organism.life.last_motors,
            moved: false,
            mouth_succeeded: false,
            reproduction_available: false,
            prey_in_reach: matches!(
                space.nearest_ahead(organism, limits.reach, limits.cos_squared()),
                Some(EntityId::Organism(_))
            ),
            meal: None,
            food_in_range: choice.food_in_range,
            age_turns: organism.age_turns,
            utilization: utilization(&mut organism.life),
            consumptions_count: organism.life.consumptions_count(),
            plant_consumptions_count: organism.life.plant_consumptions_count,
            prey_consumptions_count: organism.life.prey_consumptions_count,
        }
    }

    pub(super) fn ate(&mut self, kind: FoodKind, life: &Life) {
        self.meal = Some(kind);
        self.mouth_succeeded = true;
        self.consumptions_count = life.consumptions_count();
        self.plant_consumptions_count = life.plant_consumptions_count;
        self.prey_consumptions_count = life.prey_consumptions_count;
    }
}

fn utilization(life: &mut Life) -> f32 {
    let Some(network) = life.brain.network() else {
        return 0.0;
    };
    let activations = network.inter.iter().map(|n| n.neuron.activation.abs());
    let ema = &mut life.inter_ema;
    if ema.len() != network.inter.len() {
        ema.clear();
        ema.extend(activations);
    } else {
        for (ema, activation) in ema.iter_mut().zip(activations) {
            *ema = (1.0 - INTER_EMA_ALPHA) * *ema + INTER_EMA_ALPHA * activation;
        }
    }
    if ema.is_empty() {
        return 0.0;
    }
    let used = ema.iter().filter(|value| **value > UTILIZATION_THRESHOLD);
    used.count() as f32 / ema.len() as f32
}
