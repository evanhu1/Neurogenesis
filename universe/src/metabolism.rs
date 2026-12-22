use crate::{Life, OrganismState, Settings};

const BODY_MASS_METABOLIC_EXPONENT: f32 = 0.75;

pub(crate) fn refresh_base_metabolic_cost(life: &mut Life, body_mass_metabolic_cost_coeff: f32) {
    life.base_metabolic_cost = base_metabolic_cost(life, body_mass_metabolic_cost_coeff);
}

pub(crate) fn organism_passive_metabolic_energy_cost(
    settings: &Settings,
    organism: &OrganismState,
) -> f32 {
    const HOMEOSTATIC_THRESHOLD: f32 = 5.0;
    let factor = if organism.energy >= HOMEOSTATIC_THRESHOLD {
        1.0
    } else {
        0.5 + 0.5 * (organism.energy.max(0.0) / HOMEOSTATIC_THRESHOLD)
    };
    settings.passive_metabolism_cost_per_unit * organism.life.base_metabolic_cost * factor
}

fn base_metabolic_cost(life: &Life, body_mass_metabolic_cost_coeff: f32) -> f32 {
    let inter_neuron_count = life.brain.inter.len() as f32;
    let sensory_neuron_count = life.brain.sensory.len() as f32;
    let body_mass_cost_units =
        body_mass_metabolic_cost_units(life.max_health, body_mass_metabolic_cost_coeff);
    inter_neuron_count + sensory_neuron_count + body_mass_cost_units
}

fn body_mass_metabolic_cost_units(max_health: f32, coeff: f32) -> f32 {
    if coeff <= 0.0 {
        return 0.0;
    }
    coeff * max_health.max(0.0).powf(BODY_MASS_METABOLIC_EXPONENT)
}
