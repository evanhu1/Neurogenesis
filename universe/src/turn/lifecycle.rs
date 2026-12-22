use super::*;
use crate::metabolism::organism_passive_metabolic_energy_cost;

impl Neurogenesis {
    pub(super) fn lifecycle_phase(&mut self, world: &mut World) {
        for organism in world.organisms_mut() {
            let cost = organism_passive_metabolic_energy_cost(&self.settings, organism);
            organism.energy -= cost;
        }
        let mut corpses = Vec::new();
        for idx in 0..world.organisms().len() {
            let organism = &world.organisms()[idx];
            if organism.energy <= 0.0 {
                world.kill(idx, Death::Starvation);
            } else if organism.age_turns >= u64::from(organism.genome.lifecycle.max_organism_age) {
                corpses.push((organism.position, organism.energy, organism.color));
                world.kill(idx, Death::Age);
            }
        }
        for (position, energy, color) in corpses {
            leave_corpse(world, position, energy, color);
        }
        world.clear_removed();
    }
}
