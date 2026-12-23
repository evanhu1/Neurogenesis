use super::*;

impl Neurogenesis {
    pub(super) fn lifecycle_phase(&mut self, world: &mut World) {
        for organism in world.organisms_mut() {
            organism.energy -= organism.upkeep(&self.settings.organism);
        }
        let mut remains = Vec::new();
        for idx in 0..world.organisms().len() {
            let organism = &world.organisms()[idx];
            if organism.energy <= 0.0 {
                world.kill(idx);
                world.metrics.starvations_last_turn += 1;
            } else if organism.age_turns >= u64::from(organism.genome.body().max_organism_age) {
                remains.push((organism.position, organism.energy, organism.color));
                world.kill(idx);
                world.metrics.age_deaths_last_turn += 1;
            }
        }
        for (position, energy, color) in remains {
            leave_corpse(world, position, energy, color);
        }
        world.clear_removed();
    }
}

pub(super) fn leave_corpse(
    world: &mut World,
    position: Vec3,
    energy: f32,
    color: RgbColor,
) -> bool {
    let retained = Environment::remains(energy);
    if retained > 0.0 {
        world.place(position, retained, FoodKind::Corpse, color);
    }
    retained > 0.0
}
