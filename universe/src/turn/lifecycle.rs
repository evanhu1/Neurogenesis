use super::*;

impl Neurogenesis {
    pub(super) fn lifecycle_phase(&mut self, world: &mut World) {
        let sunlight = Environment::sunlight(&self.settings.environment, world.turn());
        for organism in world.organisms_mut() {
            organism.digest();
            organism.burn(sunlight.at(organism.position));
            organism.energy -= organism.upkeep(&self.settings.organism);
        }
        let mut remains = Vec::new();
        for idx in 0..world.organisms().len() {
            let organism = &world.organisms()[idx];
            let starved = organism.energy <= 0.0;
            let burned = organism.life.health <= 0.0;
            let old = organism.age_turns >= u64::from(organism.genome.body().max_organism_age);
            if !starved && !burned && !old {
                continue;
            }
            remains.push((organism.position, organism.flesh(), organism.color));
            world.kill(idx);
            if burned {
                world.metrics.sunburns_last_turn += 1;
            } else if starved {
                world.metrics.starvations_last_turn += 1;
            } else {
                world.metrics.age_deaths_last_turn += 1;
            }
        }
        for (position, flesh, color) in remains {
            leave_corpse(world, position, flesh, color);
        }
        world.clear_removed();
    }
}

pub(super) fn leave_corpse(world: &mut World, position: Vec3, flesh: f32, color: RgbColor) -> bool {
    let retained = Environment::remains(flesh);
    if retained > 0.0 {
        world.place(position, retained, FoodKind::Corpse, color);
    }
    retained > 0.0
}
