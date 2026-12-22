use super::*;

/// One full body mass of energy (net of the action fee) can support two
/// half shares. Prefer the rear and try the other directions in body space.
/// The parent may be at any position and orientation, including across a seam.
pub(super) fn birth_site(parent: &OrganismState, space: &Space, cost: f32) -> Option<Vec3> {
    if parent.energy - cost < parent.genome.lifecycle.body_mass as f32 {
        return None;
    }
    for local in [
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::X,
    ] {
        let offset = parent.facing.0 * local;
        let position = wrap(parent.position + offset, space.width);
        if !space.blocked(position, ORGANISM_RADIUS)
            && !space.crosses_rock(parent.position, offset, ORGANISM_RADIUS)
        {
            return Some(position);
        }
    }
    None
}

impl Simulation {
    /// Whether the current energy balance and surroundings permit a split.
    pub fn reproduction_ready(&self, organism: &OrganismState) -> bool {
        birth_site(organism, &self.space, self.config.move_action_energy_cost).is_some()
    }

    /// No other action can claim the site between sampling and insertion.
    pub(super) fn split(&mut self, idx: usize, position: Vec3) -> ReproductionEvent {
        let share = self.organisms[idx].energy * 0.5;
        let child_id = self
            .spawn_offspring(idx, position, share)
            .expect("birth site was just checked");
        let parent = &mut self.organisms[idx];
        parent.energy = share;
        parent.reproductions_count += 1;
        ReproductionEvent {
            parent_id: parent.id,
            parent_species_id: parent.species_id,
            parent_age_turns: parent.age_turns,
            parent_generation: parent.generation,
            investment_energy: share,
            parent_energy_after_event: share,
            child_id,
        }
    }
}
