use super::*;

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
        if !space.blocked(position, ORGANISM_RADIUS) {
            return Some(position);
        }
    }
    None
}

impl Neurogenesis {
    pub fn reproduction_ready(&self, world: &World, organism: &OrganismState) -> bool {
        birth_site(organism, world.space(), self.settings.motor_energy_cost).is_some()
    }
}
