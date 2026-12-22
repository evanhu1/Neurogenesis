use super::*;

impl Simulation {
    pub(super) fn resolve_moves(&mut self, decisions: &[Decision]) -> Vec<MoveResolution> {
        let space = &self.space;
        let candidates = &mut self.turn_scratch.move_candidates;
        candidates.clear();
        candidates
            .extend((0..decisions.len()).filter(|&i| self.organisms[i].last_motors.thrust > 0.0));
        candidates.sort_unstable_by(|&i, &j| {
            self.organisms[j]
                .last_motors
                .thrust
                .total_cmp(&self.organisms[i].last_motors.thrust)
                .then_with(|| self.organisms[i].id.cmp(&self.organisms[j].id))
        });

        let accepted = &mut self.turn_scratch.accepted_motion;
        accepted.clear();
        accepted.resize(self.organisms.len(), Vec3::ZERO);
        let mut resolutions = std::mem::take(&mut self.turn_scratch.move_resolutions);
        resolutions.clear();
        for &idx in candidates.iter() {
            let o = &self.organisms[idx];
            let from = o.position;
            let desired = decisions[idx].travel;
            let to = wrap(from + desired, space.width);
            if to == from {
                continue;
            }
            let direct = to - from;
            let period = Vec3::splat(space.width);
            let travel = direct + ((desired - direct) / period).round() * period;
            let range = 2.0 + 2.0 * ORGANISM_RADIUS + 2.0 * f32::EPSILON * space.width;
            let blocked = space.any_near(from, range, |body, offset, _| {
                if body.kind == Kind::Organism(o.id) {
                    return false;
                }
                let clearance = (body.radius + ORGANISM_RADIUS).powi(2);
                let collision =
                    |relative| swept_distance_squared(offset, relative, space.width) < clearance;
                if collision(travel) {
                    return true;
                }
                if let Kind::Organism(id) = body.kind {
                    let other = accepted
                        [organism_index_by_id(&self.organisms, id).expect("indexed organism")];
                    if other != Vec3::ZERO && collision(travel - other) {
                        return true;
                    }
                }
                false
            });
            if !blocked {
                accepted[idx] = travel;
                resolutions.push(MoveResolution {
                    actor_idx: idx,
                    actor_id: o.id,
                    from,
                    to,
                });
            }
        }
        resolutions
    }
}
