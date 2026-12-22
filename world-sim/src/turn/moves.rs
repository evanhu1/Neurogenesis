use super::*;

impl Simulation {
    /// Moves are simultaneous. A body cannot pass through a solid present
    /// at decision time, even if that body intends to leave. Resolve any
    /// remaining path conflicts by decreasing motor confidence, then ID.
    pub(super) fn resolve_moves(&mut self, intents: &[OrganismIntent]) -> Vec<MoveResolution> {
        let space = &self.space;
        let candidates = &mut self.turn_scratch.move_candidates;
        candidates.clear();
        candidates.extend(
            intents
                .iter()
                .filter(|i| i.action == ActionType::Forward)
                .map(|i| i.idx),
        );
        candidates.sort_unstable_by(|&i, &j| {
            intents[j]
                .confidence
                .total_cmp(&intents[i].confidence)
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
            let desired = intents[idx].travel;
            let to = wrap(from + desired, space.width);
            // Use the displacement to the representable endpoint so roundoff
            // cannot move a resting body past the swept collision check.
            let direct = to - from;
            let period = Vec3::splat(space.width);
            let travel = direct + ((desired - direct) / period).round() * period;
            let range = (2.0 + 2.0 * ORGANISM_RADIUS).max(1.0 + ORGANISM_RADIUS + space.max_radius)
                + 2.0 * f32::EPSILON * space.width;
            let blocked = space.any_near(from, range, |body, offset, _| {
                if !body.solid() || body.kind == Kind::Organism(o.id) {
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
