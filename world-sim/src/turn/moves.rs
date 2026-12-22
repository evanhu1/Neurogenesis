use super::*;
use crate::space::vectorized;

pub(super) fn travel(from: Vec3, to: Vec3, desired: Vec3, width: f32) -> Vec3 {
    let direct = to - from;
    let period = Vec3::splat(width);
    direct + ((desired - direct) / period).round() * period
}

impl Simulation {
    pub(super) fn resolve_moves(&mut self, decisions: &[Decision]) -> Vec<MoveResolution> {
        self.plot_courses(decisions);
        let TurnScratch {
            courses,
            move_candidates: candidates,
            accepted,
            move_resolutions,
            ..
        } = &mut self.turn_scratch;
        candidates.clear();
        candidates.extend(
            courses
                .iter()
                .enumerate()
                .filter(|(_, course)| course.clear)
                .map(|(idx, _)| (decisions[idx].thrust, idx)),
        );
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        accepted.clear();
        accepted.resize(decisions.len(), false);
        let mut resolutions = std::mem::take(move_resolutions);
        resolutions.clear();
        for &(_, idx) in candidates.iter() {
            if courses[idx].rivals.iter().any(|&rival| accepted[rival]) {
                continue;
            }
            accepted[idx] = true;
            let o = &self.organisms[idx];
            resolutions.push(MoveResolution {
                actor_id: o.id,
                from: o.position,
                to: decisions[idx].to,
            });
        }
        resolutions
    }

    fn plot_courses(&mut self, decisions: &[Decision]) {
        let TurnScratch { ids, courses, .. } = &mut self.turn_scratch;
        let organisms = &self.organisms[..decisions.len()];
        ids.clear();
        ids.extend(organisms.iter().map(|o| o.id));
        let (ids, space) = (&*ids, &self.space);
        decisions
            .par_iter()
            .enumerate()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map(|(idx, decision)| match decision.travel {
                Some(travel) => {
                    plot_course(idx, organisms[idx].position, travel, decisions, ids, space)
                }
                None => Course::default(),
            })
            .collect_into_vec(courses);
    }
}

vectorized! {
    fn plot_course(
        idx: usize,
        from: Vec3,
        travel: Vec3,
        decisions: &[Decision],
        ids: &[OrganismId],
        space: &Space,
    ) -> Course {
        let slack = 2.0 * f32::EPSILON * space.width;
        let range = (travel.length() + 1.001).min(2.0) + 2.0 * ORGANISM_RADIUS + slack;
        let thrust = decisions[idx].thrust;
        let mut rivals = Vec::new();
        let blocked = space.any_near(from, range, |body, offset, _| {
            if body.kind == Kind::Organism(ids[idx]) {
                return false;
            }
            let clearance = (body.radius + ORGANISM_RADIUS).powi(2);
            let collision =
                |relative| swept_distance_squared(offset, relative, space.width) < clearance;
            if collision(travel) {
                return true;
            }
            if let Kind::Organism(id) = body.kind {
                if let Ok(rival) = ids.binary_search(&id) {
                    let other = &decisions[rival];
                    let moves_first = other.thrust > thrust || (other.thrust == thrust && rival < idx);
                    if moves_first && other.travel.is_some_and(|t| collision(travel - t)) {
                        rivals.push(rival);
                    }
                }
            }
            false
        });
        Course {
            clear: !blocked,
            rivals,
        }
    }
}
