use super::*;
use kernel::vectorized;

pub(super) fn travel(from: Vec3, to: Vec3, desired: Vec3, width: f32) -> Vec3 {
    let direct = to - from;
    let period = Vec3::splat(width);
    direct + ((desired - direct) / period).round() * period
}

fn sweep(travel: Vec3, width: f32) -> f32 {
    let slack = 2.0 * f32::EPSILON * width;
    (travel.length() + 1.001).min(2.0) + 2.0 * ORGANISM_RADIUS + slack
}

fn apart(from: Vec3, to: Vec3, width: f32) -> f32 {
    let direct = to - from;
    (direct - (direct / width).round() * width).length()
}

impl Neurogenesis {
    pub(super) fn resolve_moves(&mut self, world: &World, decisions: &[Decision]) {
        self.plot_courses(world, decisions);
        let TurnScratch {
            courses,
            move_candidates: candidates,
            accepted,
            ..
        } = &mut self.scratch;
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
        for &(_, idx) in candidates.iter() {
            if courses[idx].rivals.iter().any(|&rival| accepted[rival]) {
                continue;
            }
            accepted[idx] = true;
        }
    }

    fn plot_courses(&mut self, world: &World, decisions: &[Decision]) {
        let TurnScratch {
            ids,
            courses,
            nerves,
            ..
        } = &mut self.scratch;
        let organisms = &world.organisms()[..decisions.len()];
        ids.clear();
        ids.extend(organisms.iter().map(|o| o.id));
        let (ids, space, newborns) = (&*ids, world.space(), world.newborns());
        decisions
            .par_iter()
            .zip(nerves.traces())
            .enumerate()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map(|(idx, (decision, traces))| {
                let Some(travel) = decision.travel else {
                    return Course::default();
                };
                let from = organisms[idx].position;
                let range = sweep(travel, space.width);
                let beside = |position| apart(from, position, space.width) <= range;
                if traces.alone_within(range) && !newborns.iter().any(|n| beside(n.position)) {
                    return Course {
                        clear: true,
                        rivals: Vec::new(),
                    };
                }
                plot_course(idx, from, travel, decisions, ids, space)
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
        let range = sweep(travel, space.width);
        let thrust = decisions[idx].thrust;
        let mut rivals = Vec::new();
        let blocked = space.any_near(from, range, |body, offset, _| {
            if body.kind == EntityId::Organism(ids[idx]) {
                return false;
            }
            let clearance = (body.radius + ORGANISM_RADIUS).powi(2);
            let collision =
                |relative| swept_distance_squared(offset, relative, space.width) < clearance;
            if collision(travel) {
                return true;
            }
            if let EntityId::Organism(id) = body.kind {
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
