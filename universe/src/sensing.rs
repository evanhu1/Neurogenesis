use crate::parts::Genome as _;
use crate::OrganismState;
use kernel::{vectorized, EntityId, Nearby, Space, Vec3};

#[derive(Default)]
pub(crate) struct VisionScratch {
    pub(crate) sight: Vec<Vec3>,
    nearby: Nearby,
    gains: Vec<f32>,
}

pub(crate) fn look(
    o: &OrganismState,
    space: &Space,
    range: f32,
    scratch: &mut VisionScratch,
) -> bool {
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let food_in_range = scan(o, space, range, scratch);
    #[cfg(feature = "profiling")]
    crate::profiling::record_brain_stage(
        crate::profiling::BrainStage::ScanAhead,
        started.elapsed(),
    );
    food_in_range
}

pub(crate) fn energy_signal(o: &OrganismState) -> f32 {
    let energy = o.energy.max(0.0);
    energy / (energy + o.life.max_health.max(1.0))
}

pub(crate) fn health_signal(o: &OrganismState) -> f32 {
    (o.life.health / o.life.max_health.max(1.0)).clamp(0.0, 1.0)
}

vectorized! {
    fn scan(o: &OrganismState, space: &Space, range: f32, scratch: &mut VisionScratch) -> bool {
        let receptors = o.genome.receptors();
        let sight = &mut scratch.sight;
        sight.clear();
        if receptors.is_empty() {
            return false;
        }
        let nearby = &mut scratch.nearby;
        space.gather(o.position, range, EntityId::Organism(o.id), nearby);
        let count = nearby.count;
        let [xs, ys, zs] = nearby.offsets.each_mut().map(|c| &mut c[..count]);
        let [rs, gs, bs] = nearby.colors.each_mut().map(|c| &mut c[..count]);
        let distances = &nearby.distances[..count];
        for i in 0..count {
            let divisor = distances[i].max(f32::EPSILON);
            xs[i] /= divisor;
            ys[i] /= divisor;
            zs[i] /= divisor;
            let falloff = (1.0 - distances[i] / range).powi(2);
            rs[i] *= falloff;
            gs[i] *= falloff;
            bs[i] *= falloff;
        }
        let gains = &mut scratch.gains;
        if gains.len() < count {
            gains.resize(count, 0.0);
        }
        let gains = &mut gains[..count];
        let mut ambient = None;
        for receptor in receptors {
            let focus = receptor.focus;
            let light = if focus == 0.0 {
                *ambient.get_or_insert_with(|| {
                    let mut light = Vec3::ZERO;
                    for i in 0..count {
                        light += Vec3::new(rs[i], gs[i], bs[i]);
                    }
                    light
                })
            } else {
                let axis = o.facing.0 * receptor.axis;
                for i in 0..count {
                    let along = axis.x * xs[i] + axis.y * ys[i] + axis.z * zs[i];
                    gains[i] = focus * (along - 1.0);
                }
                for gain in gains.iter_mut() {
                    *gain = gain.exp();
                }
                let mut light = Vec3::ZERO;
                for i in 0..count {
                    light += Vec3::new(rs[i], gs[i], bs[i]) * gains[i];
                }
                light
            };
            sight.push(light / (light + Vec3::ONE));
        }
        nearby.item
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::PLANT_COLOR;
    use crate::parts::FoodKind;
    use crate::tests::support::{configure_sim, make_single_action_organism, stable_test_config};
    use crate::{Genome, Settings, Simulation, VisualReceptor};
    use kernel::{wrap, Orientation, Quat};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn test_organism() -> OrganismState {
        let facing = Orientation(Quat::IDENTITY);
        let mut organism = make_single_action_organism(1, Vec3::ONE, facing, None, 0.0, 300.0);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        organism.genome = Genome::founder(&Settings::default().genome, &mut rng);
        organism
    }

    #[test]
    fn health_and_energy_signals_are_bounded() {
        let mut organism = test_organism();
        organism.life.health = 25.0;
        organism.life.max_health = 100.0;
        organism.energy = 100.0;

        assert_eq!(health_signal(&organism), 0.25);
        assert_eq!(energy_signal(&organism), 0.5);

        organism.life.health = 150.0;
        organism.energy = -5.0;
        assert_eq!(health_signal(&organism), 1.0);
        assert_eq!(energy_signal(&organism), 0.0);
    }

    #[test]
    fn focus_turns_an_ambient_receptor_into_a_directional_one() {
        let mut o = test_organism();
        o.genome.topology.visual_receptors = [0.0, 1.0]
            .map(|focus| VisualReceptor {
                axis: Vec3::X,
                focus,
            })
            .to_vec();
        let read = |offset: Vec3| {
            let mut sim =
                Simulation::new(stable_test_config(), 0).expect("simulation should initialize");
            configure_sim(&mut sim, vec![o.clone()]);
            let (_, world) = sim.parts_mut();
            let position = wrap(o.position + offset, world.width());
            world.place(position, 1.0, FoodKind::Plant, PLANT_COLOR);
            let mut scratch = VisionScratch::default();
            assert!(scan(&o, world.space(), 4.0, &mut scratch));
            [scratch.sight[0], scratch.sight[1]]
        };
        let [ambient_ahead, focused_ahead] = read(Vec3::X * 2.0);
        let [ambient_behind, focused_behind] = read(Vec3::NEG_X * 2.0);
        assert_eq!(ambient_ahead, Vec3::new(0.0, 0.2, 0.0));
        assert_eq!(ambient_behind, ambient_ahead);
        assert_eq!(focused_ahead, ambient_ahead);
        assert!(focused_behind.y > 0.0 && focused_behind.y < 0.2 * focused_ahead.y);
    }
}
