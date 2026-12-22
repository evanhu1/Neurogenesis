use crate::space::{swept_distance_squared, Kind, Space, MAX_BODY_RADIUS};
use types::{MouthAction, OrganismState, SensoryReceptor, Vec3, VisionChannel, ORGANISM_RADIUS};

struct View {
    axis: Vec3,
    focus: f32,
    light: Vec3,
}

#[derive(Default)]
pub(crate) struct VisionScratch {
    views: Vec<View>,
}

pub(crate) fn encode_sensory_inputs(
    o: &mut OrganismState,
    space: &Space,
    scratch: &mut VisionScratch,
    reproduction_ready: bool,
) -> bool {
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let food_in_range = scan(o, space, scratch);
    #[cfg(feature = "profiling")]
    crate::profiling::record_brain_stage(
        crate::profiling::BrainStage::ScanAhead,
        started.elapsed(),
    );
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let contact = contact_ahead_signal(o, space);
    let recurrent = o.genome.topology.recurrent_inputs;
    let energy = energy_signal(o);
    let health = health_signal(o);
    let delta = ((o.energy - o.energy_at_last_sensing) / o.max_health.max(1.0)).tanh();
    o.energy_at_last_sensing = o.energy;
    for n in &mut o.brain.sensory {
        n.neuron.activation = match n.receptor {
            SensoryReceptor::Vision { receptor, channel } => {
                let light = scratch.views[receptor as usize].light;
                match channel {
                    VisionChannel::Red => light.x,
                    VisionChannel::Green => light.y,
                    VisionChannel::Blue => light.z,
                }
            }
            SensoryReceptor::ContactAhead => contact,
            SensoryReceptor::ReproductionReady => f32::from(reproduction_ready),
            SensoryReceptor::Energy => energy,
            SensoryReceptor::Health => health,
            SensoryReceptor::EnergyDelta => delta,
            SensoryReceptor::LastThrust if recurrent => o.last_motors.thrust,
            SensoryReceptor::LastMouth if recurrent => match o.last_motors.mouth {
                Some(MouthAction::Eat) => 1.0,
                Some(MouthAction::Attack) => -1.0,
                None => 0.0,
            },
            SensoryReceptor::LastThrust | SensoryReceptor::LastMouth => 0.0,
        };
    }
    #[cfg(feature = "profiling")]
    crate::profiling::record_brain_stage(
        crate::profiling::BrainStage::SensoryEncoding,
        started.elapsed(),
    );
    food_in_range
}

fn contact_ahead_signal(o: &OrganismState, space: &Space) -> f32 {
    let travel = o.facing.forward();
    f32::from(space.any_near(
        o.position,
        1.0 + ORGANISM_RADIUS + MAX_BODY_RADIUS,
        |b, offset, _| {
            if b.kind == Kind::Organism(o.id) {
                return false;
            }
            let radius = b.radius + ORGANISM_RADIUS;
            swept_distance_squared(offset, travel, space.width) <= radius * radius
        },
    ))
}

fn energy_signal(o: &OrganismState) -> f32 {
    let energy = o.energy.max(0.0);
    energy / (energy + o.max_health.max(1.0))
}

fn health_signal(o: &OrganismState) -> f32 {
    (o.health / o.max_health.max(1.0)).clamp(0.0, 1.0)
}

fn scan(o: &OrganismState, space: &Space, scratch: &mut VisionScratch) -> bool {
    let views = &mut scratch.views;
    views.clear();
    views.extend(o.genome.topology.visual_receptors.iter().map(|r| View {
        axis: o.facing.0 * r.axis,
        focus: r.focus,
        light: Vec3::ZERO,
    }));
    if views.is_empty() {
        return false;
    }
    let range = o.genome.topology.vision_distance as f32;
    let mut food_in_range = false;
    space.any_near(o.position, range, |b, offset, d2| {
        if b.kind == Kind::Organism(o.id) {
            return false;
        }
        food_in_range |= matches!(b.kind, Kind::Food(_));
        let distance = d2.sqrt();
        let direction = offset / distance.max(f32::EPSILON);
        let color = Vec3::new(b.color.r, b.color.g, b.color.b) * (1.0 - distance / range).powi(2);
        for view in views.iter_mut() {
            view.light += color * (view.focus * (view.axis.dot(direction) - 1.0)).exp();
        }
        false
    });
    for view in views {
        view.light /= view.light + Vec3::ONE;
    }
    food_in_range
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Body;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use types::{BrainState, FoodId, OrganismId, OrganismOrigin, Orientation, Quat};

    fn test_organism() -> OrganismState {
        let config = config::default_world_config();
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let genome = crate::genome::generate_seed_genome(&config.seed_genome_config, &mut rng);
        OrganismState::new(
            OrganismId(1),
            Vec3::new(1.0, 1.0, 1.0),
            Orientation(Quat::IDENTITY),
            OrganismOrigin::Founder,
            BrainState {
                sensory: Vec::new(),
                inter: Vec::new(),
                action: Vec::new(),
                synapse_count: 0,
                sensory_mean_activation: Vec::new(),
                inter_mean_activation: Vec::new(),
                action_mean_activation: Vec::new(),
                means_initialized: false,
            },
            genome,
        )
    }

    #[test]
    fn contact_ahead_detects_food_and_organisms() {
        let o = test_organism();
        let mut space = Space::new(&types::WorldConfig {
            world_width: 4,
            ..types::WorldConfig::test_fixture()
        });
        let food = Body {
            kind: Kind::Food(types::FoodId(0)),
            position: o.position + Vec3::X,
            radius: types::FOOD_RADIUS,
            color: types::PLANT_COLOR,
        };
        assert_eq!(contact_ahead_signal(&o, &space), 0.0);
        space.insert(food);
        assert_eq!(contact_ahead_signal(&o, &space), 1.0);
        space.remove(food.position, food.kind);
        let mut other = test_organism();
        other.id = OrganismId(2);
        other.position = food.position;
        space.insert(Body::organism(&other));
        assert_eq!(contact_ahead_signal(&o, &space), 1.0);
    }

    #[test]
    fn health_and_energy_signals_are_bounded() {
        let mut organism = test_organism();
        organism.health = 25.0;
        organism.max_health = 100.0;
        organism.energy = 100.0;

        assert_eq!(health_signal(&organism), 0.25);
        assert_eq!(energy_signal(&organism), 0.5);

        organism.health = 150.0;
        organism.energy = -5.0;
        assert_eq!(health_signal(&organism), 1.0);
        assert_eq!(energy_signal(&organism), 0.0);
    }

    #[test]
    fn focus_turns_an_ambient_receptor_into_a_directional_one() {
        let mut o = test_organism();
        o.genome.topology.vision_distance = 4;
        o.genome.topology.visual_receptors = [0.0, 1.0]
            .map(|focus| types::VisualReceptor {
                axis: Vec3::X,
                focus,
            })
            .to_vec();
        let read = |offset: Vec3| {
            let mut space = Space::new(&types::WorldConfig {
                world_width: 10,
                ..types::WorldConfig::test_fixture()
            });
            space.insert(Body {
                kind: Kind::Food(FoodId(0)),
                position: crate::space::wrap(o.position + offset, space.width),
                radius: types::FOOD_RADIUS,
                color: types::PLANT_COLOR,
            });
            let mut scratch = VisionScratch::default();
            assert!(scan(&o, &space, &mut scratch));
            [scratch.views[0].light, scratch.views[1].light]
        };
        let [ambient_ahead, focused_ahead] = read(Vec3::X * 2.0);
        let [ambient_behind, focused_behind] = read(Vec3::NEG_X * 2.0);
        assert_eq!(ambient_ahead, Vec3::new(0.0, 0.2, 0.0));
        assert_eq!(ambient_behind, ambient_ahead);
        assert_eq!(focused_ahead, ambient_ahead);
        assert!(focused_behind.y > 0.0 && focused_behind.y < 0.2 * focused_ahead.y);
    }
}
