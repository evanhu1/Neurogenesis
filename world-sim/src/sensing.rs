//! Egocentric spherical vision. An object between two preferred directions
//! still stimulates a receptor. Each field aims through its nearest apparent
//! object, then resolves actual ray/sphere intersections front to back.
use crate::space::{swept_distance_squared, Kind, Space};
use types::{
    ActionType, OrganismState, SensoryReceptor, Vec3, VisionChannel, VisionSector,
    VisualProperties, ORGANISM_RADIUS,
};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ColorSignal {
    red: f32,
    green: f32,
    blue: f32,
    shape: f32,
}

impl ColorSignal {
    fn channel(self, channel: VisionChannel) -> f32 {
        match channel {
            VisionChannel::Red => self.red,
            VisionChannel::Green => self.green,
            VisionChannel::Blue => self.blue,
            VisionChannel::Shape => self.shape,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ScanResult {
    color: ColorSignal,
    food_visible: bool,
}

struct Candidate {
    local: Vec3,
    radius_squared: f32,
    distance_squared: f32,
    strength: f32,
    visual: VisualProperties,
    kind: Kind,
}

#[derive(Default)]
pub(crate) struct VisionScratch {
    candidates: Vec<Candidate>,
    hits: Vec<(f32, usize)>,
}

pub(crate) fn encode_sensory_inputs(
    o: &mut OrganismState,
    space: &Space,
    scratch: &mut VisionScratch,
    reproduction_ready: bool,
) -> [bool; VisionSector::COUNT] {
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let readings = scan(o, space, scratch);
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
            SensoryReceptor::Vision { sector, channel } => {
                readings[sector as usize].color.channel(channel)
            }
            SensoryReceptor::ContactAhead => contact,
            SensoryReceptor::ReproductionReady => f32::from(reproduction_ready),
            SensoryReceptor::Energy => energy,
            SensoryReceptor::Health => health,
            SensoryReceptor::EnergyDelta => delta,
            SensoryReceptor::LastActionForward => {
                f32::from(recurrent && o.last_action_taken == ActionType::Forward)
            }
            SensoryReceptor::LastActionEat => {
                f32::from(recurrent && o.last_action_taken == ActionType::Eat)
            }
        };
    }
    #[cfg(feature = "profiling")]
    crate::profiling::record_brain_stage(
        crate::profiling::BrainStage::SensoryEncoding,
        started.elapsed(),
    );
    readings.map(|s| s.food_visible)
}

fn contact_ahead_signal(o: &OrganismState, space: &Space) -> f32 {
    let travel = o.facing.forward();
    f32::from(space.any_near(
        o.position,
        1.0 + ORGANISM_RADIUS + space.max_radius,
        |b, offset, _| {
            if b.kind == Kind::Organism(o.id) {
                return false;
            }
            let radius = if b.solid() {
                b.radius + ORGANISM_RADIUS
            } else {
                b.radius
            };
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

fn scan(
    o: &OrganismState,
    space: &Space,
    scratch: &mut VisionScratch,
) -> [ScanResult; VisionSector::COUNT] {
    let range = o.genome.topology.vision_distance as f32;
    let inverse = o.facing.0.conjugate();
    let mut nearest = [None::<(f32, Kind, Vec3)>; VisionSector::COUNT];
    scratch.candidates.clear();
    space.any_near(o.position, range + space.max_radius, |b, offset, d2| {
        if b.kind == Kind::Organism(o.id) || d2 > (range + b.radius).powi(2) {
            return false;
        }
        let local = inverse * offset;
        // A center behind the eye can only occlude a forward ray if its
        // sphere crosses the eye plane.
        if local.x < -b.radius {
            return false;
        }
        let distance = d2.sqrt();
        let depth = distance - b.radius;
        if let Some(sector) = VisionSector::for_direction(local, space.vision_cos_sq) {
            let field = &mut nearest[sector as usize];
            if field.is_none_or(|(best, kind, _)| (depth, b.kind) < (best, kind)) {
                *field = Some((depth, b.kind, local));
            }
        }
        scratch.candidates.push(Candidate {
            local,
            distance_squared: d2,
            radius_squared: b.radius * b.radius,
            // Preserve the full-strength first stride for food and animals.
            // A wide outcrop can enter the field before its centre is in range.
            strength: ((range + b.radius.max(1.0) - distance) / range).clamp(0.0, 1.0),
            visual: b.visual,
            kind: b.kind,
        });
        false
    });
    std::array::from_fn(|index| {
        let direction = nearest[index].map_or_else(
            || field_axis(VisionSector::ALL[index], space.peripheral_axis),
            |(_, _, offset)| offset.normalize(),
        );
        scan_ray(direction, range, scratch)
    })
}

/// Empty fields still see the limbs of large, off-center objects.
fn field_axis(sector: VisionSector, (radius, forward): (f32, f32)) -> Vec3 {
    use VisionSector::*;
    let diagonal = radius * std::f32::consts::FRAC_1_SQRT_2;
    let (up, right) = match sector {
        Forward => return Vec3::X,
        Right => (0.0, radius),
        UpRight => (diagonal, diagonal),
        Up => (radius, 0.0),
        UpLeft => (diagonal, -diagonal),
        Left => (0.0, -radius),
        DownLeft => (-diagonal, -diagonal),
        Down => (-radius, 0.0),
        DownRight => (-diagonal, diagonal),
    };
    Vec3::new(forward, up, right)
}

fn scan_ray(direction: Vec3, range: f32, scratch: &mut VisionScratch) -> ScanResult {
    let VisionScratch { candidates, hits } = scratch;
    hits.clear();
    for (index, c) in candidates.iter().enumerate() {
        let along = direction.dot(c.local);
        let discriminant = c.radius_squared - (c.distance_squared - along * along);
        if discriminant < 0.0 || (along < 0.0 && c.distance_squared > c.radius_squared) {
            continue;
        }
        let depth = (along - discriminant.sqrt()).max(0.0);
        if depth <= range {
            hits.push((depth, index));
        }
    }
    hits.sort_unstable_by(|&(a, i), &(b, j)| {
        a.total_cmp(&b)
            .then_with(|| candidates[i].kind.cmp(&candidates[j].kind))
    });
    let mut result = ScanResult::default();
    let mut visibility = 1.0;
    for &(_, index) in hits.iter() {
        let c = &candidates[index];
        let v = c.visual;
        let contribution = visibility * c.strength * v.opacity;
        result.food_visible |= matches!(c.kind, Kind::Food(_)) && contribution > 0.0;
        result.color.red += v.r * contribution;
        result.color.green += v.g * contribution;
        result.color.blue += v.b * contribution;
        result.color.shape += v.shape * contribution;
        visibility *= 1.0 - v.opacity;
        if visibility <= f32::EPSILON {
            break;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Body;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use types::{BrainState, FoodId, OrganismId, Orientation, Quat, SpeciesId};

    fn test_organism() -> OrganismState {
        let config = config::default_world_config();
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let genome = crate::genome::generate_seed_genome(&config.seed_genome_config, &mut rng);
        let max_health = genome.lifecycle.body_mass as f32;
        OrganismState::new(
            OrganismId(1),
            SpeciesId(1),
            Vec3::new(1.0, 1.0, 1.0),
            0,
            0,
            Orientation(Quat::IDENTITY),
            max_health,
            max_health,
            max_health,
            0.0,
            0,
            0,
            0,
            0,
            types::ActionType::Idle,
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
    fn contact_ahead_detects_spikes_and_occupants() {
        let o = test_organism();
        let mut space = Space::new(&types::WorldConfig {
            world_width: 4,
            ..types::WorldConfig::test_fixture()
        });
        let mut obstacle = Body {
            kind: Kind::Mountain(0),
            position: o.position + Vec3::X,
            radius: 0.4,
            visual: VisualProperties::default(),
        };
        assert_eq!(contact_ahead_signal(&o, &space), 0.0);
        space.insert(obstacle);
        assert_eq!(contact_ahead_signal(&o, &space), 1.0);
        space.remove(obstacle.position, obstacle.kind);
        obstacle.kind = Kind::Spikes(0);
        space.insert(obstacle);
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
    fn scan_ray_accumulates_translucent_hits_along_ray() {
        let mut o = test_organism();
        o.genome.topology.vision_distance = 4;
        let mut space = Space::new(&types::WorldConfig {
            world_width: 5,
            ..types::WorldConfig::test_fixture()
        });
        let food_0_visual = VisualProperties {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            opacity: 0.5,
            shape: 0.0,
        };
        let food_1_visual = VisualProperties {
            r: 0.0,
            g: 0.0,
            b: 1.0,
            opacity: 0.25,
            shape: 0.0,
        };

        for (i, visual) in [food_0_visual, food_1_visual].into_iter().enumerate() {
            space.insert(Body {
                kind: Kind::Food(FoodId(i as u64)),
                position: o.position + Vec3::X * (1.0 + i as f32),
                radius: types::FOOD_RADIUS,
                visual,
            });
        }
        let scan = scan(&o, &space, &mut VisionScratch::default())[VisionSector::Forward as usize];
        assert!(scan.food_visible);
        // Food(0) at distance 1: signal=1.0, vis=1.0, opacity=0.5 → red += 0.5, vis *= 0.5 → 0.5
        // Food(1) at distance 2: signal=0.75, vis=0.5, opacity=0.25 → blue += 0.09375, vis *= 0.75 → 0.375
        assert_eq!(
            scan.color,
            ColorSignal {
                red: 0.5,
                green: 0.0,
                blue: 0.09375,
                shape: 0.0,
            }
        );
    }
}
