use super::*;
use config::terrain_generation_policy;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use types::{TerrainBody, TerrainType};

impl Simulation {
    pub(crate) fn initialize_terrain(&mut self) {
        let policy = terrain_generation_policy();
        let width = self.space.width;
        let volume = width.powi(3);
        let rock_seed = self.seed ^ policy.terrain_seed_mix;
        let mut rocks = ChaCha8Rng::seed_from_u64(rock_seed);
        let field = Noise::new(rock_seed, width, self.config.terrain_noise_scale);
        // Sample independent floating-point centers in a periodic gradient
        // field. Overlapping spheres form continuous, impassable outcrops.
        if self.config.terrain_threshold < 1.0 {
            for _ in 0..(volume / 7.0).ceil() as usize {
                let position = sample_position(&mut rocks, width);
                let value = field.at(position);
                if value > self.config.terrain_threshold {
                    let radius = (0.7 + 3.0 * (value - self.config.terrain_threshold))
                        .min(1.8)
                        .min(width * 0.45);
                    self.add_terrain(position, radius, TerrainType::Mountain, &mut rocks);
                }
            }
        }

        if self.config.spike_density == 0.0 {
            return;
        }

        // Cluster hazards at the maxima of a second noise field. Budget
        // by volume, independent of founder count or the placement RNG.
        let seed = self.seed ^ policy.spike_seed_mix;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let spikes = Noise::new(seed, width, 0.13);
        let mut candidates = Vec::new();
        for _ in 0..(volume / 4.0).ceil() as usize {
            let position = sample_position(&mut rng, width);
            if !self.space.wall_at(position, 0.0) {
                candidates.push((spikes.at(position), position));
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut remaining = volume * self.config.spike_density;
        for (_, position) in candidates {
            if remaining <= 0.0 {
                break;
            }
            let radius = rng.random_range(0.75_f32..1.25).min(width * 0.45);
            self.add_terrain(position, radius, TerrainType::Spikes, &mut rng);
            remaining -= (4.0 / 3.0) * std::f32::consts::PI * radius.powi(3);
        }
    }

    fn add_terrain(
        &mut self,
        position: Vec3,
        radius: f32,
        terrain_type: TerrainType,
        rng: &mut ChaCha8Rng,
    ) {
        let t = TerrainBody {
            position,
            radius,
            terrain_type,
            visual: crate::jitter_visual_rgb_uniform(
                types::terrain_visual(terrain_type),
                rng,
                crate::TERRAIN_COLOR_JITTER,
            ),
        };
        self.space.insert(Body::terrain(self.terrain.len(), &t));
        self.terrain.push(t);
    }
}

/// Seamless 3D Perlin noise. The gradient lattice belongs to the *noise
/// function* only. No entity placement or collision is quantized to it.
pub(super) struct Noise {
    seed: u64,
    period: u32,
    scale: f32,
}

impl Noise {
    pub(super) fn new(seed: u64, width: f32, frequency: f32) -> Self {
        let period = (width * frequency).round().max(1.0) as u32;
        Self {
            seed,
            period,
            scale: period as f32 / width,
        }
    }

    pub(super) fn at(&self, position: Vec3) -> f32 {
        let v = position * self.scale;
        let base = v.floor();
        let d = v - base;
        let fade = d * d * d * (d * (d * 6.0 - Vec3::splat(15.0)) + Vec3::splat(10.0));
        let corner = |x: u32, y: u32, z: u32| {
            let i = (base.x as u32).wrapping_add(x) % self.period;
            let j = (base.y as u32).wrapping_add(y) % self.period;
            let k = (base.z as u32).wrapping_add(z) % self.period;
            let mut h = self.seed
                ^ u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(j).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ u64::from(k).wrapping_mul(0x94D0_49BB_1331_11EB);
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let g = (h ^ (h >> 31)) & 15;
            let p = d - Vec3::new(x as f32, y as f32, z as f32);
            let a = if g < 8 { p.x } else { p.y };
            let b = if g < 4 {
                p.y
            } else if g == 12 || g == 14 {
                p.x
            } else {
                p.z
            };
            (if g & 1 == 0 { a } else { -a }) + (if g & 2 == 0 { b } else { -b })
        };
        let lerp = |a: f32, b: f32, t: f32| a + t * (b - a);
        let line = |y, z| lerp(corner(0, y, z), corner(1, y, z), fade.x);
        let plane = |z| lerp(line(0, z), line(1, z), fade.y);
        (0.5 + 0.5 * lerp(plane(0), plane(1), fade.z)).clamp(0.0, 1.0)
    }
}
