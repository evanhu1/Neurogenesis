use kernel::RgbColor;
use universe::{hue, OrganismState};

const SAMPLE: usize = 1_000;
const APART: f32 = 0.3;

fn likeness(one: RgbColor, other: RgbColor) -> f64 {
    let apart = (one.r - other.r).abs() + (one.g - other.g).abs() + (one.b - other.b).abs();
    1.0 / (1.0 + f64::from(apart / APART).powi(2))
}

pub fn variety(living: &[OrganismState]) -> f64 {
    let sample = living.iter().step_by(living.len().div_ceil(SAMPLE).max(1));
    let ways: Vec<_> = sample
        .map(|o| (o.color, hue(o.life.motors.mouth)))
        .collect();
    let alike = |&(scent, mouth): &(RgbColor, RgbColor)| {
        let ways = ways.iter();
        ways.map(|way| likeness(scent, way.0) * likeness(mouth, way.1))
            .sum::<f64>()
    };
    let pairs = (ways.len() * ways.len()) as f64;
    pairs / ways.iter().map(alike).sum::<f64>().max(1.0)
}
