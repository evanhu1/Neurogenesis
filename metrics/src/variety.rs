use kernel::Vec3;
use universe::OrganismState;

const SAMPLE: usize = 1_000;
const APART: f32 = 0.3;

fn likeness(one: Vec3, other: Vec3) -> f64 {
    let apart = (one - other).abs().element_sum();
    1.0 / (1.0 + f64::from(apart / APART).powi(2))
}

pub fn variety(living: &[OrganismState]) -> f64 {
    let sample = living.iter().step_by(living.len().div_ceil(SAMPLE).max(1));
    let ways: Vec<_> = sample.map(|o| (o.genome.skin, o.genome.mouth)).collect();
    let alike = |&(skin, mouth): &(Vec3, Vec3)| {
        let ways = ways.iter();
        ways.map(|way| likeness(skin, way.0) * likeness(mouth, way.1))
            .sum::<f64>()
    };
    let pairs = (ways.len() * ways.len()) as f64;
    pairs / ways.iter().map(alike).sum::<f64>().max(1.0)
}
