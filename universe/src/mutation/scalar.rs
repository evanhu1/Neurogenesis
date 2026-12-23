use super::*;
use rand::seq::IndexedMutRandom;

pub(super) fn mutate_synapse_weight<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    let Some(edge) = genome.brain.edges.choose_mut(rng) else {
        return;
    };
    let old = edge.weight;
    let candidate = if rng.random::<f32>() < SYNAPSE_WEIGHT_REPLACEMENT_RATE {
        sample_synapse_weight(rng)
    } else {
        constrain_weight(old * (SYNAPSE_WEIGHT_PERTURBATION_STDDEV * standard_normal(rng)).exp())
    };

    edge.weight = if candidate == old {
        let step = (SYNAPSE_WEIGHT_PERTURBATION_STDDEV * standard_normal(rng))
            .abs()
            .max(f32::EPSILON);
        let delta = if old.abs() == SYNAPSE_STRENGTH_MAX {
            -step
        } else {
            step
        };
        constrain_weight(old * delta.exp())
    } else {
        candidate
    };
}

pub(super) fn mutate_inter_bias<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    if let Some(gene) = genome.brain.inter.choose_mut(rng) {
        gene.bias = perturb_bias(gene.bias, rng);
    }
}

pub(super) fn mutate_action_bias<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    if let Some(bias) = genome.brain.action_biases.choose_mut(rng) {
        *bias = perturb_bias(*bias, rng);
    }
}

fn perturb_bias<R: Rng + ?Sized>(bias: f32, rng: &mut R) -> f32 {
    perturb_clamped(bias, BIAS_PERTURBATION_STDDEV, -BIAS_MAX, BIAS_MAX, rng)
}

pub(super) fn mutate_inter_update_rate<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    if let Some(gene) = genome.brain.inter.choose_mut(rng) {
        gene.log_time_constant = perturb_clamped(
            gene.log_time_constant,
            INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV,
            INTER_LOG_TIME_CONSTANT_MIN,
            INTER_LOG_TIME_CONSTANT_MAX,
            rng,
        );
    }
}
