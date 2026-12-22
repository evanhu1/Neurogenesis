use super::*;
use rand::seq::IndexedMutRandom;

pub(super) fn mutate_synapse_weight<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    let Some(edge) = genome.brain.edges.choose_mut(rng) else {
        return;
    };
    let old = edge.weight;
    let candidate = if rng.random::<f32>() < SYNAPSE_WEIGHT_REPLACEMENT_RATE {
        synapse_creation::sample_synapse_weight(0.5, rng)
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

const NEURON_PARAMETER_RATE: f32 = 0.8;

fn mutate_neuron_parameters<T, R: Rng + ?Sized>(
    values: &mut [T],
    rng: &mut R,
    mut mutate_one: impl FnMut(&mut T, &mut R),
) {
    if values.is_empty() {
        return;
    }

    let len = values.len();
    let mut mutated_any = false;
    for value in values.iter_mut() {
        if rng.random::<f32>() >= NEURON_PARAMETER_RATE {
            continue;
        }
        mutated_any = true;
        mutate_one(value, rng);
    }

    if !mutated_any {
        let idx = rng.random_range(0..len);
        mutate_one(&mut values[idx], rng);
    }
}

pub(super) fn mutate_inter_biases<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    mutate_neuron_parameters(&mut genome.brain.inter, rng, |gene, rng| {
        gene.bias = perturb_clamped(
            gene.bias,
            BIAS_PERTURBATION_STDDEV,
            -BIAS_MAX,
            BIAS_MAX,
            rng,
        );
    });
}

pub(super) fn mutate_action_biases<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    mutate_neuron_parameters(&mut genome.brain.action_biases, rng, |bias, rng| {
        *bias = perturb_clamped(*bias, BIAS_PERTURBATION_STDDEV, -BIAS_MAX, BIAS_MAX, rng);
    });
}

pub(super) fn mutate_inter_update_rates<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    mutate_neuron_parameters(&mut genome.brain.inter, rng, |gene, rng| {
        gene.log_time_constant = perturb_clamped(
            gene.log_time_constant,
            INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV,
            INTER_LOG_TIME_CONSTANT_MIN,
            INTER_LOG_TIME_CONSTANT_MAX,
            rng,
        );
    });
}

pub(crate) fn inter_alpha_from_log_time_constant(log_time_constant: f32) -> f32 {
    let clamped_log_time_constant =
        log_time_constant.clamp(INTER_LOG_TIME_CONSTANT_MIN, INTER_LOG_TIME_CONSTANT_MAX);
    let time_constant = clamped_log_time_constant
        .exp()
        .clamp(INTER_TIME_CONSTANT_MIN, INTER_TIME_CONSTANT_MAX);
    1.0 - (-1.0 / time_constant).exp()
}
