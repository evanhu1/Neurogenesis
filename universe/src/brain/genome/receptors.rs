use super::*;
use crate::{MAX_RECEPTOR_FOCUS, MAX_VISUAL_RECEPTORS};
use kernel::Vec3;
use rand::seq::IndexedMutRandom;

const FOCUS_PERTURBATION_STDDEV: f32 = 0.75;
const AXIS_PERTURBATION_STDDEV: f32 = 0.3;
const CHANNELS: u32 = SensoryReceptor::CHANNEL_COUNT;

fn perturb<R: Rng + ?Sized>(receptor: &mut VisualReceptor, rng: &mut R) {
    receptor.focus = perturb_clamped(
        receptor.focus,
        FOCUS_PERTURBATION_STDDEV,
        0.0,
        MAX_RECEPTOR_FOCUS,
        rng,
    );
    let step = Vec3::from_array(std::array::from_fn(|_| standard_normal(rng)));
    receptor.axis = (receptor.axis + AXIS_PERTURBATION_STDDEV * step)
        .try_normalize()
        .unwrap_or(receptor.axis);
}

pub(super) fn mutate_receptor<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    if let Some(receptor) = genome.topology.visual_receptors.choose_mut(rng) {
        perturb(receptor, rng);
    }
}

pub(super) fn mutate_add_receptor<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    let receptors = &mut genome.topology.visual_receptors;
    let count = receptors.len();
    if count >= MAX_VISUAL_RECEPTORS {
        return;
    }
    if count == 0 {
        receptors.push(VisualReceptor::default());
        return;
    }

    let source = rng.random_range(0..count);
    let mut copy = receptors[source];
    perturb(&mut copy, rng);
    receptors.push(copy);

    let first = SensoryReceptor::count(source);
    let shift = SensoryReceptor::count(count) - first;
    let edges = &mut genome.brain.edges;
    let start = edges.partition_point(|e| e.pre_neuron_id.0 < first);
    let end = edges.partition_point(|e| e.pre_neuron_id.0 < first + CHANNELS);
    let insert = edges.partition_point(|e| e.pre_neuron_id.0 < INTER_ID_BASE);
    let mut copies = Vec::with_capacity(end - start);
    for edge in &mut edges[start..end] {
        edge.weight = constrain_weight(edge.weight * 0.5);
        copies.push(SynapseGene {
            pre_neuron_id: NeuronId(edge.pre_neuron_id.0 + shift),
            ..*edge
        });
    }
    edges.splice(insert..insert, copies);
}

pub(super) fn mutate_remove_receptor<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    let receptors = &mut genome.topology.visual_receptors;
    if receptors.is_empty() {
        return;
    }
    let removed = rng.random_range(0..receptors.len());
    receptors.remove(removed);

    let first = SensoryReceptor::count(removed);
    genome.brain.edges.retain_mut(|edge| {
        let pre = &mut edge.pre_neuron_id.0;
        if (first..first + CHANNELS).contains(pre) {
            return false;
        }
        if (first..INTER_ID_BASE).contains(pre) {
            *pre -= CHANNELS;
        }
        true
    });
}
