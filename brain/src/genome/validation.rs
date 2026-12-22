use super::*;

pub fn valid_genome(genome: &OrganismGenome) -> bool {
    let brain = &genome.brain;
    let color = genome.lifecycle.body_color;
    let plasticity = &genome.plasticity;
    let n = brain.inter.len();
    let receptors = &genome.topology.visual_receptors;
    let sensory = SensoryReceptor::count(receptors.len());
    brain.inter.len() <= MAX_INTER_NEURONS as usize
        && receptors.len() <= types::MAX_VISUAL_RECEPTORS
        && receptors
            .iter()
            .all(|r| r.axis.is_normalized() && (0.0..=types::MAX_RECEPTOR_FOCUS).contains(&r.focus))
        && (types::MIN_VISION_DISTANCE..=types::MAX_VISION_DISTANCE)
            .contains(&genome.topology.vision_distance)
        && (types::MIN_BODY_MASS..=types::MAX_BODY_MASS).contains(&genome.lifecycle.body_mass)
        && genome.lifecycle.max_organism_age > 0
        && [color.r, color.g, color.b]
            .iter()
            .all(|c| (0.0..=1.0).contains(c))
        && (0.0..=1.0).contains(&plasticity.eligibility_retention)
        && plasticity.hebb_eta_gain.is_finite()
        && plasticity.hebb_eta_gain >= 0.0
        && brain
            .inter
            .iter()
            .all(|gene| gene.bias.is_finite() && gene.log_time_constant.is_finite())
        && brain.action_biases.iter().all(|bias| bias.is_finite())
        && brain
            .edges
            .windows(2)
            .all(|pair| pair[0].key() < pair[1].key())
        && brain.edges.iter().all(|edge| {
            let (pre, post) = edge.key();
            (pre.0 < sensory || pre.inter_index(n).is_some())
                && (post.inter_index(n).is_some() || post.action_index().is_some())
                && (SYNAPSE_STRENGTH_MIN..=SYNAPSE_STRENGTH_MAX).contains(&edge.weight.abs())
        })
}
