use super::*;

pub(super) fn valid(genome: &OrganismGenome) -> bool {
    let brain = &genome.brain;
    let scent = genome.lifecycle.scent;
    let plasticity = &genome.plasticity;
    let n = brain.inter.len();
    brain.inter.len() <= MAX_INTER_NEURONS as usize
        && (MIN_BODY_MASS..=MAX_BODY_MASS).contains(&genome.lifecycle.body_mass)
        && genome.lifecycle.max_organism_age > 0
        && [scent.r, scent.g, scent.b, genome.lifecycle.diet]
            .iter()
            .all(|gene| (0.0..=1.0).contains(gene))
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
            (pre.0 < SensoryReceptor::COUNT || pre.inter_index(n).is_some())
                && (post.inter_index(n).is_some() || post.action_index().is_some())
                && (SYNAPSE_STRENGTH_MIN..=SYNAPSE_STRENGTH_MAX).contains(&edge.weight.abs())
        })
}
