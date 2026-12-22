use crate::output::Stats;
use anyhow::{anyhow, Result};
use brain::genome::{MutationRateGene, MUTATION_RATE_GENES};
use std::collections::BTreeMap;
use types::OrganismState;

type Extractor = fn(&OrganismState) -> f64;
pub(super) const GENES: &[(&str, &str, Extractor)] = &[
    ("num_neurons", "topology", |o| {
        o.genome.topology.num_neurons as f64
    }),
    ("num_synapses", "topology", |o| {
        o.genome.topology.num_synapses as f64
    }),
    ("vision_distance", "topology", |o| {
        o.genome.topology.vision_distance as f64
    }),
    ("recurrent_inputs", "topology", |o| {
        f64::from(o.genome.topology.recurrent_inputs)
    }),
    ("age_of_maturity", "lifecycle", |o| {
        o.genome.lifecycle.age_of_maturity as f64
    }),
    ("body_mass", "lifecycle", |o| {
        o.genome.lifecycle.body_mass as f64
    }),
    ("max_organism_age", "lifecycle", |o| {
        o.genome.lifecycle.max_organism_age as f64
    }),
    ("hebb_eta_gain", "plasticity", |o| {
        o.genome.plasticity.hebb_eta_gain as f64
    }),
    ("juvenile_eta_scale", "plasticity", |o| {
        o.genome.plasticity.juvenile_eta_scale as f64
    }),
    ("eligibility_retention", "plasticity", |o| {
        o.genome.plasticity.eligibility_retention as f64
    }),
    ("max_weight_delta_per_tick", "plasticity", |o| {
        o.genome.plasticity.max_weight_delta_per_tick as f64
    }),
    ("synapse_prune_threshold", "plasticity", |o| {
        o.genome.plasticity.synapse_prune_threshold as f64
    }),
];

pub(super) struct PopulationGenes<'a> {
    organisms: &'a [OrganismState],
    pub rates: [(&'static MutationRateGene, f64); MUTATION_RATE_GENES.len()],
}

impl<'a> PopulationGenes<'a> {
    pub fn new(organisms: &'a [OrganismState]) -> Self {
        let rates = std::array::from_fn(|i| {
            let rate = &MUTATION_RATE_GENES[i];
            if organisms.is_empty() {
                return (rate, 0.0);
            }
            let sum = organisms
                .iter()
                .map(|o| f64::from((rate.read)(&o.genome)))
                .sum::<f64>();
            (rate, sum / organisms.len() as f64)
        });
        Self { organisms, rates }
    }

    pub fn means(&self) -> BTreeMap<String, f64> {
        let orgs = self.organisms;
        if orgs.is_empty() {
            return BTreeMap::new();
        }
        GENES
            .iter()
            .map(|&(name, _, extract)| {
                (
                    name.to_owned(),
                    orgs.iter().map(extract).sum::<f64>() / orgs.len() as f64,
                )
            })
            .chain(
                self.rates
                    .iter()
                    .map(|(rate, value)| (rate.seed_field.to_owned(), *value)),
            )
            .collect()
    }
}

pub(super) fn gene_stats(
    orgs: &[OrganismState],
    name: &str,
) -> Result<(&'static str, Option<Stats>)> {
    if let Some(&(key, _, extract)) = GENES.iter().find(|(g, _, _)| *g == name) {
        return Ok((key, Stats::of(orgs.iter().map(extract))));
    }
    let rate = MUTATION_RATE_GENES
        .iter()
        .find(|r| r.name == name || r.seed_field == name)
        .ok_or_else(|| anyhow!("unknown gene `{name}`"))?;
    let stats = Stats::of(orgs.iter().map(|o| f64::from((rate.read)(&o.genome))));
    Ok((rate.seed_field, stats))
}
