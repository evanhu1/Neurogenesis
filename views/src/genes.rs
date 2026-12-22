use crate::output::{opt, write_json, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use brain::genome::{MutationRateGene, MUTATION_RATE_GENES};
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::Write;
use types::OrganismState;

type Extractor = fn(&OrganismState) -> f64;
const GENES: &[(&str, &str, Extractor)] = &[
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
    rates: [(&'static MutationRateGene, GenomeMutationRate); MUTATION_RATE_GENES.len()],
}

impl<'a> PopulationGenes<'a> {
    pub(super) fn new(organisms: &'a [OrganismState]) -> Self {
        let rates = std::array::from_fn(|i| {
            let rate = &MUTATION_RATE_GENES[i];
            if organisms.is_empty() {
                return (rate, GenomeMutationRate::new(0.0));
            }
            let sum = organisms
                .iter()
                .map(|o| f64::from((rate.read)(&o.genome)))
                .sum::<f64>();
            (rate, GenomeMutationRate::new(sum / organisms.len() as f64))
        });
        Self { organisms, rates }
    }

    pub(super) fn means(&self) -> BTreeMap<String, f64> {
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
                    .map(|(rate, value)| (rate.seed_field.to_owned(), value.mean)),
            )
            .collect()
    }
}

fn gene_stats(orgs: &[OrganismState], name: &str) -> Result<(&'static str, Option<Stats>)> {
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

#[derive(Serialize)]
struct GenomeView {
    population: usize,
    genes: BTreeMap<&'static str, GenomeGeneStat>,
    mutation_rates: BTreeMap<&'static str, GenomeMutationRate>,
    #[serde(flatten)]
    changes: Option<GenomeDrift>,
}

#[derive(Serialize)]
struct GenomeDrift {
    baseline_turn: Option<u64>,
    drift: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct GenomeGeneStat {
    group: &'static str,
    stats: Option<Stats>,
}

#[derive(Serialize)]
struct GenomeMutationRate {
    mean: f64,
    state: MutationActivity,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum MutationActivity {
    Hot,
    Cold,
}

impl GenomeMutationRate {
    fn new(mean: f64) -> Self {
        let state = if mean > 1e-6 * 10.0 {
            MutationActivity::Hot
        } else {
            MutationActivity::Cold
        };
        Self { mean, state }
    }
}

#[derive(Serialize)]
struct SingleGene {
    gene: &'static str,
    stats: Option<Stats>,
    #[serde(flatten)]
    change: Option<GeneDrift>,
}

#[derive(Serialize)]
struct GeneDrift {
    baseline_turn: Option<u64>,
    drift: Option<f64>,
}

pub fn genome(
    ctx: &ReadCtx,
    only_gene: Option<&str>,
    drift: bool,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    let orgs = ctx.sim.organisms();

    let baseline = ctx.recorder.filter(|_| drift);
    let baseline_turn = baseline.map(|r| r.started_turn);
    let change = |key: &str, current: f64| -> Option<f64> {
        if orgs.is_empty() {
            return None;
        }
        Some(current - baseline?.gene_means_at_start.get(key)?)
    };

    if let Some(name) = only_gene {
        let (key, stats) = gene_stats(orgs, name)?;
        let delta = stats.and_then(|s| change(key, s.mean));
        if fmt.is_json() {
            return write_json(
                out,
                SingleGene {
                    gene: key,
                    stats,
                    change: drift.then_some(GeneDrift {
                        baseline_turn,
                        drift: delta,
                    }),
                },
            );
        }
        match stats {
            Some(s) => writeln!(out, "{key}: {}", s.text())?,
            None => writeln!(out, "{key}: (no organisms)")?,
        }
        if drift {
            writeln!(out, "  change in mean = {}", opt(delta, 5))?;
        }
        return Ok(());
    }

    let population = PopulationGenes::new(orgs);
    let changes = drift.then(|| GenomeDrift {
        baseline_turn,
        drift: population
            .means()
            .into_iter()
            .filter_map(|(name, value)| change(&name, value).map(|v| (name, v)))
            .collect(),
    });

    let genes = GENES.iter().map(|&(name, group, extract)| {
        (
            name,
            GenomeGeneStat {
                group,
                stats: Stats::of(orgs.iter().map(extract)),
            },
        )
    });
    if fmt.is_json() {
        let mutation_rates = population
            .rates
            .into_iter()
            .map(|(rate, summary)| (rate.name, summary))
            .collect();
        return write_json(
            out,
            GenomeView {
                population: orgs.len(),
                genes: genes.collect(),
                mutation_rates,
                changes,
            },
        );
    }

    writeln!(out, "genome-gene distribution @ population {}:", orgs.len())?;
    let mut last_group = "";
    for (name, GenomeGeneStat { group, stats }) in genes {
        if group != last_group {
            writeln!(out, "  [{group}]")?;
            last_group = group;
        }
        match stats {
            Some(s) => writeln!(out, "    {name:<26} {}", s.text())?,
            None => writeln!(out, "    {name:<26} (none)")?,
        }
    }
    writeln!(out, "  [mutation_rates] (hot = mean above floor)")?;
    let mut rates = population.rates;
    rates.sort_by_key(|(rate, _)| rate.name != "recurrent_inputs");
    let mut hot = Vec::new();
    let mut cold = Vec::new();
    for (rate, GenomeMutationRate { mean, state }) in rates {
        match state {
            MutationActivity::Hot => hot.push((rate.name, mean)),
            MutationActivity::Cold => cold.push(rate.name),
        }
    }
    hot.sort_by(|a, b| b.1.total_cmp(&a.1));
    write!(out, "    hot:")?;
    if hot.is_empty() {
        write!(out, " (none)")?;
    }
    for (n, m) in &hot {
        write!(out, " {n}={m:.5}")?;
    }
    writeln!(out)?;
    writeln!(out, "    cold ({}): {}", cold.len(), cold.join(", "))?;
    if let Some(changes) = changes {
        if let Some(start) = changes.baseline_turn.filter(|_| !changes.drift.is_empty()) {
            writeln!(out, "  [change in mean since turn {start}]")?;
            for (gene, delta) in changes.drift {
                writeln!(out, "    {gene:<32} {delta:+.5}")?;
            }
        } else {
            writeln!(
                out,
                "  Drift requires a recorded population at both endpoints."
            )?;
        }
    }
    Ok(())
}
