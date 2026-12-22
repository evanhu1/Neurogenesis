use crate::output::{opt, write_json, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::Write;
use types::OrganismState;

type Extractor = fn(&OrganismState) -> f64;
const GENES: &[(&str, &str, Extractor)] = &[
    ("num_neurons", "topology", |o| {
        o.genome.brain.inter.len() as f64
    }),
    ("num_synapses", "topology", |o| {
        o.genome.brain.edges.len() as f64
    }),
    ("num_receptors", "topology", |o| {
        o.genome.topology.visual_receptors.len() as f64
    }),
    ("receptor_focus", "topology", |o| {
        let receptors = &o.genome.topology.visual_receptors;
        let total: f64 = receptors.iter().map(|r| f64::from(r.focus)).sum();
        total.max(0.0) / receptors.len().max(1) as f64
    }),
    ("vision_distance", "topology", |o| {
        o.genome.topology.vision_distance as f64
    }),
    ("recurrent_inputs", "topology", |o| {
        f64::from(o.genome.topology.recurrent_inputs)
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
    ("eligibility_retention", "plasticity", |o| {
        o.genome.plasticity.eligibility_retention as f64
    }),
];

pub(super) struct PopulationGenes<'a> {
    organisms: &'a [OrganismState],
}

impl<'a> PopulationGenes<'a> {
    pub(super) fn new(organisms: &'a [OrganismState]) -> Self {
        Self { organisms }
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
            .collect()
    }
}

fn gene_stats(orgs: &[OrganismState], name: &str) -> Result<(&'static str, Option<Stats>)> {
    if let Some(&(key, _, extract)) = GENES.iter().find(|(g, _, _)| *g == name) {
        return Ok((key, Stats::of(orgs.iter().map(extract))));
    }
    Err(anyhow!("unknown gene `{name}`"))
}

#[derive(Serialize)]
struct GenomeView {
    population: usize,
    genes: BTreeMap<&'static str, GenomeGeneStat>,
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
        return write_json(
            out,
            GenomeView {
                population: orgs.len(),
                genes: genes.collect(),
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
