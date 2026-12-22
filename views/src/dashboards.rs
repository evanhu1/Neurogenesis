use crate::output::{opt, spark, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use metrics::{EcoSample, RATES};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use types::OrganismState;

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

pub fn lineage(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let orgs = sim.organisms();
    let pop = orgs.len();
    let gens: Vec<f64> = orgs.iter().map(|o| o.generation as f64).collect();
    let gen_stats = Stats::of(&gens);
    let generation_time = ctx.recorder.and_then(|rec| rec.ledger.generation_time());

    let mut species: Vec<(u64, u64)> = Vec::new();
    for o in orgs {
        let sid = o.species_id.0;
        match species.binary_search_by_key(&sid, |&(s, _)| s) {
            Ok(i) => species[i].1 += 1,
            Err(i) => species.insert(i, (sid, 1)),
        }
    }
    let distinct = species.len();
    let mut by_count = species;
    by_count.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top: Vec<(u64, u64)> = by_count.iter().take(8).copied().collect();

    let max_gen = gens.iter().cloned().fold(0.0, f64::max) as usize;
    let mut gen_hist = vec![0u64; max_gen + 1];
    for o in orgs {
        gen_hist[o.generation as usize] += 1;
    }
    let gen_hist_f: Vec<f64> = gen_hist.iter().map(|&c| c as f64).collect();

    if fmt.is_json() {
        let v = json!({
            "population": pop,
            "generation": {
                "stats": gen_stats.map(|s| s.json()),
                "histogram": gen_hist,
            },
            "lineages": {
                "distinct": distinct,
                "top": top.iter().map(|&(sid, c)| json!({
                    "species_id": sid,
                    "count": c,
                    "pct": if pop > 0 { c as f64 / pop as f64 * 100.0 } else { 0.0 },
                })).collect::<Vec<_>>(),
            },
            "generation_time": generation_time,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "lineage @ population {pop}:")?;
    match gen_stats {
        Some(s) => writeln!(
            out,
            "  generation: {}  dist {}",
            s.text(),
            spark(&gen_hist_f)
        )?,
        None => writeln!(out, "  generation: (no organisms)")?,
    }
    writeln!(out, "  founder-lineages: {distinct} distinct (diversity)")?;
    for (sid, c) in &top {
        let pct = if pop > 0 {
            *c as f64 / pop as f64 * 100.0
        } else {
            0.0
        };
        writeln!(out, "    species {sid:<6} count={c:<6} {pct:5.1}%")?;
    }
    if let Some(age) = generation_time {
        writeln!(out, "  mean parent age at birth = {age:.2} turns")?;
    }
    Ok(())
}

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

const MUTATIONS: &[(&str, Extractor)] = &[
    ("recurrent_inputs", |o| {
        o.genome.mutation_rates.recurrent_inputs as f64
    }),
    ("age_of_maturity", |o| {
        o.genome.mutation_rates.age_of_maturity as f64
    }),
    ("body_mass", |o| o.genome.mutation_rates.body_mass as f64),
    ("max_organism_age", |o| {
        o.genome.mutation_rates.max_organism_age as f64
    }),
    ("vision_distance", |o| {
        o.genome.mutation_rates.vision_distance as f64
    }),
    ("hebb_eta_gain", |o| {
        o.genome.mutation_rates.hebb_eta_gain as f64
    }),
    ("juvenile_eta_scale", |o| {
        o.genome.mutation_rates.juvenile_eta_scale as f64
    }),
    ("inter_bias", |o| o.genome.mutation_rates.inter_bias as f64),
    ("inter_update_rate", |o| {
        o.genome.mutation_rates.inter_update_rate as f64
    }),
    ("eligibility_retention", |o| {
        o.genome.mutation_rates.eligibility_retention as f64
    }),
    ("synapse_prune_threshold", |o| {
        o.genome.mutation_rates.synapse_prune_threshold as f64
    }),
    ("synapse_weight_perturbation", |o| {
        o.genome.mutation_rates.synapse_weight_perturbation as f64
    }),
    ("add_synapse", |o| {
        o.genome.mutation_rates.add_synapse as f64
    }),
    ("remove_synapse", |o| {
        o.genome.mutation_rates.remove_synapse as f64
    }),
    ("remove_neuron", |o| {
        o.genome.mutation_rates.remove_neuron as f64
    }),
    ("add_neuron_split_edge", |o| {
        o.genome.mutation_rates.add_neuron_split_edge as f64
    }),
    ("max_weight_delta_per_tick", |o| {
        o.genome.mutation_rates.max_weight_delta_per_tick as f64
    }),
];

pub(super) fn gene_means(orgs: &[OrganismState]) -> BTreeMap<String, f64> {
    if orgs.is_empty() {
        return BTreeMap::new();
    }
    let average = |f: Extractor| orgs.iter().map(f).sum::<f64>() / orgs.len() as f64;
    GENES
        .iter()
        .map(|&(name, _, f)| (name.to_owned(), average(f)))
        .chain(
            MUTATIONS
                .iter()
                .map(|&(name, f)| (format!("mutation_rate_{name}"), average(f))),
        )
        .collect()
}

pub fn genome(
    ctx: &ReadCtx,
    only_gene: Option<&str>,
    drift: bool,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let orgs = sim.organisms();

    let genes = GENES;
    let mut_genes = MUTATIONS;
    let baseline = ctx.recorder.filter(|_| drift);
    let change = |key: &str, current: f64| -> Option<f64> {
        if orgs.is_empty() {
            return None;
        }
        Some(current - baseline?.gene_means_at_start.get(key)?)
    };
    let collect = |f: Extractor| -> Vec<f64> { orgs.iter().map(f).collect() };

    if let Some(name) = only_gene {
        let (key, extract) = match genes.iter().find(|(g, _, _)| *g == name) {
            Some((_, _, f)) => (name.to_owned(), *f),
            None => {
                let rate = name.strip_prefix("mutation_rate_").unwrap_or(name);
                let (_, f) = mut_genes
                    .iter()
                    .find(|(g, _)| *g == rate)
                    .ok_or_else(|| anyhow!("unknown gene `{name}`"))?;
                (format!("mutation_rate_{rate}"), *f)
            }
        };
        let stats = Stats::of(&collect(extract));
        let delta = stats.and_then(|s| change(&key, s.mean));
        if fmt.is_json() {
            let mut v = json!({ "gene": key, "stats": stats.map(|s| s.json()) });
            if drift {
                v["drift"] = json!(delta);
                v["baseline_turn"] = json!(baseline.map(|r| r.started_turn));
            }
            return writeln!(out, "{v}").map_err(Into::into);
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

    let drift_values = if drift {
        gene_means(orgs)
            .into_iter()
            .filter_map(|(name, value)| change(&name, value).map(|v| (name, v)))
            .collect::<BTreeMap<_, _>>()
    } else {
        BTreeMap::new()
    };

    if fmt.is_json() {
        let mut gene_obj = serde_json::Map::new();
        for (name, group, f) in genes {
            let s = Stats::of(&collect(*f));
            gene_obj.insert(
                (*name).to_string(),
                json!({ "group": group, "stats": s.map(|s| s.json()) }),
            );
        }
        let mut mut_obj = serde_json::Map::new();
        let floor = 1e-6;
        for (name, f) in mut_genes {
            let vals: Vec<f64> = orgs.iter().map(f).collect();
            let m = mean(&vals);
            mut_obj.insert(
                (*name).to_string(),
                json!({ "mean": m, "state": if m > floor * 10.0 { "hot" } else { "cold" } }),
            );
        }
        let mut v = json!({
            "population": orgs.len(),
            "genes": gene_obj,
            "mutation_rates": mut_obj,
        });
        if drift {
            v["baseline_turn"] = json!(baseline.map(|r| r.started_turn));
            v["drift"] = json!(drift_values);
        }
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "genome-gene distribution @ population {}:", orgs.len())?;
    let mut last_group = "";
    for (name, group, f) in genes {
        if *group != last_group {
            writeln!(out, "  [{group}]")?;
            last_group = group;
        }
        match Stats::of(&collect(*f)) {
            Some(s) => writeln!(out, "    {name:<26} {}", s.text())?,
            None => writeln!(out, "    {name:<26} (none)")?,
        }
    }
    writeln!(out, "  [mutation_rates] (hot = mean above floor)")?;
    let floor = 1e-6;
    let mut hot: Vec<(&str, f64)> = Vec::new();
    let mut cold: Vec<&str> = Vec::new();
    for (name, f) in mut_genes {
        let m = mean(&orgs.iter().map(f).collect::<Vec<_>>());
        if m > floor * 10.0 {
            hot.push((name, m));
        } else {
            cold.push(name);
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
    if drift {
        if let Some(rec) = baseline.filter(|_| !drift_values.is_empty()) {
            writeln!(out, "  [change in mean since turn {}]", rec.started_turn)?;
            for (gene, delta) in drift_values {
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

type SampleColumn = fn(&EcoSample) -> u32;
const SAMPLE_COLUMNS: &[(&str, SampleColumn)] = &[
    ("population", |x| x.population),
    ("descendants", |x| x.descendants),
    ("food", |x| x.food),
    ("births", |x| x.births),
    ("deaths", |x| x.deaths),
    ("consumptions", |x| x.consumptions),
    ("predations", |x| x.predations),
    ("reproductions", |x| x.reproductions),
];

pub fn timeseries(
    ctx: &ReadCtx,
    columns: Option<&str>,
    last: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    if last == Some(0) {
        return Err(anyhow!("--last must be >= 1"));
    }
    let cols = columns.unwrap_or(
        "population,food,plant_consumption_rate,prey_consumption_rate,carrion_consumption_rate",
    );

    let rec = ctx
        .recorder
        .ok_or_else(|| anyhow!("advance with recording enabled before reading timeseries"))?;
    if rec.samples.is_empty() {
        return Err(anyhow!("no recorded samples yet; advance the sim first"));
    }

    let n = last.unwrap_or(usize::MAX);
    let samples = &rec.samples[rec.samples.len().saturating_sub(n)..];
    let offset = rec.intervals.interval_count().saturating_sub(n);
    let mut resolved: Vec<(&str, Vec<f64>)> = Vec::new();
    for name in cols.split(',').map(str::trim) {
        let series = if let Some((_, field)) = SAMPLE_COLUMNS.iter().find(|(key, _)| *key == name) {
            samples.iter().map(|row| field(row) as f64).collect()
        } else if name == "pop" {
            rec.intervals
                .iter()
                .skip(offset)
                .map(|row| row.pop as f64)
                .collect()
        } else if let Some((_, rate)) = RATES.iter().find(|(key, _)| *key == name) {
            rec.intervals
                .iter()
                .skip(offset)
                .map(|row| rate(&row.outcomes).unwrap_or(f64::NAN))
                .collect()
        } else {
            let names = SAMPLE_COLUMNS
                .iter()
                .map(|(key, _)| *key)
                .chain(RATES.iter().map(|(key, _)| *key))
                .chain(["pop"])
                .collect::<Vec<_>>()
                .join(" ");
            return Err(anyhow!("unknown column `{name}`; valid: {names}"));
        };
        resolved.push((name, series));
    }

    if fmt.is_json() {
        let mut obj = serde_json::Map::new();
        for (name, series) in &resolved {
            let arr: Vec<Value> = series
                .iter()
                .map(|&v| if v.is_nan() { Value::Null } else { json!(v) })
                .collect();
            obj.insert((*name).to_owned(), Value::Array(arr));
        }
        return writeln!(out, "{}", Value::Object(obj)).map_err(Into::into);
    }

    for (name, series) in &resolved {
        let finite: Vec<f64> = series.iter().copied().filter(|v| v.is_finite()).collect();
        let fill = mean(&finite);
        let plot: Vec<f64> = series
            .iter()
            .map(|&v| if v.is_finite() { v } else { fill })
            .collect();
        let last_v = series.iter().rev().find(|v| v.is_finite()).copied();
        writeln!(
            out,
            "  {name:<26} {} last={} (n={})",
            spark(&plot),
            opt(last_v, 4),
            series.len(),
        )?;
    }
    Ok(())
}
