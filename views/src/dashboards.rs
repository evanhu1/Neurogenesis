//! Aggregate dashboard reads: ecological dynamics, lineage/species composition,
//! genome-gene drift, and recorded timeseries. Free functions over a
//! [`crate::ReadCtx`], rendering to a writer (text or JSON).

use crate::output::{opt, sparkline, Stats};
use crate::{take_format, EcoSample, ReadCtx};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use types::OrganismState;

/// Cap on sparkline width: long series are bucket-averaged down to this many
/// chars so output stays token-cheap.
const SPARK_CAP: usize = 40;

/// Downsample `vals` to at most `SPARK_CAP` points by averaging contiguous
/// buckets, then render a sparkline. Short series pass through untouched.
fn spark(vals: &[f64]) -> String {
    sparkline(&downsample(vals))
}

/// Average-pool `vals` into at most `SPARK_CAP` buckets. Returns a clone when
/// already short enough.
fn downsample(vals: &[f64]) -> Vec<f64> {
    if vals.len() <= SPARK_CAP {
        return vals.to_vec();
    }
    let mut out = Vec::with_capacity(SPARK_CAP);
    for b in 0..SPARK_CAP {
        let lo = b * vals.len() / SPARK_CAP;
        let hi = ((b + 1) * vals.len() / SPARK_CAP)
            .max(lo + 1)
            .min(vals.len());
        let slice = &vals[lo..hi];
        let mean = slice.iter().sum::<f64>() / slice.len() as f64;
        out.push(mean);
    }
    out
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

pub fn eco(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let sim = ctx.sim;
    let turn = sim.turn();
    let pop = sim.organisms().len() as u64;
    let descendants = sim.organisms().iter().filter(|o| o.generation > 0).count() as u64;
    let (plants, corpses, food_energy) = crate::food_summary(sim);

    // Point-in-time block (always present).
    let recorder = ctx.recorder;
    let have_traj = recorder.map(|r| !r.samples.is_empty()).unwrap_or(false);

    if fmt.is_json() {
        let mut v = json!({
            "turn": turn,
            "population": pop,
            "descendants": descendants,
            "food": { "plants": plants, "corpses": corpses, "total_energy": food_energy },
        });
        if let Some(rec) = recorder.filter(|_| have_traj) {
            let s = &rec.samples;
            let pops: Vec<f64> = s.iter().map(|x| x.population as f64).collect();
            let foods: Vec<f64> = s.iter().map(|x| x.food as f64).collect();
            let births = s.iter().map(|x| x.births as u64).sum::<u64>();
            let deaths = s.iter().map(|x| x.deaths as u64).sum::<u64>();
            let starv = s.iter().map(|x| x.starvations as u64).sum::<u64>();
            let aged = s.iter().map(|x| x.age_deaths as u64).sum::<u64>();
            let preyed = s.iter().map(|x| x.predations as u64).sum::<u64>();
            let n = s.len() as f64;
            let cons: Vec<f64> = s.iter().map(|x| x.consumptions as f64).collect();
            let preds: Vec<f64> = s.iter().map(|x| x.predations as f64).collect();
            // Start of the last ~20% of samples (at least one sample).
            let tail = (s.len() - s.len() / 5).min(s.len() - 1);
            let cc: Vec<f64> = s[tail..].iter().map(|x| x.population as f64).collect();
            v["trajectory"] = json!({
                "ticks": s.len(),
                "population_series": downsample(&pops),
                "food_series": downsample(&foods),
                "births_per_tick": births as f64 / n,
                "deaths_per_tick": deaths as f64 / n,
                "deaths_by_cause": {
                    "total": deaths,
                    "starvation": starv,
                    "age": aged,
                    "predation": preyed,
                    // total - itemized (e.g. spike-hazard kills, not separately counted)
                    "other": deaths.saturating_sub(starv + aged + preyed),
                },
                "consumptions_per_tick": mean(&cons),
                "predations_per_tick": mean(&preds),
                "carrying_capacity_est": mean(&cc),
            });
        } else {
            v["trajectory"] = Value::Null;
            v["note"] = json!("Advance with recording enabled to see historical data.");
        }
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(
        out,
        "eco @ turn {turn}: population={pop} descendants={descendants} \
         food: plants={plants} corpses={corpses} energy={food_energy:.0}"
    )?;
    if let Some(rec) = recorder.filter(|_| have_traj) {
        let s = &rec.samples;
        let pops: Vec<f64> = s.iter().map(|x| x.population as f64).collect();
        let foods: Vec<f64> = s.iter().map(|x| x.food as f64).collect();
        let births = s.iter().map(|x| x.births as u64).sum::<u64>();
        let deaths = s.iter().map(|x| x.deaths as u64).sum::<u64>();
        let starv = s.iter().map(|x| x.starvations as u64).sum::<u64>();
        let aged = s.iter().map(|x| x.age_deaths as u64).sum::<u64>();
        let preyed = s.iter().map(|x| x.predations as u64).sum::<u64>();
        let n = s.len() as f64;
        let cons: Vec<f64> = s.iter().map(|x| x.consumptions as f64).collect();
        let preds: Vec<f64> = s.iter().map(|x| x.predations as f64).collect();
        let tail = (s.len() - s.len() / 5).min(s.len() - 1);
        let cc = mean(
            &s[tail..]
                .iter()
                .map(|x| x.population as f64)
                .collect::<Vec<_>>(),
        );
        let plast = pops.last().copied().unwrap_or(0.0);
        let flast = foods.last().copied().unwrap_or(0.0);
        writeln!(out, "trajectory over {} recorded ticks:", s.len())?;
        writeln!(out, "  population {} (now {plast:.0})", spark(&pops))?;
        writeln!(out, "  food       {} (now {flast:.0})", spark(&foods))?;
        writeln!(
            out,
            "  rates/tick: births={:.4} deaths={:.4} consumptions={:.4} predations={:.4}",
            births as f64 / n,
            deaths as f64 / n,
            mean(&cons),
            mean(&preds),
        )?;
        writeln!(
            out,
            "  deaths-by-cause (window sum, total={deaths}): starvation={starv} age={aged} predation={preyed} other={}",
            deaths.saturating_sub(starv + aged + preyed)
        )?;
        writeln!(out, "  carrying_capacity_est (last ~20%) = {cc:.1}")?;
    } else {
        writeln!(
            out,
            "  Advance with recording enabled to see historical data."
        )?;
    }
    Ok(())
}

pub fn lineage(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let sim = ctx.sim;
    let orgs = sim.organisms();
    let pop = orgs.len();
    let gens: Vec<f64> = orgs.iter().map(|o| o.generation as f64).collect();
    let gen_stats = Stats::of(&gens);
    let generation_time = ctx.recorder.and_then(|rec| rec.ledger.generation_time());

    // Founder-lineage (species) composition: count per species_id.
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

    // Generation-distribution histogram (per integer generation up to max).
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

// Mutation-rate genes: summarized as hot/cold.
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

/// Keep a single sample at recording start, including the actual founder
/// pool if one was supplied. The trait is inherited wiring, before pruning.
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

pub fn genome(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);
    let mut only_gene: Option<&str> = None;
    let mut drift = false;
    let mut i = 0;
    while i < rest.len() {
        match rest[i] {
            "--gene" => {
                only_gene = Some(
                    rest.get(i + 1)
                        .copied()
                        .ok_or_else(|| anyhow!("--gene needs a name"))?,
                );
                i += 2;
            }
            "--drift" => {
                drift = true;
                i += 1;
            }
            other => return Err(anyhow!("unknown genome arg `{other}`")),
        }
    }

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

    // Single-gene mode.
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
        // Mutation rates: report mean + hot/cold classification.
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

pub fn timeseries(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);
    let mut cols: Vec<String> = Vec::new();
    let mut last: Option<usize> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i] {
            "--cols" => {
                let list = rest
                    .get(i + 1)
                    .copied()
                    .ok_or_else(|| anyhow!("--cols needs a comma-separated list"))?;
                cols = list.split(',').map(|s| s.trim().to_string()).collect();
                i += 2;
            }
            "--last" => {
                let k: usize = rest
                    .get(i + 1)
                    .copied()
                    .ok_or_else(|| anyhow!("--last needs a value"))?
                    .parse()?;
                if k == 0 {
                    return Err(anyhow!("--last must be >= 1"));
                }
                last = Some(k);
                i += 2;
            }
            other => return Err(anyhow!("unknown timeseries arg `{other}`")),
        }
    }
    if cols.is_empty() {
        cols = [
            "population",
            "food",
            "plant_consumption_rate",
            "prey_consumption_rate",
            "carrion_consumption_rate",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
    }

    let rec = ctx
        .recorder
        .ok_or_else(|| anyhow!("advance with recording enabled before reading timeseries"))?;
    if rec.samples.is_empty() {
        return Err(anyhow!("no recorded samples yet; advance the sim first"));
    }

    // Sample-keyed columns (per recorded tick).
    let s = &rec.samples;
    let sample_col = |name: &str| -> Option<Vec<f64>> {
        let f: fn(&EcoSample) -> f64 = match name {
            "population" => |x| x.population as f64,
            "descendants" => |x| x.descendants as f64,
            "food" => |x| x.food as f64,
            "births" => |x| x.births as f64,
            "deaths" => |x| x.deaths as f64,
            "consumptions" => |x| x.consumptions as f64,
            "predations" => |x| x.predations as f64,
            "reproductions" => |x| x.reproductions as f64,
            _ => return None,
        };
        Some(s.iter().map(f).collect())
    };

    // Interval-keyed columns (per reporting interval, from the metrics layer).
    let intervals = rec.intervals.snapshot();
    let interval_col = |name: &str| -> Option<Vec<f64>> {
        let f: fn(&metrics::IntervalMetrics) -> f64 = match name {
            "plant_consumption_rate" => |m| m.outcomes.plant_consumption_rate.unwrap_or(f64::NAN),
            "prey_consumption_rate" => |m| m.outcomes.prey_consumption_rate.unwrap_or(f64::NAN),
            "carrion_consumption_rate" => {
                |m| m.outcomes.carrion_consumption_rate.unwrap_or(f64::NAN)
            }
            "attack_opportunity_rate" => |m| m.outcomes.attack_opportunity_rate.unwrap_or(f64::NAN),
            "offspring_survival_rate" => |m| m.outcomes.offspring_survival_rate.unwrap_or(f64::NAN),
            "pop" => |m| m.pop as f64,
            _ => return None,
        };
        Some(intervals.iter().map(f).collect())
    };

    // Resolve each requested column to a numeric series, trimming to --last.
    let mut resolved: Vec<(String, Vec<f64>)> = Vec::new();
    for name in &cols {
        let series = sample_col(name).or_else(|| interval_col(name));
        let mut series = series.ok_or_else(|| {
            anyhow!(
                "unknown column `{name}`; valid: population descendants food births \
                 deaths consumptions predations reproductions \
                 plant_consumption_rate prey_consumption_rate carrion_consumption_rate attack_opportunity_rate offspring_survival_rate pop"
            )
        })?;
        if let Some(k) = last {
            if series.len() > k {
                series = series[series.len() - k..].to_vec();
            }
        }
        resolved.push((name.clone(), series));
    }

    if fmt.is_json() {
        let mut obj = serde_json::Map::new();
        for (name, series) in &resolved {
            // NaN isn't valid JSON; encode missing interval values as null.
            let arr: Vec<Value> = series
                .iter()
                .map(|&v| if v.is_nan() { Value::Null } else { json!(v) })
                .collect();
            obj.insert(name.clone(), Value::Array(arr));
        }
        return writeln!(out, "{}", Value::Object(obj)).map_err(Into::into);
    }

    for (name, series) in &resolved {
        // For sparkline + last value, treat NaN as gaps by substituting the
        // series mean so scaling stays sane; report last real value.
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
