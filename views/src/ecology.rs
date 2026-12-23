use crate::output::{downsample, opt, sparkline, write_json, Stats};
use crate::ReadCtx;
use anyhow::Result;
use kernel::Universe as _;
use metrics::EcoSample;
use serde::Serialize;
use serde_json::json;
use std::io::Write;
use universe::parts::Environment as _;
use universe::{FoodKind, Neurogenesis, Simulation};

#[derive(Serialize)]
struct EcoView {
    #[serde(flatten)]
    census: Census,
    trajectory: Option<Trajectory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'static str>,
}

#[derive(Serialize)]
struct Census {
    turn: u64,
    population: usize,
    descendants: usize,
    food: Food,
}

#[derive(Serialize)]
struct Food {
    plants: u64,
    corpses: u64,
    total_energy: f64,
}

impl ReadCtx<'_> {
    fn census(&self) -> Census {
        let organisms = self.sim.organisms();
        let descendants = self.recorder.map_or_else(
            || organisms.iter().filter(|o| o.generation > 0).count(),
            |rec| rec.ledger.descendant_population() as usize,
        );
        Census {
            turn: self.sim.turn(),
            population: organisms.len(),
            descendants,
            food: food_summary(self.sim),
        }
    }
}

fn food_summary(sim: &Simulation) -> Food {
    let mut plants = 0;
    let mut corpses = 0;
    let mut total_energy = 0.0;
    for food in sim.items() {
        match food.kind {
            FoodKind::Plant => plants += 1,
            FoodKind::Corpse => corpses += 1,
        }
        total_energy += f64::from(food.energy);
    }
    Food {
        plants,
        corpses,
        total_energy,
    }
}

#[derive(Serialize, Default)]
struct Deaths {
    total: u64,
    starvation: u64,
    age: u64,
    predation: u64,
    other: u64,
}

#[derive(Serialize)]
struct Trajectory {
    ticks: usize,
    population_series: Vec<f64>,
    food_series: Vec<f64>,
    births_per_tick: f64,
    deaths_per_tick: f64,
    consumptions_per_tick: f64,
    predations_per_tick: f64,
    deaths_by_cause: Deaths,
    carrying_capacity_est: f64,
}

fn trajectory(samples: &[EcoSample]) -> Option<Trajectory> {
    if samples.is_empty() {
        return None;
    }
    let ticks = samples.len();
    let n = ticks as f64;
    let mut deaths = Deaths::default();
    let mut births = 0u64;
    let mut consumptions = 0.0;
    let mut predations = 0.0;
    for sample in samples {
        births += u64::from(sample.births);
        deaths.total += u64::from(sample.deaths);
        deaths.starvation += u64::from(sample.starvations);
        deaths.age += u64::from(sample.age_deaths);
        deaths.predation += u64::from(sample.predations);
        consumptions += f64::from(sample.consumptions);
        predations += f64::from(sample.predations);
    }
    deaths.other = deaths
        .total
        .saturating_sub(deaths.starvation + deaths.age + deaths.predation);
    let tail = &samples[ticks - (ticks / 5).max(1)..];
    Some(Trajectory {
        ticks,
        population_series: downsample(samples, |x| f64::from(x.population)),
        food_series: downsample(samples, |x| f64::from(x.food)),
        births_per_tick: births as f64 / n,
        deaths_per_tick: deaths.total as f64 / n,
        consumptions_per_tick: consumptions / n,
        predations_per_tick: predations / n,
        deaths_by_cause: deaths,
        carrying_capacity_est: tail.iter().map(|x| f64::from(x.population)).sum::<f64>()
            / tail.len() as f64,
    })
}

pub fn eco(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let counts = ctx.census();
    let summary = ctx.recorder.and_then(|rec| trajectory(&rec.samples));
    let note = "Advance with recording enabled to see historical data.";
    if ctx.format.is_json() {
        return write_json(
            out,
            EcoView {
                census: counts,
                note: summary.is_none().then_some(note),
                trajectory: summary,
            },
        );
    }

    let Census {
        turn,
        population,
        descendants,
        food: Food {
            plants,
            corpses,
            total_energy,
        },
    } = counts;
    writeln!(
        out,
        "eco @ turn {turn}: population={population} descendants={descendants} \
         food: plants={plants} corpses={corpses} energy={total_energy:.0}"
    )?;
    let Some(summary) = summary else {
        return writeln!(out, "  {note}").map_err(Into::into);
    };
    let deaths = summary.deaths_by_cause;
    writeln!(out, "trajectory over {} recorded ticks:", summary.ticks)?;
    writeln!(
        out,
        "  population {} (now {population})",
        sparkline(&summary.population_series)
    )?;
    writeln!(
        out,
        "  food       {} (now {})",
        sparkline(&summary.food_series),
        plants + corpses
    )?;
    writeln!(
        out,
        "  rates/tick: births={:.4} deaths={:.4} consumptions={:.4} predations={:.4}",
        summary.births_per_tick,
        summary.deaths_per_tick,
        summary.consumptions_per_tick,
        summary.predations_per_tick
    )?;
    writeln!(
        out,
        "  deaths-by-cause (window sum, total={}): starvation={} age={} predation={} other={}",
        deaths.total, deaths.starvation, deaths.age, deaths.predation, deaths.other
    )?;
    writeln!(
        out,
        "  carrying_capacity_est (last ~20%) = {:.1}",
        summary.carrying_capacity_est
    )?;
    Ok(())
}

pub fn watch_row(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let counts = ctx.census();
    let scorecard = ctx.live_scorecard();
    if ctx.format.is_json() {
        let mut v = json!(counts);
        if let Some(report) = scorecard {
            v["metrics"] = json!(report);
        }
        return writeln!(out, "{v}").map_err(Into::into);
    }

    let Census {
        turn,
        population,
        descendants,
        food,
    } = counts;
    let total = food.plants + food.corpses;
    write!(
        out,
        "t={turn:<8} pop={population:<6} desc={descendants:<6} food={total:<6} "
    )?;
    if let Some(report) = scorecard {
        let outcomes = report.scorecard.outcomes;
        writeln!(
            out,
            "plant={} prey={} carrion={} survival={}{}",
            opt(outcomes.plant_consumption_rate, 4),
            opt(outcomes.prey_consumption_rate, 4),
            opt(outcomes.carrion_consumption_rate, 4),
            opt(outcomes.offspring_survival_rate, 4),
            if report.partial { " [PARTIAL]" } else { "" },
        )?;
    } else {
        writeln!(out, "energy={:.0}", food.total_energy)?;
    }
    Ok(())
}

pub fn state(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let scorecard = ctx.live_scorecard();
    let scaled = ctx.sim.scaled();
    let sim = ctx.sim;
    let orgs = sim.organisms();
    let Census {
        turn,
        population: pop,
        descendants,
        food:
            Food {
                plants,
                corpses,
                total_energy: food_energy,
            },
    } = ctx.census();
    let m = sim.metrics();

    let energy = Stats::of(orgs.iter().map(|o| o.energy as f64));
    let health = Stats::of(orgs.iter().map(|o| o.life.health as f64));
    let age = Stats::of(orgs.iter().map(|o| o.age_turns as f64));
    let gen = Stats::of(orgs.iter().map(|o| o.generation as f64));

    if fmt.is_json() {
        let mut v = json!({
            "turn": turn,
            "population": pop,
            "descendants": descendants,
            "founders": pop - descendants,
            "energy": energy,
            "health": health,
            "age_turns": age,
            "generation": gen,
            "world": { "dimensions": 3, "width": Neurogenesis::width(sim.settings()), "volume": f64::from(sim.world().volume()) },
            "food": { "regrowing": sim.universe().environment().regrowing(), "plants": plants, "corpses": corpses, "total_energy": food_energy },
            "last_turn": {
                "consumptions": m.consumptions_last_turn,
                "predations": m.predations_last_turn,
                "reproductions": m.reproductions_last_turn,
                "starvations": m.starvations_last_turn,
                "age_deaths": m.age_deaths_last_turn,
            },
            "scaled": scaled,
        });
        if let Some(report) = scorecard {
            v["scorecard"] = json!(report);
        }
        return writeln!(out, "{v}").map_err(Into::into);
    }

    let fmt_stats = |s: Option<Stats>| s.map(|s| s.text()).unwrap_or_else(|| "(none)".into());
    writeln!(
        out,
        "turn = {turn}{}",
        if scaled {
            "  [scaled: non-canonical]"
        } else {
            ""
        }
    )?;
    writeln!(
        out,
        "population = {pop}  (descendants gen>0 = {descendants}, founders = {})",
        pop - descendants
    )?;
    writeln!(out, "  energy:     {}", fmt_stats(energy))?;
    writeln!(out, "  health:     {}", fmt_stats(health))?;
    writeln!(out, "  age_turns:  {}", fmt_stats(age))?;
    writeln!(out, "  generation: {}", fmt_stats(gen))?;
    writeln!(
        out,
        "food: plants={plants} corpses={corpses} total_energy={food_energy:.0}"
    )?;
    writeln!(
        out,
        "last-turn: consumptions={} predations={} reproductions={} starvations={} age_deaths={}",
        m.consumptions_last_turn,
        m.predations_last_turn,
        m.reproductions_last_turn,
        m.starvations_last_turn,
        m.age_deaths_last_turn,
    )?;
    if let Some(report) = scorecard {
        let p = report.scorecard;
        writeln!(
            out,
            "metrics: plant_rate {} | prey_rate {} | carrion_rate {} | survival {}{}",
            opt(p.outcomes.plant_consumption_rate, 4),
            opt(p.outcomes.prey_consumption_rate, 4),
            opt(p.outcomes.carrion_consumption_rate, 4),
            opt(p.outcomes.offspring_survival_rate, 4),
            if report.partial { "  [PARTIAL]" } else { "" },
        )?;
    }
    Ok(())
}

pub fn food(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let Food {
        plants,
        corpses,
        total_energy: energy,
    } = food_summary(sim);
    let total = plants + corpses;
    let volume = f64::from(sim.world().volume());
    let density = total as f64 / volume;
    if fmt.is_json() {
        return writeln!(
            out,
            "{}",
            json!({
                "plants": plants,
                "corpses": corpses,
                "total": total,
                "total_energy": energy,
                "regrowing": sim.universe().environment().regrowing(),
                "density": density,
                "volume": volume,
            })
        )
        .map_err(Into::into);
    }
    writeln!(
        out,
        "food: plants={plants} corpses={corpses} total={total} total_energy={energy:.0} \
         density={density:.4} per cubic unit"
    )
    .map_err(Into::into)
}
