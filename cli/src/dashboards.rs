use crate::{take_format, App};
use anyhow::{anyhow, Result};
use serde_json::json;
use std::io::Write;
use views::food_summary;
use views::output::{opt, Format};

impl App {
    pub(crate) fn watch(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let target: u64 = rest
            .first()
            .ok_or_else(|| anyhow!("watch needs a target turn"))?
            .parse()?;
        let mut every = self.watch_every;
        let mut i = 1;
        while i < rest.len() {
            match rest[i] {
                "--every" => {
                    every = rest
                        .get(i + 1)
                        .copied()
                        .ok_or_else(|| anyhow!("--every needs a value"))?
                        .parse()?;
                    i += 2;
                }
                other => return Err(anyhow!("unknown watch arg `{other}`")),
            }
        }
        if every == 0 {
            return Err(anyhow!("--every must be >= 1"));
        }
        let current = self.world.simulation().turn();
        if target <= current {
            return Err(anyhow!(
                "watch target {target} must be > current turn {current}"
            ));
        }

        while self.world.simulation().turn() < target {
            let now = self.world.simulation().turn();
            let step = every.min(target - now);
            self.world.advance(step);
            self.emit_watch_row(fmt, out)?;
        }
        Ok(())
    }

    fn emit_watch_row(&self, fmt: Format, out: &mut impl Write) -> Result<()> {
        let ctx = self.world.read(self.format);
        let scorecard = ctx.live_scorecard();
        let sim = self.world.simulation();
        let turn = sim.turn();
        let pop = sim.organisms().len() as u64;
        let descendants = sim.organisms().iter().filter(|o| o.generation > 0).count() as u64;
        let (plants, corpses, food_energy) = food_summary(sim);

        if fmt.is_json() {
            let mut v = json!({
                "turn": turn,
                "population": pop,
                "descendants": descendants,
                "food": { "plants": plants, "corpses": corpses, "total_energy": food_energy },
            });
            if let Some((p, n, partial)) = scorecard {
                v["metrics"] = views::scorecard_value(&p, n, partial);
            }
            return writeln!(out, "{v}").map_err(Into::into);
        }

        let food = plants + corpses;
        if let Some((p, _, partial)) = scorecard {
            writeln!(
                out,
                "t={turn:<8} pop={pop:<6} desc={descendants:<6} food={food:<6} \
                 plant={} prey={} carrion={} survival={}{}",
                opt(p.outcomes.plant_consumption_rate, 4),
                opt(p.outcomes.prey_consumption_rate, 4),
                opt(p.outcomes.carrion_consumption_rate, 4),
                opt(p.outcomes.offspring_survival_rate, 4),
                if partial { " [PARTIAL]" } else { "" },
            )
            .map_err(Into::into)
        } else {
            writeln!(
                out,
                "t={turn:<8} pop={pop:<6} desc={descendants:<6} food={food:<6} energy={food_energy:.0}"
            )
            .map_err(Into::into)
        }
    }
}
