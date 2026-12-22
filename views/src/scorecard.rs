use crate::output::{opt, write_json};
use crate::{ReadCtx, Recorder};
use anyhow::Result;
use metrics::{IntervalMetrics, Scorecard, RATES};
use serde::Serialize;
use std::io::Write;

#[derive(Serialize)]
struct ScorecardView {
    #[serde(flatten)]
    report: RecordedScorecard,
    scaled: bool,
    granular: ScorecardHistory,
}

#[derive(Serialize)]
struct ScorecardHistory {
    report_every: u64,
    window_start_tick: u64,
    window_end_tick: u64,
    intervals: Vec<IntervalMetrics>,
}

#[derive(Serialize)]
pub(super) struct RecordedScorecard {
    #[serde(flatten)]
    pub(super) scorecard: Scorecard,
    intervals: usize,
    pub(super) partial: bool,
}

impl Recorder {
    fn scorecard(&self) -> RecordedScorecard {
        let mut scorecard = self.intervals.scorecard();
        scorecard.window_start_tick = scorecard.window_start_tick.max(self.started_turn);
        scorecard.window_end_tick = scorecard.window_end_tick.max(self.started_turn);
        RecordedScorecard {
            scorecard,
            intervals: self.intervals.interval_count(),
            partial: self.started_turn > 0,
        }
    }
}

impl ReadCtx<'_> {
    pub(super) fn live_scorecard(&self) -> Option<RecordedScorecard> {
        self.recorder.map(Recorder::scorecard)
    }
}

pub fn scorecard(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let Some(rec) = ctx.recorder else {
        anyhow::bail!("recording is off; advance a world with a metric sidecar before `scorecard`");
    };
    let report = rec.scorecard();
    let p = &report.scorecard;
    let n_intervals = report.intervals;
    let report_every = rec.intervals.report_every();
    let scaled = ctx.sim.experiment_scaled();
    if ctx.format.is_json() {
        let granular = ScorecardHistory {
            report_every,
            window_start_tick: p.window_start_tick,
            window_end_tick: p.window_end_tick,
            intervals: rec.intervals.iter().collect(),
        };
        return write_json(
            out,
            ScorecardView {
                report,
                scaled,
                granular,
            },
        );
    }
    let tag = match (report.partial, scaled) {
        (true, true) => "  [PARTIAL window; scaled: non-canonical]",
        (true, false) => "  [PARTIAL window]",
        (false, true) => "  [scaled: non-canonical]",
        (false, false) => "",
    };
    writeln!(
        out,
        "scorecard over ({}, {}]  ({n_intervals} interval(s), report_every={}){tag}",
        p.window_start_tick, p.window_end_tick, report_every
    )?;
    let outcomes = p.outcomes;
    let c = outcomes.counts;
    writeln!(
        out,
        "  {} active organism-turns, {} births, {} deaths, {} kills",
        c.organism_turns, c.births, c.deaths, c.kills
    )?;
    writeln!(
        out,
        "  meals per organism-turn   plants {}   direct prey {}   carrion {}",
        opt(outcomes.plant_consumption_rate, 4),
        opt(outcomes.prey_consumption_rate, 4),
        opt(outcomes.carrion_consumption_rate, 4)
    )?;
    writeln!(
        out,
        "  attacked when prey in reach   {}/{} ({})",
        c.attacks_in_reach,
        c.prey_opportunities,
        opt(outcomes.attack_opportunity_rate, 4)
    )?;
    writeln!(
        out,
        "  offspring alive at age {}   {}/{} ({})",
        p.survival_age,
        c.survived,
        c.survival_eligible,
        opt(outcomes.offspring_survival_rate, 4)
    )?;
    writeln!(
        out,
        "  intervals (turn, plants, direct prey, carrion, attack frequency, survival)"
    )?;
    for m in rec.intervals.iter() {
        let in_window = m.tick > p.window_start_tick && m.tick <= p.window_end_tick;
        write!(out, "  {}{:>7} ", if in_window { "*" } else { " " }, m.tick)?;
        for (_, rate) in RATES {
            write!(out, " {}", opt(rate(&m.outcomes), 4))?;
        }
        writeln!(out)?;
    }
    Ok(())
}
