use crate::output::write_json;
use crate::ReadCtx;
use anyhow::Result;
use metrics::{IntervalMetrics, Scorecard};
use serde::Serialize;
use std::io::Write;

#[derive(Serialize)]
pub(super) struct ScorecardView {
    #[serde(flatten)]
    pub(super) report: RecordedScorecard,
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

pub(super) fn scorecard_view(ctx: &ReadCtx) -> ScorecardView {
    let rec = ctx.recorder;
    let mut scorecard = rec.intervals.scorecard();
    scorecard.window_start_tick = scorecard.window_start_tick.max(rec.started_turn);
    scorecard.window_end_tick = scorecard.window_end_tick.max(rec.started_turn);
    ScorecardView {
        granular: ScorecardHistory {
            report_every: rec.intervals.report_every(),
            window_start_tick: scorecard.window_start_tick,
            window_end_tick: scorecard.window_end_tick,
            intervals: rec.intervals.iter().collect(),
        },
        report: RecordedScorecard {
            scorecard,
            intervals: rec.intervals.interval_count(),
            partial: rec.started_turn > 0,
        },
        scaled: ctx.sim.scaled(),
    }
}

pub fn scorecard(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    write_json(out, scorecard_view(ctx))
}
