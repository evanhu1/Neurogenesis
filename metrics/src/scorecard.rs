//! Pool the final tenth of reporting intervals. A short, open interval
//! contributes its actual exposure instead of the weight of a full interval.
use crate::{Counts, IntervalMetrics, Outcomes, SURVIVAL_AGE};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Scorecard {
    pub window_start_tick: u64,
    pub window_end_tick: u64,
    pub survival_age: usize,
    pub living_descendants: u32,
    #[serde(flatten)]
    pub outcomes: Outcomes,
}

pub fn compute_scorecard(intervals: &[IntervalMetrics]) -> Scorecard {
    let first = intervals.len() - intervals.len().div_ceil(10);
    let (earlier, window) = intervals.split_at(first);
    let mut counts = Counts::default();
    for row in window {
        counts.add(&row.outcomes.counts);
    }
    Scorecard {
        window_start_tick: earlier.last().map_or(0, |row| row.tick),
        window_end_tick: window.last().map_or(0, |row| row.tick),
        survival_age: SURVIVAL_AGE,
        living_descendants: intervals.last().map_or(0, |row| row.pop),
        outcomes: counts.outcomes(),
    }
}
