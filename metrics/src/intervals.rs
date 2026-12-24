use crate::EcoSample;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::num::NonZeroU64;

pub const SURVIVAL_AGE: usize = 100;

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub struct Counts {
    pub organism_turns: u64,
    pub plankton: u64,
    pub remains: u64,
    pub prey: u64,
    pub kills: u64,
    pub births: u64,
    pub deaths: u64,
    pub survival_eligible: u64,
    pub survived: u64,
}

impl Counts {
    pub(crate) fn add(&mut self, other: &Self) {
        self.organism_turns += other.organism_turns;
        self.plankton += other.plankton;
        self.remains += other.remains;
        self.prey += other.prey;
        self.kills += other.kills;
        self.births += other.births;
        self.deaths += other.deaths;
        self.survival_eligible += other.survival_eligible;
        self.survived += other.survived;
    }

    pub fn outcomes(self) -> Outcomes {
        let rate = |n: u64, d: u64| (d != 0).then(|| n as f64 / d as f64);
        Outcomes {
            plankton_rate: rate(self.plankton, self.organism_turns),
            remains_rate: rate(self.remains, self.organism_turns),
            prey_rate: rate(self.prey, self.organism_turns),
            offspring_survival_rate: rate(self.survived, self.survival_eligible),
            counts: self,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Outcomes {
    pub counts: Counts,
    pub plankton_rate: Option<f64>,
    pub remains_rate: Option<f64>,
    pub prey_rate: Option<f64>,
    pub offspring_survival_rate: Option<f64>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct IntervalMetrics {
    pub tick: u64,
    pub pop: u32,
    #[serde(flatten)]
    pub outcomes: Outcomes,
}

pub type Rate = fn(&Outcomes) -> Option<f64>;

pub const RATES: [(&str, Rate); 4] = [
    ("plankton_rate", |o| o.plankton_rate),
    ("remains_rate", |o| o.remains_rate),
    ("prey_rate", |o| o.prey_rate),
    ("offspring_survival_rate", |o| o.offspring_survival_rate),
];

#[derive(Debug, Clone, Serialize)]
pub struct Scorecard {
    pub window_start_tick: u64,
    pub window_end_tick: u64,
    pub survival_age: usize,
    pub living_descendants: u32,
    #[serde(flatten)]
    pub outcomes: Outcomes,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Interval {
    tick: u64,
    pop: u32,
    counts: Counts,
}

#[derive(Debug, Serialize, Deserialize)]
struct Cohort {
    born: u64,
    living: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IntervalSeries {
    report_every: NonZeroU64,
    closed: Vec<Interval>,
    open: Interval,
    cohorts: VecDeque<Cohort>,
}

impl IntervalSeries {
    pub fn new(report_every: u64) -> Self {
        Self {
            report_every: NonZeroU64::new(report_every).expect("report cadence must be positive"),
            closed: Vec::new(),
            open: Interval::default(),
            cohorts: VecDeque::with_capacity(SURVIVAL_AGE),
        }
    }

    pub fn report_every(&self) -> u64 {
        self.report_every.get()
    }

    pub(crate) fn record_death(&mut self, tick: u64, birth: Option<u64>) {
        self.open.counts.deaths += 1;
        if let Some(born) = birth {
            let age = tick - born;
            if age <= self.cohorts.len() as u64 {
                let index = self.cohorts.len() - age as usize;
                self.cohorts[index].living -= 1;
            }
        }
    }

    pub(crate) fn finish_tick(&mut self, tick: u64, sample: &EcoSample) {
        let births = u64::from(sample.births);
        let c = &mut self.open.counts;
        c.organism_turns += u64::from(sample.population);
        c.plankton += u64::from(sample.meals.plankton);
        c.remains += u64::from(sample.meals.remains);
        c.prey += u64::from(sample.meals.prey);
        c.kills += u64::from(sample.predations);
        c.births += births;
        if self.cohorts.len() == SURVIVAL_AGE {
            let cohort = self.cohorts.pop_front().unwrap();
            c.survival_eligible += cohort.born;
            c.survived += cohort.living;
        }
        self.cohorts.push_back(Cohort {
            born: births,
            living: births,
        });
        self.open.pop = sample.descendants;
        self.open.tick = tick;
        if tick.is_multiple_of(self.report_every.get()) {
            self.closed.push(std::mem::take(&mut self.open));
        }
    }

    fn rows(&self) -> impl DoubleEndedIterator<Item = &Interval> {
        self.closed
            .iter()
            .chain((self.open.tick > 0).then_some(&self.open))
    }

    pub fn interval_count(&self) -> usize {
        self.closed.len() + usize::from(self.open.tick > 0)
    }

    pub fn iter(&self) -> impl Iterator<Item = IntervalMetrics> + '_ {
        self.rows().map(|row| IntervalMetrics {
            tick: row.tick,
            pop: row.pop,
            outcomes: row.counts.outcomes(),
        })
    }

    pub fn scorecard(&self) -> Scorecard {
        let n = self.interval_count();
        let first = n - n.div_ceil(10);
        let mut counts = Counts::default();
        for row in self.rows().skip(first) {
            counts.add(&row.counts);
        }
        let last = self.rows().next_back();
        Scorecard {
            window_start_tick: self.closed[..first].last().map_or(0, |row| row.tick),
            window_end_tick: last.map_or(0, |row| row.tick),
            survival_age: SURVIVAL_AGE,
            living_descendants: last.map_or(0, |row| row.pop),
            outcomes: counts.outcomes(),
        }
    }
}
