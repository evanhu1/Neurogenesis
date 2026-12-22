use kernel::FoodKind;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::num::NonZeroU64;
use universe::{ActionRecord, MouthAction};

pub const SURVIVAL_AGE: usize = 100;

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub struct Counts {
    pub organism_turns: u64,
    pub plant_meals: u64,
    pub prey_meals: u64,
    pub carrion_meals: u64,
    pub prey_opportunities: u64,
    pub attacks_in_reach: u64,
    pub kills: u64,
    pub births: u64,
    pub deaths: u64,
    pub survival_eligible: u64,
    pub survived: u64,
}

impl Counts {
    pub(crate) fn add(&mut self, other: &Self) {
        self.organism_turns += other.organism_turns;
        self.plant_meals += other.plant_meals;
        self.prey_meals += other.prey_meals;
        self.carrion_meals += other.carrion_meals;
        self.prey_opportunities += other.prey_opportunities;
        self.attacks_in_reach += other.attacks_in_reach;
        self.kills += other.kills;
        self.births += other.births;
        self.deaths += other.deaths;
        self.survival_eligible += other.survival_eligible;
        self.survived += other.survived;
    }

    pub fn outcomes(self) -> Outcomes {
        let rate = |n: u64, d: u64| (d != 0).then(|| n as f64 / d as f64);
        Outcomes {
            plant_consumption_rate: rate(self.plant_meals, self.organism_turns),
            prey_consumption_rate: rate(self.prey_meals, self.organism_turns),
            carrion_consumption_rate: rate(self.carrion_meals, self.organism_turns),
            attack_opportunity_rate: rate(self.attacks_in_reach, self.prey_opportunities),
            offspring_survival_rate: rate(self.survived, self.survival_eligible),
            counts: self,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Outcomes {
    pub counts: Counts,
    pub plant_consumption_rate: Option<f64>,
    pub prey_consumption_rate: Option<f64>,
    pub carrion_consumption_rate: Option<f64>,
    pub attack_opportunity_rate: Option<f64>,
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

pub const RATES: [(&str, Rate); 5] = [
    ("plant_consumption_rate", |o| o.plant_consumption_rate),
    ("prey_consumption_rate", |o| o.prey_consumption_rate),
    ("carrion_consumption_rate", |o| o.carrion_consumption_rate),
    ("attack_opportunity_rate", |o| o.attack_opportunity_rate),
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

    pub(crate) fn record_action(&mut self, record: &ActionRecord) {
        let c = &mut self.open.counts;
        c.organism_turns += 1;
        if record.prey_in_reach {
            c.prey_opportunities += 1;
            c.attacks_in_reach += u64::from(record.motors.mouth == Some(MouthAction::Attack));
        }
        match record.meal {
            Some(FoodKind::Plant) => c.plant_meals += 1,
            Some(FoodKind::Corpse) if record.motors.mouth == Some(MouthAction::Attack) => {
                c.prey_meals += 1
            }
            Some(FoodKind::Corpse) => c.carrion_meals += 1,
            None => {}
        }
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

    pub(crate) fn finish_tick(&mut self, tick: u64, descendants: u32, births: u64, kills: u64) {
        let c = &mut self.open.counts;
        c.births += births;
        c.kills += kills;
        if self.cohorts.len() == SURVIVAL_AGE {
            let cohort = self.cohorts.pop_front().unwrap();
            c.survival_eligible += cohort.born;
            c.survived += cohort.living;
        }
        self.cohorts.push_back(Cohort {
            born: births,
            living: births,
        });
        self.open.pop = descendants;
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
