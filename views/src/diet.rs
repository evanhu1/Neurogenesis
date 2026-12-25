use crate::output::num;
use serde::Serialize;
use universe::parts::Meals;

const MOSTLY: f64 = 0.8;

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub(super) struct Diet {
    water: f64,
    prey: f64,
}

impl Diet {
    pub fn add(&mut self, meals: Meals) {
        self.water += f64::from(meals.water);
        self.prey += f64::from(meals.prey);
    }

    pub fn per_100(self, turns: f64) -> Self {
        let rate = |energy: f64| 100.0 * energy / turns.max(1.0);
        Self {
            water: rate(self.water),
            prey: rate(self.prey),
        }
    }

    pub fn living(self) -> &'static str {
        let all = self.water + self.prey;
        if self.water >= MOSTLY * all {
            "Drinker"
        } else if self.prey >= MOSTLY * all {
            "Hunter"
        } else {
            "Omnivore"
        }
    }

    pub fn cells(self) -> [String; 2] {
        [self.water, self.prey].map(num)
    }
}
