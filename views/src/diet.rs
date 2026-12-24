use crate::output::num;
use serde::Serialize;
use universe::parts::Meals;

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub(super) struct Diet {
    plankton: f64,
    remains: f64,
    prey: f64,
}

impl Diet {
    pub fn add(&mut self, meals: Meals) {
        self.plankton += f64::from(meals.plankton);
        self.remains += f64::from(meals.remains);
        self.prey += f64::from(meals.prey);
    }

    pub fn per_100(self, turns: f64) -> Self {
        let rate = |bites: f64| 100.0 * bites / turns.max(1.0);
        Self {
            plankton: rate(self.plankton),
            remains: rate(self.remains),
            prey: rate(self.prey),
        }
    }

    pub fn living(self) -> &'static str {
        if self.plankton >= self.remains.max(self.prey) {
            "Grazer"
        } else if self.prey >= self.remains {
            "Hunter"
        } else {
            "Scavenger"
        }
    }

    pub fn cells(self) -> [String; 3] {
        [self.plankton, self.remains, self.prey].map(num)
    }
}
