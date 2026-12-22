use super::*;

impl Simulation {
    pub(super) fn clear_turn_transient_state(&mut self) {
        for organism in self.organisms.iter_mut() {
            organism.damage_taken_last_turn = 0.0;
        }
    }

    pub(super) fn compact_organism_state(&mut self, removed: &[bool]) {
        debug_assert_eq!(removed.len(), self.organisms.len());
        if removed.iter().any(|&dead| dead) {
            let mut flags = removed.iter();
            self.organisms.retain(|_| !*flags.next().unwrap());
        }
    }

    pub(super) fn increment_age_for_survivors(&mut self, newborns: usize) {
        let survivors = self.organisms.len() - newborns;
        for organism in &mut self.organisms[..survivors] {
            organism.age_turns = organism.age_turns.saturating_add(1);
        }
    }

    pub(crate) fn refresh_population_metrics(&mut self) {
        self.metrics.organisms = self.organisms.len() as u32;
    }
}
