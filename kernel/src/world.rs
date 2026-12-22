use crate::space::{Body, Space};
use crate::{
    wrap, Death, EntityId, FoodId, FoodKind, FoodState, MetricsSnapshot, Organism, OrganismFacing,
    OrganismId, OrganismMove, Orientation, RemovedEntityPosition, ReproductionEvent, RgbColor,
    SimError, SpeciesId, TickDelta, Vec3, FOOD_RADIUS, ORGANISM_RADIUS,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct Newborn<G, L> {
    pub position: Vec3,
    pub facing: Orientation,
    pub energy: f32,
    pub color: RgbColor,
    pub genome: G,
    pub life: L,
}

const STRANGERS: usize = 64;

#[derive(Debug, Clone)]
struct Inheritance<G, L> {
    genome: G,
    life: L,
    color: RgbColor,
}

#[derive(Debug, Clone, Default)]
struct Turn {
    first_organism_id: u64,
    first_food_id: u64,
    dead: Vec<bool>,
    eaten: Vec<bool>,
    delta: TickDelta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "G: Serialize, L: Serialize",
    deserialize = "G: Deserialize<'de>, L: Deserialize<'de>"
))]
pub struct World<G, L> {
    seed: u64,
    turn: u64,
    width: u32,
    next_organism_id: u64,
    next_food_id: u64,
    organisms: Vec<Organism<G, L>>,
    foods: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
    #[serde(skip)]
    space: Space,
    #[serde(skip)]
    current: Turn,
    #[serde(skip)]
    strangers: Option<Vec<Inheritance<G, L>>>,
}

fn index_of<T, K: Ord>(rows: &[T], id: K, key: impl Fn(&T) -> K) -> Option<usize> {
    rows.binary_search_by_key(&id, key).ok()
}

fn compact<T>(rows: &mut Vec<T>, removed: &mut Vec<bool>) {
    if !removed.is_empty() {
        let mut flags = removed.iter();
        rows.retain(|_| !flags.next().copied().unwrap_or(false));
        removed.clear();
    }
}

fn flag(flags: &mut Vec<bool>, index: usize) {
    if flags.len() <= index {
        flags.resize(index + 1, false);
    }
    flags[index] = true;
}

fn flagged(flags: &[bool], index: usize) -> bool {
    flags.get(index).copied().unwrap_or(false)
}

impl<G, L> World<G, L> {
    pub(crate) fn new(width: u32, seed: u64) -> Self {
        Self {
            seed,
            turn: 0,
            width,
            next_organism_id: 0,
            next_food_id: 0,
            organisms: Vec::new(),
            foods: Vec::new(),
            metrics: MetricsSnapshot::default(),
            space: Space::new(width),
            current: Turn::default(),
            strangers: None,
        }
    }

    pub(crate) fn swap_inheritance(&mut self) {
        self.strangers = Some(Vec::with_capacity(STRANGERS));
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn turn(&self) -> u64 {
        self.turn
    }

    pub fn width(&self) -> f32 {
        self.space.width
    }

    pub fn volume(&self) -> u32 {
        self.width.pow(3)
    }

    pub fn space(&self) -> &Space {
        &self.space
    }

    pub fn organisms(&self) -> &[Organism<G, L>] {
        &self.organisms
    }

    pub fn organisms_mut(&mut self) -> &mut [Organism<G, L>] {
        &mut self.organisms
    }

    pub fn organisms_in_space(&mut self) -> (&mut [Organism<G, L>], &Space) {
        (&mut self.organisms, &self.space)
    }

    pub fn foods(&self) -> &[FoodState] {
        &self.foods
    }

    pub fn organism_index(&self, id: OrganismId) -> Option<usize> {
        index_of(&self.organisms, id, |o| o.id)
    }

    pub fn food_index(&self, id: FoodId) -> Option<usize> {
        index_of(&self.foods, id, |f| f.id)
    }

    pub fn is_present(&self, id: EntityId) -> bool {
        match id {
            EntityId::Organism(id) => self
                .organism_index(id)
                .is_some_and(|i| !flagged(&self.current.dead, i)),
            EntityId::Food(id) => self
                .food_index(id)
                .is_some_and(|i| !flagged(&self.current.eaten, i)),
        }
    }

    pub fn is_dead(&self, index: usize) -> bool {
        flagged(&self.current.dead, index)
    }

    pub fn is_newborn(&self, index: usize) -> bool {
        self.organisms[index].id.0 >= self.current.first_organism_id
    }

    pub fn newborns(&self) -> &[Organism<G, L>] {
        let first = self.current.first_organism_id;
        &self.organisms[self.organisms.partition_point(|o| o.id.0 < first)..]
    }

    pub fn found(&mut self, founder: Newborn<G, L>) -> OrganismId {
        let id = OrganismId(self.next_organism_id);
        self.settle(founder, SpeciesId(id.0), 0)
    }

    pub fn birth(&mut self, parent: usize, child: Newborn<G, L>) -> OrganismId
    where
        G: Clone + PartialEq,
        L: Clone,
    {
        let child = self.inherit(child);
        let energy = child.energy;
        let novel = child.genome != self.organisms[parent].genome;
        let (species, generation) = {
            let parent = &mut self.organisms[parent];
            parent.energy -= energy;
            parent.reproductions_count += 1;
            (parent.species_id, parent.generation.saturating_add(1))
        };
        let child_id = self.settle(child, species, generation);
        if novel {
            self.current.delta.novel_births.push(child_id);
        }
        let parent = &self.organisms[parent];
        self.current
            .delta
            .reproduction_events
            .push(ReproductionEvent {
                parent_id: parent.id,
                parent_species_id: parent.species_id,
                parent_age_turns: parent.age_turns,
                parent_generation: parent.generation,
                investment_energy: energy,
                parent_energy_after_event: parent.energy,
                child_id,
            });
        child_id
    }

    fn inherit(&mut self, mut child: Newborn<G, L>) -> Newborn<G, L>
    where
        G: Clone,
        L: Clone,
    {
        let Some(strangers) = &mut self.strangers else {
            return child;
        };
        if strangers.len() < STRANGERS {
            strangers.push(Inheritance {
                genome: child.genome.clone(),
                life: child.life.clone(),
                color: child.color,
            });
            return child;
        }
        let draw = (self.seed ^ self.next_organism_id).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let stranger = &mut strangers[draw as usize % STRANGERS];
        std::mem::swap(&mut child.genome, &mut stranger.genome);
        std::mem::swap(&mut child.life, &mut stranger.life);
        std::mem::swap(&mut child.color, &mut stranger.color);
        child
    }

    fn settle(
        &mut self,
        newborn: Newborn<G, L>,
        species: SpeciesId,
        generation: u64,
    ) -> OrganismId {
        debug_assert!(!self.space.blocked(newborn.position, ORGANISM_RADIUS));
        let id = OrganismId(self.next_organism_id);
        self.next_organism_id += 1;
        let organism = Organism {
            id,
            species_id: species,
            position: newborn.position,
            generation,
            age_turns: 0,
            facing: newborn.facing,
            energy: newborn.energy,
            reproductions_count: 0,
            color: newborn.color,
            genome: newborn.genome,
            life: newborn.life,
        };
        self.space.insert(Body::organism(&organism));
        self.organisms.push(organism);
        id
    }

    pub fn kill(&mut self, index: usize, cause: Death) {
        debug_assert!(!self.is_dead(index));
        let Organism { id, position, .. } = self.organisms[index];
        let entity_id = EntityId::Organism(id);
        flag(&mut self.current.dead, index);
        self.space.remove(position, entity_id);
        self.remember_removal(entity_id, position);
        match cause {
            Death::Starvation => self.metrics.starvations_last_turn += 1,
            Death::Age => self.metrics.age_deaths_last_turn += 1,
            Death::Predation => self.metrics.predations_last_turn += 1,
            Death::Other => {}
        }
    }

    pub fn turn_to(&mut self, index: usize, facing: Orientation) {
        let organism = &mut self.organisms[index];
        if organism.facing != facing {
            organism.facing = facing;
            let id = organism.id;
            let updates = &mut self.current.delta.facing_updates;
            updates.push(OrganismFacing { id, facing });
        }
    }

    pub fn move_to(&mut self, index: usize, to: Vec3) {
        let organism = &mut self.organisms[index];
        let (id, from) = (organism.id, organism.position);
        organism.position = to;
        self.space.relocate(from, to, EntityId::Organism(id));
        let moves = &mut self.current.delta.moves;
        moves.push(OrganismMove { id, from, to });
    }

    pub fn grow(&mut self, position: Vec3, energy: f32, kind: FoodKind, color: RgbColor) -> FoodId {
        let food = FoodState {
            id: FoodId(self.next_food_id),
            position,
            energy,
            kind,
            color,
        };
        self.next_food_id += 1;
        self.space.insert(Body::food(&food));
        self.foods.push(food);
        FoodId(self.next_food_id - 1)
    }

    pub fn take_food(&mut self, id: FoodId) -> FoodState {
        let index = self.food_index(id).expect("indexed food");
        debug_assert!(!flagged(&self.current.eaten, index));
        let food = self.foods[index].clone();
        flag(&mut self.current.eaten, index);
        self.space.remove(food.position, EntityId::Food(id));
        self.remember_removal(EntityId::Food(id), food.position);
        food
    }

    fn remember_removal(&mut self, entity_id: EntityId, position: Vec3) {
        let removed = &mut self.current.delta.removed_positions;
        removed.push(RemovedEntityPosition {
            entity_id,
            position,
        });
    }

    pub fn clear_removed(&mut self) {
        compact(&mut self.organisms, &mut self.current.dead);
        compact(&mut self.foods, &mut self.current.eaten);
    }

    pub(crate) fn begin_turn(&mut self) {
        self.current.first_organism_id = self.next_organism_id;
        self.current.first_food_id = self.next_food_id;
        self.metrics = MetricsSnapshot {
            total_consumptions: self.metrics.total_consumptions,
            ..MetricsSnapshot::default()
        };
    }

    pub(crate) fn end_turn(&mut self) -> TickDelta {
        self.clear_removed();
        debug_assert_eq!(self.space.len, self.organisms.len() + self.foods.len());
        let grown = self.organisms.len() - self.newborns().len();
        for organism in &mut self.organisms[..grown] {
            organism.age_turns = organism.age_turns.saturating_add(1);
        }
        self.turn = self.turn.saturating_add(1);
        let mut delta = std::mem::take(&mut self.current.delta);
        self.metrics.turns = self.turn;
        self.metrics.reproductions_last_turn = delta.reproduction_events.len() as u64;
        self.count_population();
        let first = self.current.first_food_id;
        delta.food_spawned = self.foods[self.foods.partition_point(|f| f.id.0 < first)..].to_vec();
        delta.turn = self.turn;
        delta.metrics = self.metrics.clone();
        delta
    }

    pub(crate) fn count_population(&mut self) {
        self.metrics.organisms = self.organisms.len() as u32;
    }

    pub fn replace_bodies(
        &mut self,
        organisms: Vec<Organism<G, L>>,
        foods: Vec<FoodState>,
    ) -> Result<(), SimError> {
        self.next_organism_id = organisms.last().map_or(0, |o| o.id.0 + 1);
        self.next_food_id = foods.last().map_or(0, |f| f.id.0 + 1);
        self.organisms = organisms;
        self.foods = foods;
        self.turn = 0;
        self.current = Turn::default();
        self.metrics = MetricsSnapshot::default();
        self.count_population();
        self.space = self.checked_space()?;
        Ok(())
    }

    pub(crate) fn restore_space(&mut self) -> Result<(), SimError> {
        self.space = self.checked_space()?;
        self.current.first_organism_id = self.next_organism_id;
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<(), SimError> {
        if self.space != self.checked_space()? {
            return Err(SimError::InvalidState("stale spatial index".into()));
        }
        Ok(())
    }

    fn checked_space(&self) -> Result<Space, SimError> {
        let invalid = |message: String| Err(SimError::InvalidState(message));
        check_width(self.width).map_err(SimError::InvalidState)?;
        if !self.organisms.is_sorted_by(|a, b| a.id < b.id)
            || !self.foods.is_sorted_by(|a, b| a.id < b.id)
        {
            return invalid("organisms and foods must be sorted by ascending id".into());
        }
        if self
            .organisms
            .last()
            .is_some_and(|o| o.id.0 >= self.next_organism_id)
            || self
                .foods
                .last()
                .is_some_and(|f| f.id.0 >= self.next_food_id)
        {
            return invalid("the next id must be greater than every live id".into());
        }
        if self.metrics.organisms != self.organisms.len() as u32 {
            return invalid("recorded population does not match the organisms".into());
        }
        let mut space = Space::new(self.width);
        let width = space.width;
        for o in &self.organisms {
            if wrap(o.position, width) != o.position
                || !o.facing.0.is_normalized()
                || !o.energy.is_finite()
                || space.blocked(o.position, ORGANISM_RADIUS)
            {
                return invalid(format!("invalid or overlapping organism {:?}", o.id));
            }
            space.insert(Body::organism(o));
        }
        for f in &self.foods {
            if wrap(f.position, width) != f.position
                || !f.energy.is_finite()
                || f.energy <= 0.0
                || space.blocked(f.position, FOOD_RADIUS)
            {
                return invalid(format!("invalid or overlapping food {:?}", f.id));
            }
            space.insert(Body::food(f));
        }
        Ok(space)
    }
}

pub(crate) fn check_width(width: u32) -> Result<(), String> {
    if width < 2 {
        return Err("the world must be at least two units wide".into());
    }
    if width.checked_pow(3).is_none() {
        return Err("the world volume must fit into u32".into());
    }
    Ok(())
}
