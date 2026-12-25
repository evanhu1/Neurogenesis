use crate::space::Space;
use crate::{
    wrap, DeltaOf, Organism, OrganismId, OrganismMove, OrganismOf, ReproductionEvent, SimError,
    TickDelta, Universe, Vec3,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct Newborn<G, L> {
    pub position: Vec3,
    pub facing: Vec3,
    pub energy: f32,
    pub genome: G,
    pub life: L,
}

#[derive(Debug, Clone, Default)]
struct Turn {
    first_id: u64,
    moves: Vec<OrganismMove>,
    births: Vec<ReproductionEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct World<U: Universe> {
    seed: u64,
    turn: u64,
    width: u32,
    next_id: u64,
    organisms: Vec<OrganismOf<U>>,
    #[serde(skip)]
    space: Space,
    #[serde(skip)]
    current: Turn,
    #[serde(skip)]
    dead: Vec<OrganismOf<U>>,
}

impl<U: Universe> World<U> {
    pub(crate) fn new(width: u32, seed: u64) -> Self {
        Self {
            seed,
            turn: 0,
            width,
            next_id: 0,
            organisms: Vec::new(),
            space: Space::new(width),
            current: Turn::default(),
            dead: Vec::new(),
        }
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

    #[inline(always)]
    pub fn neighbors(&self, index: usize, reach: f32, mut feel: impl FnMut(usize, Vec3, f32)) {
        let position = self.organisms[index].position;
        self.space.any_near(position, reach, |body, way, d2| {
            if body as usize != index {
                feel(body as usize, way, d2);
            }
            false
        });
    }

    pub fn way(&self, from: usize, to: usize) -> Vec3 {
        let way = self.organisms[to].position - self.organisms[from].position;
        way - self.width() * (way / self.width()).round()
    }

    pub fn organisms(&self) -> &[OrganismOf<U>] {
        &self.organisms
    }

    pub fn organisms_mut(&mut self) -> &mut [OrganismOf<U>] {
        &mut self.organisms
    }

    pub fn organism_index(&self, id: OrganismId) -> Option<usize> {
        self.organisms.binary_search_by_key(&id, |o| o.id).ok()
    }

    pub fn newborns(&self) -> &[OrganismOf<U>] {
        let first = self.current.first_id;
        &self.organisms[self.organisms.partition_point(|o| o.id.0 < first)..]
    }

    pub fn found(&mut self, founder: Newborn<U::Genome, U::Life>) {
        self.settle(founder, 0);
    }

    pub fn birth(&mut self, parent: usize, child: Newborn<U::Genome, U::Life>) {
        let generation = self.organisms[parent].generation.saturating_add(1);
        if !self.settle(child, generation) {
            return;
        }
        let (child, others) = self.organisms.split_last_mut().unwrap();
        let parent = &mut others[parent];
        parent.energy -= child.energy;
        parent.reproductions_count += 1;
        self.current.births.push(ReproductionEvent {
            parent_id: parent.id,
            parent_age_turns: parent.age_turns,
            parent_generation: parent.generation,
            child_id: child.id,
            birthplace: child.position,
            novel: child.genome != parent.genome,
        });
    }

    fn settle(&mut self, newborn: Newborn<U::Genome, U::Life>, generation: u64) -> bool {
        let position = wrap(newborn.position, self.width());
        if self.space.blocked(position, None) {
            return false;
        }
        let id = OrganismId(self.next_id);
        self.next_id += 1;
        let organism = Organism {
            id,
            position,
            generation,
            age_turns: 0,
            facing: newborn.facing,
            energy: newborn.energy,
            reproductions_count: 0,
            genome: newborn.genome,
            life: newborn.life,
        };
        self.space
            .insert(self.organisms.len() as u32, organism.position);
        self.organisms.push(organism);
        true
    }

    pub fn move_to(&mut self, index: usize, to: Vec3) {
        let to = wrap(to, self.width());
        let organism = &mut self.organisms[index];
        let (id, from) = (organism.id, organism.position);
        if to == from || self.space.blocked(to, Some(index as u32)) {
            return;
        }
        organism.position = to;
        self.space.relocate(index as u32, from, to);
        self.current.moves.push(OrganismMove { id, from, to });
    }

    pub fn bury(&mut self, dead: impl Fn(&OrganismOf<U>) -> bool) {
        let mut names = Vec::with_capacity(self.organisms.len());
        let mut living = 0;
        for (body, o) in (0..).zip(&self.organisms) {
            names.push(living);
            if dead(o) {
                self.space.remove(body, o.position);
            } else {
                living += 1;
            }
        }
        if names.len() > living as usize {
            self.space.rename(&names);
            self.dead.extend(self.organisms.extract_if(.., |o| dead(o)));
        }
    }

    pub(crate) fn begin_turn(&mut self) {
        self.current.first_id = self.next_id;
    }

    pub(crate) fn end_turn(&mut self) -> DeltaOf<U> {
        debug_assert_eq!(self.space.len, self.organisms.len());
        let grown = self.organisms.len() - self.newborns().len();
        for organism in &mut self.organisms[..grown] {
            organism.age_turns = organism.age_turns.saturating_add(1);
        }
        self.turn = self.turn.saturating_add(1);
        let now = &mut self.current;
        TickDelta {
            turn: self.turn,
            moves: std::mem::take(&mut now.moves),
            deaths: std::mem::take(&mut self.dead),
            reproduction_events: std::mem::take(&mut now.births),
        }
    }

    pub fn replace_organisms(&mut self, organisms: Vec<OrganismOf<U>>) -> Result<(), SimError> {
        self.next_id = organisms.last().map_or(0, |o| o.id.0 + 1);
        self.organisms = organisms;
        self.turn = 0;
        self.current = Turn::default();
        self.space = self.checked_space()?;
        Ok(())
    }

    pub(crate) fn restore_space(&mut self) -> Result<(), SimError> {
        self.space = self.checked_space()?;
        self.current.first_id = self.next_id;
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
        if !self.organisms.is_sorted_by(|a, b| a.id < b.id) {
            return invalid("organisms must be sorted by ascending id".into());
        }
        if self
            .organisms
            .last()
            .is_some_and(|o| o.id.0 >= self.next_id)
        {
            return invalid("the next id must be greater than every live id".into());
        }
        let mut space = Space::new(self.width);
        let width = space.width;
        for (body, o) in (0..).zip(&self.organisms) {
            if wrap(o.position, width) != o.position
                || !o.facing.is_normalized()
                || !o.energy.is_finite()
                || space.blocked(o.position, None)
            {
                return invalid(format!("invalid or overlapping organism {:?}", o.id));
            }
            space.insert(body, o.position);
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
