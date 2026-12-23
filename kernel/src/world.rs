use crate::space::{Body, Space};
use crate::{
    wrap, Changes, EntityId, Item, ItemDrift, ItemId, Organism, OrganismFacing, OrganismId,
    OrganismMove, OrganismOf, Orientation, RemovedEntityPosition, ReproductionEvent, RgbColor,
    SimError, TickDelta, Universe, Vec3, ITEM_RADIUS, ORGANISM_RADIUS,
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

type Scene<'a, U> = (
    &'a mut [OrganismOf<U>],
    &'a [Item<<U as Universe>::Kind>],
    &'a Space,
);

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
    first_item_id: u64,
    dead: Vec<bool>,
    taken: Vec<bool>,
    changes: Changes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct World<U: Universe> {
    seed: u64,
    turn: u64,
    width: u32,
    next_organism_id: u64,
    next_item_id: u64,
    organisms: Vec<OrganismOf<U>>,
    items: Vec<Item<U::Kind>>,
    pub metrics: U::Metrics,
    #[serde(skip)]
    space: Space,
    #[serde(skip)]
    current: Turn,
    #[serde(skip)]
    strangers: Option<Vec<Inheritance<U::Genome, U::Life>>>,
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

impl<U: Universe> World<U> {
    pub(crate) fn new(width: u32, seed: u64) -> Self {
        Self {
            seed,
            turn: 0,
            width,
            next_organism_id: 0,
            next_item_id: 0,
            organisms: Vec::new(),
            items: Vec::new(),
            metrics: U::Metrics::default(),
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

    pub fn organisms(&self) -> &[OrganismOf<U>] {
        &self.organisms
    }

    pub fn organisms_mut(&mut self) -> &mut [OrganismOf<U>] {
        &mut self.organisms
    }

    pub fn organisms_in_space(&mut self) -> Scene<'_, U> {
        (&mut self.organisms, &self.items, &self.space)
    }

    pub fn items(&self) -> &[Item<U::Kind>] {
        &self.items
    }

    pub fn organism_index(&self, id: OrganismId) -> Option<usize> {
        index_of(&self.organisms, id, |o| o.id)
    }

    pub fn item_index(&self, id: ItemId) -> Option<usize> {
        index_of(&self.items, id, |i| i.id)
    }

    pub fn is_present(&self, id: EntityId) -> bool {
        match id {
            EntityId::Organism(id) => self
                .organism_index(id)
                .is_some_and(|i| !flagged(&self.current.dead, i)),
            EntityId::Item(id) => self
                .item_index(id)
                .is_some_and(|i| !flagged(&self.current.taken, i)),
        }
    }

    pub fn is_dead(&self, index: usize) -> bool {
        flagged(&self.current.dead, index)
    }

    pub fn is_newborn(&self, index: usize) -> bool {
        self.organisms[index].id.0 >= self.current.first_organism_id
    }

    pub fn newborns(&self) -> &[OrganismOf<U>] {
        let first = self.current.first_organism_id;
        &self.organisms[self.organisms.partition_point(|o| o.id.0 < first)..]
    }

    pub fn found(&mut self, founder: Newborn<U::Genome, U::Life>) -> OrganismId {
        self.settle(founder, 0)
    }

    pub fn birth(&mut self, parent: usize, child: Newborn<U::Genome, U::Life>) -> OrganismId {
        let child = self.inherit(child);
        let energy = child.energy;
        let novel = child.genome != self.organisms[parent].genome;
        let generation = {
            let parent = &mut self.organisms[parent];
            parent.energy -= energy;
            parent.reproductions_count += 1;
            parent.generation.saturating_add(1)
        };
        let child_id = self.settle(child, generation);
        if novel {
            self.current.changes.novel_births.push(child_id);
        }
        let parent = &self.organisms[parent];
        self.current
            .changes
            .reproduction_events
            .push(ReproductionEvent {
                parent_id: parent.id,
                parent_age_turns: parent.age_turns,
                parent_generation: parent.generation,
                investment_energy: energy,
                parent_energy_after_event: parent.energy,
                child_id,
            });
        child_id
    }

    fn inherit(&mut self, mut child: Newborn<U::Genome, U::Life>) -> Newborn<U::Genome, U::Life> {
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

    fn settle(&mut self, newborn: Newborn<U::Genome, U::Life>, generation: u64) -> OrganismId {
        debug_assert!(!self.space.blocked(newborn.position, ORGANISM_RADIUS));
        let id = OrganismId(self.next_organism_id);
        self.next_organism_id += 1;
        let organism = Organism {
            id,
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

    pub fn kill(&mut self, index: usize) {
        debug_assert!(!self.is_dead(index));
        let Organism { id, position, .. } = self.organisms[index];
        let entity_id = EntityId::Organism(id);
        flag(&mut self.current.dead, index);
        self.space.remove(position, entity_id);
        self.remember_removal(entity_id, position);
    }

    pub fn turn_to(&mut self, index: usize, facing: Orientation) {
        let organism = &mut self.organisms[index];
        if organism.facing != facing {
            organism.facing = facing;
            let id = organism.id;
            let updates = &mut self.current.changes.facing_updates;
            updates.push(OrganismFacing { id, facing });
        }
    }

    pub fn move_to(&mut self, index: usize, to: Vec3) {
        let organism = &mut self.organisms[index];
        let (id, from) = (organism.id, organism.position);
        organism.position = to;
        self.space.relocate(from, to, EntityId::Organism(id));
        let moves = &mut self.current.changes.moves;
        moves.push(OrganismMove { id, from, to });
    }

    pub fn place(&mut self, position: Vec3, energy: f32, kind: U::Kind, color: RgbColor) -> ItemId {
        let id = ItemId(self.next_item_id);
        let item = Item {
            id,
            position,
            energy,
            kind,
            color,
        };
        self.next_item_id += 1;
        self.space.insert(Body::item(&item));
        self.items.push(item);
        id
    }

    pub fn take(&mut self, id: ItemId) -> Item<U::Kind> {
        let index = self.item_index(id).expect("indexed item");
        debug_assert!(!flagged(&self.current.taken, index));
        let item = self.items[index].clone();
        flag(&mut self.current.taken, index);
        self.space.remove(item.position, EntityId::Item(id));
        self.remember_removal(EntityId::Item(id), item.position);
        item
    }

    pub fn drift(&mut self, index: usize, to: Vec3) {
        let item = &mut self.items[index];
        let (id, from) = (item.id, item.position);
        item.position = to;
        self.space.relocate(from, to, EntityId::Item(id));
        self.current.changes.drifts.push(ItemDrift { id, to });
    }

    pub fn nibble(&mut self, id: ItemId, energy: f32) {
        let index = self.item_index(id).expect("indexed item");
        self.items[index].energy -= energy;
    }

    fn remember_removal(&mut self, entity_id: EntityId, position: Vec3) {
        let removed = &mut self.current.changes.removed_positions;
        removed.push(RemovedEntityPosition {
            entity_id,
            position,
        });
    }

    pub fn clear_removed(&mut self) {
        compact(&mut self.organisms, &mut self.current.dead);
        compact(&mut self.items, &mut self.current.taken);
    }

    pub(crate) fn begin_turn(&mut self) {
        self.current.first_organism_id = self.next_organism_id;
        self.current.first_item_id = self.next_item_id;
    }

    pub(crate) fn end_turn(&mut self) -> TickDelta<U::Kind, U::Metrics> {
        self.clear_removed();
        debug_assert_eq!(self.space.len, self.organisms.len() + self.items.len());
        let grown = self.organisms.len() - self.newborns().len();
        for organism in &mut self.organisms[..grown] {
            organism.age_turns = organism.age_turns.saturating_add(1);
        }
        self.turn = self.turn.saturating_add(1);
        let first = self.current.first_item_id;
        let Changes {
            moves,
            facing_updates,
            removed_positions,
            reproduction_events,
            novel_births,
            drifts,
        } = std::mem::take(&mut self.current.changes);
        TickDelta {
            turn: self.turn,
            population: self.organisms.len(),
            moves,
            facing_updates,
            removed_positions,
            reproduction_events,
            novel_births,
            drifts,
            items_added: self.items[self.items.partition_point(|i| i.id.0 < first)..].to_vec(),
            metrics: self.metrics.clone(),
        }
    }

    pub fn replace_bodies(
        &mut self,
        organisms: Vec<OrganismOf<U>>,
        items: Vec<Item<U::Kind>>,
    ) -> Result<(), SimError> {
        self.next_organism_id = organisms.last().map_or(0, |o| o.id.0 + 1);
        self.next_item_id = items.last().map_or(0, |i| i.id.0 + 1);
        self.organisms = organisms;
        self.items = items;
        self.turn = 0;
        self.current = Turn::default();
        self.metrics = U::Metrics::default();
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
            || !self.items.is_sorted_by(|a, b| a.id < b.id)
        {
            return invalid("organisms and items must be sorted by ascending id".into());
        }
        if self
            .organisms
            .last()
            .is_some_and(|o| o.id.0 >= self.next_organism_id)
            || self
                .items
                .last()
                .is_some_and(|i| i.id.0 >= self.next_item_id)
        {
            return invalid("the next id must be greater than every live id".into());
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
        for i in &self.items {
            if wrap(i.position, width) != i.position
                || !i.energy.is_finite()
                || i.energy <= 0.0
                || space.blocked(i.position, ITEM_RADIUS)
            {
                return invalid(format!("invalid or overlapping item {:?}", i.id));
            }
            space.insert(Body::item(i));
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
