use kernel::{OrganismId, Vec3};
use serde::{Deserialize, Serialize};
use strum::VariantArray;
use universe::parts::{Action, Cues, Drives, Meals, Senses, RIPE};
use universe::{Genome, Simulation, TickDelta};
use views::LiveInstinct;

pub const MAX_FOUNDERS: usize = 32;
const FAINT_PULL: f32 = 0.05;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldOrganismState {
    pub id: OrganismId,
    pub position: Vec3,
    pub generation: u64,
    pub age_turns: u64,
    pub facing: Vec3,
    pub energy: f32,
    pub wound: f32,
    #[serde(flatten)]
    pub meals: Meals,
    pub reproductions_count: u64,
    pub skin: Vec3,
    pub mouth: Vec3,
    #[serde(flatten)]
    pub act: Act,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Act {
    pub thrust: f32,
    pub lure: Option<Action>,
    pub pull: f32,
}

impl From<&universe::OrganismState> for Act {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let pulls = Action::VARIANTS.iter().zip(life.drives).zip(&life.cues);
        let (lure, pull) = pulls
            .map(|((&action, want), way)| (action, want * way.length()))
            .max_by(|(_, one), (_, other)| one.abs().total_cmp(&other.abs()))
            .expect("cues to follow");
        Self {
            thrust: life.thrust(),
            lure: (pull.abs() > FAINT_PULL).then_some(lure),
            pull,
        }
    }
}

impl From<&universe::OrganismState> for WorldOrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        Self {
            id: organism.id,
            position: organism.position,
            generation: organism.generation,
            age_turns: organism.age_turns,
            facing: organism.facing,
            energy: organism.energy,
            wound: life.wound,
            meals: life.meals,
            reproductions_count: organism.reproductions_count,
            skin: organism.genome.skin,
            mouth: organism.genome.mouth,
            act: organism.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshotView {
    pub turn: u64,
    pub rng_seed: u64,
    pub width: f32,
    pub organism_radius: f32,
    pub organisms: Vec<WorldOrganismState>,
}

impl From<&Simulation> for WorldSnapshotView {
    fn from(sim: &Simulation) -> Self {
        let organisms = sim.organisms().iter().map(WorldOrganismState::from);
        Self {
            turn: sim.turn(),
            rng_seed: sim.seed(),
            width: sim.world().width(),
            organism_radius: kernel::ORGANISM_RADIUS,
            organisms: organisms.collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals(
    OrganismId,
    Vec3,
    Vec3,
    f32,
    f32,
    f32,
    f32,
    u64,
    f32,
    Option<Action>,
    f32,
);

impl From<&universe::OrganismState> for Vitals {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let act = Act::from(organism);
        Self(
            organism.id,
            organism.position,
            organism.facing,
            organism.energy,
            life.wound,
            life.meals.water,
            life.meals.prey,
            organism.reproductions_count,
            act.thrust,
            act.lure,
            act.pull,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TickDeltaView {
    pub turn: u64,
    pub vitals: Vec<Vitals>,
    pub spawned: Vec<WorldOrganismState>,
    pub killed: Vec<OrganismId>,
}

pub fn killed(delta: &TickDelta) -> Vec<OrganismId> {
    let killed = delta.deaths.iter().filter(|o| o.life.wound > 0.0);
    killed.map(|o| o.id).collect()
}

impl TickDeltaView {
    pub fn new(delta: TickDelta, sim: &Simulation) -> Self {
        let newborns = sim.world().newborns().iter();
        Self {
            turn: delta.turn,
            vitals: sim.organisms().iter().map(Vitals::from).collect(),
            spawned: newborns.map(WorldOrganismState::from).collect(),
            killed: killed(&delta),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", content = "data")]
#[allow(clippy::large_enum_variant)]
pub enum StreamFrame {
    StateSnapshot(WorldSnapshotView),
    TickDelta(TickDeltaView),
    OrganismDetail(OrganismDetail),
    Saved { turn: u64 },
    Error(ApiError),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum StreamControl {
    Focus { id: Option<OrganismId> },
    Speed { tps: u32 },
    Seen,
    Pause,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TraitValue {
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismState {
    #[serde(flatten)]
    pub body: WorldOrganismState,
    pub ripe: f32,
    pub cues: Cues,
    pub senses: Senses,
    pub drives: Drives,
    pub traits: Vec<TraitValue>,
    pub instincts: Vec<LiveInstinct>,
    pub genome: Genome,
}

impl From<&universe::OrganismState> for OrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let (life, genome) = (&organism.life, &organism.genome);
        let traits = views::traits(genome).map(|(name, value)| TraitValue {
            name: name.to_owned(),
            value,
        });
        Self {
            body: organism.into(),
            ripe: RIPE,
            cues: life.cues,
            senses: life.senses,
            drives: life.drives,
            traits: traits.collect(),
            instincts: views::instincts_of(organism),
            genome: genome.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismDetail {
    pub turn: u64,
    pub organism: OrganismState,
}

impl OrganismDetail {
    pub fn lookup(sim: &Simulation, id: OrganismId) -> Option<Self> {
        let organism = sim.organism(id)?.into();
        let turn = sim.turn();
        Some(Self { turn, organism })
    }
}
