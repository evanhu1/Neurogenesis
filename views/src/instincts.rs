use crate::output::{num, write_json};
use crate::selection::select;
use crate::ReadCtx;
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use universe::parts::{ActionType, Brain as _, Genome as _, SensoryReceptor};
use universe::{BrainState, OrganismState};

const STRONG: f32 = 0.3;
const COMMON: f64 = 0.2;

#[derive(Clone, Copy)]
struct Instinct {
    sense: SensoryReceptor,
    act: ActionType,
    weight: f32,
}

impl fmt::Display for Instinct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let response = response(self.act, self.weight > 0.0);
        write!(f, "{response} when {}", moment(self.sense))
    }
}

fn response(act: ActionType, more: bool) -> &'static str {
    match (act, more) {
        (ActionType::Thrust, true) => "speeds up",
        (ActionType::Thrust, false) => "slows down",
        (ActionType::Yaw, true) => "veers right",
        (ActionType::Yaw, false) => "veers left",
        (ActionType::Pitch, true) => "climbs",
        (ActionType::Pitch, false) => "dives",
        (ActionType::Mouth, true) => "eats",
        (ActionType::Mouth, false) => "attacks",
        (ActionType::Reproduce, true) => "is keener to breed",
        (ActionType::Reproduce, false) => "puts off breeding",
        (ActionType::WantFood, true) => "seeks food harder",
        (ActionType::WantFood, false) => "forgets food",
        (ActionType::WantMate, true) => "seeks a mate",
        (ActionType::WantMate, false) => "avoids mates",
        (ActionType::WantKin, true) => "draws close to its kind",
        (ActionType::WantKin, false) => "keeps apart from its kind",
        (ActionType::WantThreat, true) => "braves danger",
        (ActionType::WantThreat, false) => "turns from danger",
        (ActionType::WantLight, true) => "makes for the light",
        (ActionType::WantLight, false) => "makes for the dark",
    }
}

fn moment(sense: SensoryReceptor) -> &'static str {
    match sense {
        SensoryReceptor::Food => "food is near",
        SensoryReceptor::Mate => "a mate is calling",
        SensoryReceptor::Kin => "its kind is near",
        SensoryReceptor::Threat => "danger is near",
        SensoryReceptor::Light => "the light is strong",
        SensoryReceptor::Course => "its goal lies straight ahead",
        SensoryReceptor::Taste => "it touches food",
        SensoryReceptor::Likeness => "it touches its own kind",
        SensoryReceptor::Size => "it touches something bigger",
        SensoryReceptor::Energy => "it has energy to spare",
        SensoryReceptor::Fullness => "its gut is full",
        SensoryReceptor::Health => "it is fit and rested",
        SensoryReceptor::Pain => "it is hurt",
    }
}

fn strong(network: &BrainState) -> Vec<Instinct> {
    let mut strong = Vec::new();
    for sensor in &network.sensory {
        for edge in &sensor.synapses {
            let act = ActionType::from_neuron_id(edge.post_neuron_id);
            if let Some(act) = act.filter(|_| edge.weight.abs() >= STRONG) {
                strong.push(Instinct {
                    sense: sensor.receptor,
                    act,
                    weight: edge.weight,
                });
            }
        }
    }
    strong.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    strong
}

pub fn instincts_of(network: &BrainState) -> Vec<String> {
    strong(network).iter().map(Instinct::to_string).collect()
}

#[derive(Serialize)]
struct InstinctsView {
    turn: u64,
    guilds: Vec<GuildInstincts>,
}

#[derive(Serialize)]
struct GuildInstincts {
    guild: String,
    living: usize,
    instincts: Vec<SharedInstinct>,
}

#[derive(Serialize)]
struct SharedInstinct {
    says: String,
    share: f64,
    weight: f64,
}

fn shared(living: &[&OrganismState]) -> Vec<SharedInstinct> {
    let mut found: BTreeMap<_, (Instinct, usize, f64)> = BTreeMap::new();
    let networks = living.iter().filter_map(|o| o.life.brain.network());
    for instinct in networks.flat_map(strong) {
        let more = instinct.weight > 0.0;
        let key = (instinct.sense as usize, instinct.act as usize, more);
        let (_, holders, total) = found.entry(key).or_insert((instinct, 0, 0.0));
        *holders += 1;
        *total += f64::from(instinct.weight);
    }
    let shared = found.into_values().map(|(instinct, holders, total)| {
        let holders = holders as f64;
        SharedInstinct {
            says: instinct.to_string(),
            share: holders / living.len() as f64,
            weight: total / holders,
        }
    });
    let mut common: Vec<_> = shared.filter(|instinct| instinct.share >= COMMON).collect();
    common.sort_by(|a, b| b.share.total_cmp(&a.share));
    common
}

pub fn instincts(ctx: &ReadCtx, expression: Option<&str>, out: &mut impl Write) -> Result<()> {
    let (hunters, grazers): (Vec<_>, Vec<_>) = select(ctx, expression)?
        .into_iter()
        .partition(|o| o.genome.body().diet > 0.5);
    let guild = |name: &str, living: Vec<&OrganismState>| GuildInstincts {
        guild: name.to_owned(),
        living: living.len(),
        instincts: shared(&living),
    };
    let view = InstinctsView {
        turn: ctx.sim.turn(),
        guilds: vec![guild("Grazers", grazers), guild("Hunters", hunters)],
    };
    if ctx.format.is_json() {
        return write_json(out, view);
    }
    for guild in &view.guilds {
        writeln!(out, "{}, {} living", guild.guild, guild.living)?;
        for instinct in &guild.instincts {
            let (percent, weight) = (100.0 * instinct.share, num(instinct.weight));
            writeln!(out, "  {percent:>3.0}%  {} ({weight})", instinct.says)?;
        }
    }
    Ok(())
}
