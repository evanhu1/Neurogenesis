use crate::genes::traits;
use crate::kinds::{changed, changed_text, label, meals};
use crate::output::{num, table, write_json, Format, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, bail, Result};
use metrics::{LifeRecord, Lives};
use serde_json::{json, Map, Value};
use std::fmt::Write as _;
use std::io::Write;
use strum::{EnumString, VariantNames};
use universe::parts::{self, Brain as _, *};
use universe::{Brain, OrganismState, Settings};

const ANCESTORS: usize = 12;

pub fn life(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let alive = ctx.organism(id);
    let past = match ctx.lives() {
        Ok(lives) => lives.get(id).map(|record| (lives, record)),
        Err(_) => None,
    };
    if past.is_none() && alive.is_err() {
        bail!("no organism {id}, alive or recorded");
    }
    if ctx.format.is_json() {
        let past = past.map(|(lives, record)| {
            let ancestors: Vec<_> = lives.ancestors(id)[1..]
                .iter()
                .filter_map(|&id| lives.get(id))
                .map(|life| json!({ "life": life, "changed": changed(lives, &life) }))
                .collect();
            json!({ "life": record, "changed": changed(lives, &record),
                "kind": ctx.kinds().ok().map(|kinds| kinds.of(id)), "ancestors": ancestors })
        });
        return write_json(
            out,
            json!({ "id": id, "past": past, "now": alive.ok().map(|o| organism_json(ctx, o)) }),
        );
    }
    if let Some((lives, record)) = past {
        write_past(ctx, lives, &record, out)?;
    }
    match alive {
        Ok(o) => write_organism(ctx, o, out),
        Err(_) => Ok(()),
    }
}

fn write_past(ctx: &ReadCtx, lives: &Lives, life: &LifeRecord, out: &mut impl Write) -> Result<()> {
    let end = life.died.unwrap_or(ctx.sim.turn());
    let (plants, prey) = meals(ctx, life);
    writeln!(
        out,
        "organism {}, kind {}: born turn {}, {} at age {}, {} offspring, ate {plants} plants and {prey} prey",
        life.id,
        label(ctx.kinds()?.of(life.id)),
        life.born,
        if life.died.is_some() { "died" } else { "alive" },
        end - life.born,
        life.offspring,
    )?;
    let line = lives.ancestors(life.id);
    writeln!(
        out,
        "line of descent, newest first ({} of {} shown)",
        line.len().min(ANCESTORS),
        line.len()
    )?;
    let rows = line.iter().take(ANCESTORS).filter_map(|&id| {
        let life = lives.get(id)?;
        Some(vec![
            id.to_string(),
            label(ctx.kinds().ok()?.of(id)),
            life.born.to_string(),
            life.died.map_or("-".into(), |turn| turn.to_string()),
            life.offspring.to_string(),
            changed_text(&changed(lives, &life)),
        ])
    });
    let header = ["id", "kind", "born", "died", "offspring", "changed"];
    table(out, &header, &rows.collect::<Vec<_>>()).map_err(Into::into)
}

fn organism_json(ctx: &ReadCtx, o: &OrganismState) -> Value {
    let universe = ctx.sim.universe();
    let limits = universe.limits();
    let traits = traits(&o.genome).map(|(name, v)| (name.to_owned(), json!(v)));
    let decision = universe.action_record(o.id).map(|rec| {
        json!({
            "motors": rec.motors,
            "moved": rec.moved,
            "mouth_succeeded": rec.mouth_succeeded,
            "motor_energy_cost": rec.motors.effort() * limits.motor_energy_cost,
            "reproduction_available": rec.reproduction_available,
            "food_in_range": rec.food_in_range,
            "prey_in_reach": rec.prey_in_reach,
            "meal": rec.meal,
        })
    });
    json!({
        "position": o.position, "forward": o.facing.forward(), "energy": o.energy,
        "health": o.life.health, "max_health": o.life.max_health, "age": o.age_turns,
        "generation": o.generation, "species": o.species_id,
        "plants": o.life.plant_consumptions_count, "prey": o.life.prey_consumptions_count,
        "reproductions": o.reproductions_count,
        "reproduction_ready": universe.reproduction_ready(ctx.sim.world(), o),
        "genome": o.genome, "traits": traits.collect::<Map<_, _>>(),
        "synapses": o.life.brain.network().map(|n| n.synapse_count),
        "inputs": o.life.brain.network().map(sensory_rows),
        "drives": motor_outputs(o), "decision": decision,
    })
}

fn write_organism(ctx: &ReadCtx, o: &OrganismState, out: &mut impl Write) -> Result<()> {
    let universe = ctx.sim.universe();
    writeln!(
        out,
        "now: energy {}, health {}/{}, generation {}, founder line {}, at {:.2} facing {:.2}, {} to split",
        num(o.energy.into()),
        num(o.life.health.into()),
        num(o.life.max_health.into()),
        o.generation,
        o.species_id.0,
        o.position,
        o.facing.forward(),
        if universe.reproduction_ready(ctx.sim.world(), o) {
            "ready"
        } else {
            "not ready"
        }
    )?;
    let traits = traits(&o.genome).map(|(name, value)| format!("{name} {}", num(value)));
    writeln!(out, "traits: {}", traits.collect::<Vec<_>>().join(", "))?;
    if let Some(network) = o.life.brain.network() {
        let active = network
            .sensory
            .iter()
            .filter(|s| s.neuron.activation != 0.0);
        let inputs: Vec<_> = active
            .map(|s| {
                let value = num(s.neuron.activation.into());
                format!("{} {value}", receptor_label(&s.receptor))
            })
            .collect();
        writeln!(out, "inputs, zeros left out: {}", inputs.join(", "))?;
    }
    let drives = ActionType::ALL.iter().zip(o.life.drives);
    let drives = drives.map(|(motor, drive)| format!("{motor:?} {}", num(drive.into())));
    writeln!(out, "drives: {}", drives.collect::<Vec<_>>().join(", "))?;
    if let Some(rec) = universe.action_record(o.id) {
        let motors = rec.motors;
        writeln!(
            out,
            "last turn: {}, split {}, moved {}, ate {}, food in reach {}, prey in reach {}",
            motors
                .mouth
                .map_or("mouth still".into(), |mouth| format!("{mouth:?}")),
            motors.reproduce,
            rec.moved,
            rec.meal
                .map_or("nothing".into(), |meal| format!("{meal:?}")),
            rec.food_in_range,
            rec.prey_in_reach
        )?;
    }
    Ok(())
}

pub fn brain(ctx: &ReadCtx, id: u64, view: BrainView, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let o = ctx.organism(id)?;
    let rec = ctx.sim.universe().action_record(o.id);
    let network = o
        .life
        .brain
        .network()
        .ok_or_else(|| anyhow!("this universe's organisms have no neural network to show"))?;

    match view {
        BrainView::Summary => brain_summary(o, network, ctx.sim.settings(), rec, fmt, out),
        BrainView::Synapses => brain_synapses(id, network, fmt, out),
        BrainView::Activations => brain_activations(id, network, fmt, out),
        BrainView::Dot => brain_dot(id, network, fmt, out),
    }
}

#[derive(Default, EnumString, VariantNames)]
#[strum(serialize_all = "snake_case")]
pub enum BrainView {
    #[default]
    Summary,
    Synapses,
    Activations,
    Dot,
}

impl BrainView {
    pub fn parse(name: &str) -> Result<Self> {
        name.parse()
            .map_err(|_| anyhow!("unknown view `{name}` ({})", Self::names()))
    }

    pub fn names() -> String {
        Self::VARIANTS.join("|")
    }
}

fn motor_outputs(o: &OrganismState) -> Vec<Value> {
    ActionType::ALL
        .iter()
        .zip(o.life.drives)
        .map(|(motor, drive)| json!({ "action_type": motor, "activation": drive }))
        .collect()
}

fn sensory_rows(brain: &BrainState) -> Vec<Value> {
    brain
        .sensory
        .iter()
        .map(|sensor| {
            json!({
                "receptor": receptor_label(&sensor.receptor),
                "activation": round3(sensor.neuron.activation),
            })
        })
        .collect()
}

fn write_sensor(out: &mut impl Write, sensor: &SensoryNeuronState) -> std::io::Result<()> {
    writeln!(
        out,
        "    {:<22} {:>7.3}",
        receptor_label(&sensor.receptor),
        sensor.neuron.activation
    )
}

const TOP_SYNAPSES: usize = 12;

fn neuron_label(id: NeuronId) -> String {
    if id.0 >= ACTION_NEURON_ID_BASE {
        if let Some(a) = ActionType::from_neuron_id(id) {
            return format!("act:{a:?}");
        }
        return format!("act#{}", id.0);
    }
    if let Some(index) = id.inter_index(MAX_INTER_NEURONS as usize) {
        return format!("i{index}");
    }
    if let Some(r) = SensoryReceptor::from_neuron_id(id) {
        return format!("s:{}", receptor_label(&r));
    }
    format!("s#{}", id.0)
}

fn receptor_label(r: &SensoryReceptor) -> String {
    match r {
        SensoryReceptor::Vision { receptor, channel } => {
            format!("vis{receptor}:{}", channel_label(*channel))
        }
        SensoryReceptor::Energy => "Energy".into(),
        SensoryReceptor::Health => "Health".into(),
    }
}

fn channel_label(c: VisionChannel) -> &'static str {
    match c {
        VisionChannel::Red => "R",
        VisionChannel::Green => "G",
        VisionChannel::Blue => "B",
    }
}

fn all_edges(network: &BrainState) -> Vec<&SynapseEdge> {
    let sensory = network.sensory.iter().flat_map(|s| &s.synapses);
    let inter = network.inter.iter().flat_map(|n| &n.synapses);
    sensory.chain(inter).collect()
}

fn edges_by_neuron(network: &BrainState) -> Vec<&SynapseEdge> {
    let mut edges = all_edges(network);
    edges.sort_by_key(|e| (e.pre_neuron_id, e.post_neuron_id));
    edges
}

fn brain_summary(
    o: &OrganismState,
    b: &BrainState,
    settings: &Settings,
    rec: Option<&universe::ActionRecord>,
    fmt: Format,
    out: &mut impl Write,
) -> Result<()> {
    let mut edges = all_edges(b);
    edges.sort_by(|a, c| c.weight.abs().total_cmp(&a.weight.abs()));
    let top = &edges[..TOP_SYNAPSES.min(edges.len())];

    let (alpha_min, alpha_max) = b
        .inter
        .iter()
        .map(|n| f64::from(n.alpha))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), v| {
            (mn.min(v), mx.max(v))
        });
    let learning = &settings.brain;
    let eta = if settings.organism.force_random_actions {
        0.0
    } else {
        <Brain as parts::Brain>::learning_rate(&o.genome, o.age_turns, learning)
    };

    if fmt.is_json() {
        let top_json: Vec<Value> = top
            .iter()
            .map(|e| {
                json!({
                    "pre": neuron_label(e.pre_neuron_id),
                    "post": neuron_label(e.post_neuron_id),
                    "w": round3(e.weight),
                    "elig": round3(e.eligibility),
                })
            })
            .collect();
        let v = json!({
            "id": o.id.0,
            "neurons": { "sensory": b.sensory.len(), "inter": b.inter.len(), "action": b.action.len() },
            "synapse_count": b.synapse_count,
            "learning": learning,
            "top_synapses": top_json,
            "alpha": if b.inter.is_empty() { Value::Null } else { json!({ "min": alpha_min, "max": alpha_max }) },
            "effective_eta": effective_eta_round(eta),
            "utilization": rec.map(|r| round3(r.utilization)),
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(
        out,
        "brain of organism {}: sensory={} inter={} action={} synapses={}",
        o.id.0,
        b.sensory.len(),
        b.inter.len(),
        b.action.len(),
        b.synapse_count
    )?;
    writeln!(
        out,
        "  top {} synapse(s) by |weight| (of {} expressed):",
        top.len(),
        edges.len()
    )?;
    for e in top {
        writeln!(
            out,
            "    {:<20} -> {:<14} w={:>7.3} elig={:>7.3}",
            neuron_label(e.pre_neuron_id),
            neuron_label(e.post_neuron_id),
            e.weight,
            e.eligibility
        )?;
    }
    if b.inter.is_empty() {
        writeln!(out, "  alpha: (no inter neurons)")?;
    } else {
        writeln!(out, "  alpha range: [{alpha_min:.3}, {alpha_max:.3}]")?;
    }
    writeln!(
        out,
        "  learning: {} -> effective_eta={eta:.5}",
        json!(learning)
    )?;
    match rec {
        Some(r) => writeln!(out, "  utilization (this tick): {:.3}", r.utilization)?,
        None => writeln!(out, "  utilization: (no action record; step first)")?,
    }
    Ok(())
}

fn brain_synapses(id: u64, b: &BrainState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let edges = edges_by_neuron(b);

    if fmt.is_json() {
        let rows: Vec<Value> = edges
            .iter()
            .map(|e| {
                json!({
                    "pre": neuron_label(e.pre_neuron_id),
                    "post": neuron_label(e.post_neuron_id),
                    "weight": round3(e.weight),
                    "eligibility": round3(e.eligibility),
                    "pending": round3(e.pending_coactivation),
                })
            })
            .collect();
        let v = json!({ "id": id, "synapses": rows });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "brain of organism {}: {} synapse(s):", id, edges.len())?;
    for e in &edges {
        writeln!(
            out,
            "  {:<20} -> {:<14} weight={:>7.3} elig={:>7.3} pending={:>7.3}",
            neuron_label(e.pre_neuron_id),
            neuron_label(e.post_neuron_id),
            e.weight,
            e.eligibility,
            e.pending_coactivation
        )?;
    }
    Ok(())
}

fn brain_activations(id: u64, b: &BrainState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let activations = b.inter.iter().map(|n| n.neuron.activation);
    let inter_stats = Stats::of(activations.clone().map(f64::from));

    if fmt.is_json() {
        let actions: Vec<Value> = b
            .action
            .iter()
            .map(|a| json!({ "action": a.action_type, "activation": round3(a.activation) }))
            .collect();
        let v = json!({
            "id": id,
            "sensory": sensory_rows(b),
            "inter": {
                "stats": inter_stats,
                "values": activations.map(round3).collect::<Vec<_>>(),
            },
            "actions": actions,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "activations of organism {}:", id)?;
    writeln!(out, "  sensory:")?;
    for sensor in &b.sensory {
        write_sensor(out, sensor)?;
    }
    match inter_stats {
        Some(st) => {
            writeln!(out, "  inter ({}): {}", b.inter.len(), st.text())?;
            writeln!(
                out,
                "    {}",
                crate::output::sparkline(&activations.map(f64::from).collect::<Vec<_>>())
            )?;
        }
        None => writeln!(out, "  inter: (none)")?,
    }
    writeln!(out, "  motor outputs:")?;
    for a in &b.action {
        writeln!(
            out,
            "    {:<10} {:>8.3}",
            format!("{:?}", a.action_type),
            a.activation
        )?;
    }
    Ok(())
}

fn brain_dot(id: u64, b: &BrainState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let edges = edges_by_neuron(b);

    let mut dot = String::from("digraph brain {\n  rankdir=LR;\n");
    for s in &b.sensory {
        writeln!(
            dot,
            "  \"{}\" [shape=box];",
            neuron_label(s.neuron.neuron_id)
        )?;
    }
    for n in &b.inter {
        writeln!(
            dot,
            "  \"{}\" [shape=ellipse];",
            neuron_label(n.neuron.neuron_id)
        )?;
    }
    for a in &b.action {
        writeln!(
            dot,
            "  \"{}\" [shape=doublecircle];",
            neuron_label(a.neuron_id)
        )?;
    }
    for e in &edges {
        writeln!(
            dot,
            "  \"{}\" -> \"{}\" [label=\"{:.3}\"];",
            neuron_label(e.pre_neuron_id),
            neuron_label(e.post_neuron_id),
            e.weight
        )?;
    }
    dot.push_str("}\n");

    if fmt.is_json() {
        let v = json!({ "id": id, "dot": dot });
        return writeln!(out, "{v}").map_err(Into::into);
    }
    write!(out, "{dot}").map_err(Into::into)
}

fn round3(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

fn effective_eta_round(v: f32) -> f64 {
    ((v as f64) * 100_000.0).round() / 100_000.0
}
