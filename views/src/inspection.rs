use crate::genes::traits;
use crate::output::{Format, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};
use std::fmt::Write as _;
use std::io::Write;
use strum::{EnumString, VariantNames};
use universe::parts::{self, Brain as _, Genome as _, *};
use universe::{Brain, OrganismState, Settings};

pub fn inspect(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let o = ctx.organism(id)?;
    let rec = sim.universe().action_record(o.id);
    if fmt.is_json() {
        let value = json!({
            "id": o.id, "position": o.position, "facing": o.facing, "forward": o.facing.forward(),
            "energy": o.energy, "health": o.life.health, "max_health": o.life.max_health, "age": o.age_turns,
            "generation": o.generation, "species": o.species_id,
            "last_motors": o.life.last_motors, "last_decision": rec, "consumptions": o.life.consumptions_count(),
            "plant_consumptions": o.life.plant_consumptions_count, "prey_consumptions": o.life.prey_consumptions_count,
            "reproduction_ready": sim.universe().reproduction_ready(sim.world(), o),
            "reproductions": o.reproductions_count, "genome": o.genome, "motor_outputs": motor_outputs(o),
            "traits": traits(&o.genome).map(|(name, v)| (name.to_owned(), json!(v))).collect::<Map<_, _>>(),
            "synapses": o.life.brain.network().map(|n| n.synapse_count),
        });
        return writeln!(out, "{value}").map_err(Into::into);
    }
    writeln!(out, "organism {id}:")?;
    writeln!(
        out,
        "  pos={:.4} forward={:.4} energy={:.2} health={:.2}/{:.2} age={} gen={} species={}",
        o.position,
        o.facing.forward(),
        o.energy,
        o.life.health,
        o.life.max_health,
        o.age_turns,
        o.generation,
        o.species_id.0
    )?;
    writeln!(
        out,
        "  last_motors={:?} consumptions={} (plant={}, prey={}) offspring={} reproduction_ready={}",
        o.life.last_motors,
        o.life.consumptions_count(),
        o.life.plant_consumptions_count,
        o.life.prey_consumptions_count,
        o.reproductions_count,
        sim.universe().reproduction_ready(sim.world(), o)
    )?;
    write!(out, "  genome:")?;
    for (name, value) in traits(&o.genome) {
        write!(out, " {name}={}", round(value))?;
    }
    writeln!(out)?;
    write!(out, "  motor outputs:")?;
    for (motor, drive) in ActionType::ALL.iter().zip(o.life.drives) {
        write!(out, " {motor:?}={drive:.3}")?;
    }
    writeln!(out)?;
    if let Some(rec) = rec {
        writeln!(
            out,
            "  this-tick: moved={} mouth_succeeded={} food_in_range={} utilization={:.3}",
            rec.moved, rec.mouth_succeeded, rec.food_in_range, rec.utilization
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

pub fn decide(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let o = ctx.organism(id)?;
    let rec = sim.universe().action_record(o.id);

    let Some(rec) = rec else {
        if fmt.is_json() {
            let v = json!({ "id": id, "decided": false,
                "note": "no action record yet; advance one tick (`step`) first" });
            return writeln!(out, "{v}").map_err(Into::into);
        }
        writeln!(
            out,
            "organism {id}: no decision recorded yet; run `step` to advance one tick first"
        )?;
        return Ok(());
    };

    let note = if sim.settings().organism.force_random_actions {
        "Independent random motor inputs. The controller was bypassed."
    } else {
        "Signed mouth drive is positive for eating and negative for attacking. Mouth magnitude and reproduction drive set independent attempt probabilities."
    };

    let network = o.life.brain.network();
    let limits = sim.universe().limits();
    let inter_stats = network.and_then(|n| {
        let activations = n.inter.iter().map(|n| f64::from(n.neuron.activation));
        Stats::of(activations)
    });

    if fmt.is_json() {
        let v = json!({
            "id": id,
            "decided": true,
            "inputs": network.map(sensory_rows),
            "inter": inter_stats,
            "motor_outputs": motor_outputs(o),
            "motors": rec.motors,
            "moved": rec.moved,
            "mouth_succeeded": rec.mouth_succeeded,
            "motor_energy_cost": rec.motors.effort() * limits.motor_energy_cost,
            "reproduction_available": rec.reproduction_available,
            "prey_in_reach": rec.prey_in_reach,
            "meal": rec.meal,
            "position": o.position,
            "forward": o.facing.forward(),
            "visual_receptors": o.genome.receptors(),
            "interaction_half_angle_deg": limits.half_angle_deg,
            "interaction_reach": limits.reach,
            "food_in_range": rec.food_in_range,
            "note": note,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "decision for organism {id} (turn-current):")?;
    if let Some(network) = network {
        writeln!(out, "  sensory inputs (nonzero):")?;
        for sensor in &network.sensory {
            if sensor.neuron.activation != 0.0 {
                write_sensor(out, sensor)?;
            }
        }
        match inter_stats {
            Some(st) => writeln!(out, "  inter ({}): {}", network.inter.len(), st.text())?,
            None => writeln!(out, "  inter: (none)")?,
        }
    }
    for (motor, drive) in ActionType::ALL.iter().zip(o.life.drives) {
        writeln!(out, "    {motor:?} {drive:.3}")?;
    }
    writeln!(
        out,
        "  motors={:?} moved={} mouth_succeeded={} reproduction_available={} meal={:?}",
        rec.motors, rec.moved, rec.mouth_succeeded, rec.reproduction_available, rec.meal
    )?;
    writeln!(out, "  {note}")?;
    Ok(())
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

fn round(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round3(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

fn effective_eta_round(v: f32) -> f64 {
    ((v as f64) * 100_000.0).round() / 100_000.0
}
