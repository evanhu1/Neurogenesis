use crate::output::{Format, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::io::Write;
use strum::{EnumString, VariantNames};
use types::{
    ActionType, BrainState, NeuronId, OrganismState, SensoryNeuronState, SensoryReceptor,
    SynapseEdge, VisionChannel, ACTION_NEURON_ID_BASE, MAX_INTER_NEURONS,
};

pub fn inspect(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let o = ctx.organism(id)?;
    let rec = sim.action_record(o.id);
    if fmt.is_json() {
        let value = json!({
            "id": o.id, "position": o.position, "facing": o.facing, "forward": o.facing.forward(),
            "energy": o.energy, "health": o.health, "max_health": o.max_health, "age": o.age_turns,
            "generation": o.generation, "species": o.species_id,
            "last_action": o.last_action_taken, "last_decision": rec, "consumptions": o.consumptions_count,
            "plant_consumptions": o.plant_consumptions_count, "prey_consumptions": o.prey_consumptions_count,
            "reproduction_ready": sim.reproduction_ready(o),
            "reproductions": o.reproductions_count, "genome": o.genome, "action_logits": o.brain.action,
            "synapses": o.brain.synapse_count,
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
        o.health,
        o.max_health,
        o.age_turns,
        o.generation,
        o.species_id.0
    )?;
    writeln!(
        out,
        "  last_action={:?} consumptions={} (plant={}, prey={}) offspring={} reproduction_ready={}",
        o.last_action_taken,
        o.consumptions_count,
        o.plant_consumptions_count,
        o.prey_consumptions_count,
        o.reproductions_count,
        sim.reproduction_ready(o)
    )?;
    let g = &o.genome;
    writeln!(
        out,
        "  genome: num_neurons={} synapses={} vision_distance={} recurrent_inputs={} | hebb_eta={:.4} juv_scale={:.3} elig_ret={:.3} max_dw={:.4} prune={:.4} | maturity={} body_mass={} max_age={}",
        g.topology.num_neurons,
        o.brain.synapse_count,
        g.topology.vision_distance,
        g.topology.recurrent_inputs,
        g.plasticity.hebb_eta_gain,
        g.plasticity.juvenile_eta_scale,
        g.plasticity.eligibility_retention,
        g.plasticity.max_weight_delta_per_tick,
        g.plasticity.synapse_prune_threshold,
        g.lifecycle.age_of_maturity,
        g.lifecycle.body_mass,
        g.lifecycle.max_organism_age,
    )?;
    write!(out, "  action logits:")?;
    for a in &o.brain.action {
        write!(out, " {:?}={:.3}", a.action_type, a.logit)?;
    }
    writeln!(out)?;
    if let Some(rec) = rec {
        writeln!(
            out,
            "  this-tick: selected={:?} failed={} food_visible(sectors)={:?} utilization={:.3}",
            rec.selected_action, rec.action_failed, rec.food_visible, rec.utilization
        )?;
    }
    Ok(())
}

pub fn brain(ctx: &ReadCtx, id: u64, view: BrainView, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let o = ctx.organism(id)?;
    let rec = ctx.sim.action_record(o.id);

    match view {
        BrainView::Summary => brain_summary(o, rec, fmt, out),
        BrainView::Synapses => brain_synapses(o, fmt, out),
        BrainView::Activations => brain_activations(o, fmt, out),
        BrainView::Dot => brain_dot(o, fmt, out),
    }
}

pub fn decide(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let temperature = sim.config().action_temperature;
    let o = ctx.organism(id)?;
    let rec = sim.action_record(o.id);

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

    let random = sim.config().force_random_actions;
    let logits = (!random).then(|| std::array::from_fn(|i| o.brain.action[i].logit));
    let (weights, idle_weight, weight_sum) =
        brain::action_weights(logits, temperature, rec.reproduction_available);
    let idle_prob = idle_weight / weight_sum;
    let note = if random {
        "Uniform random control. Logits were bypassed for this decision."
    } else {
        "Inputs and action probabilities are from the last decision. Position and orientation are after movement."
    };

    let inter_stats = Stats::of(o.brain.inter.iter().map(|n| f64::from(n.neuron.activation)));

    if fmt.is_json() {
        let actions: Vec<Value> = o
            .brain
            .action
            .iter()
            .enumerate()
            .map(|(k, a)| {
                json!({
                    "action": a.action_type,
                    "logit": round3(a.logit),
                    "prob": round3(weights[k] / weight_sum),
                })
            })
            .collect();
        let v = json!({
            "id": id,
            "decided": true,
            "inputs": sensory_rows(&o.brain),
            "inter": inter_stats,
            "actions": actions,
            "idle_prob": round3(idle_prob),
            "selected": rec.selected_action,
            "action_failed": rec.action_failed,
            "reproduction_available": rec.reproduction_available,
            "recurrent_inputs": o.genome.topology.recurrent_inputs,
            "prey_in_reach": rec.prey_in_reach,
            "meal": rec.meal,
            "position": o.position,
            "forward": o.facing.forward(),
            "vision_sectors": types::VisionSector::ALL,
            "vision_half_angle_deg": sim.config().vision_half_angle_deg(),
            "fovea_half_angle_deg": types::FOVEA_HALF_ANGLE_DEG,
            "interaction_half_angle_deg": sim.config().interaction_half_angle_deg(),
            "interaction_reach": types::INTERACTION_REACH,
            "food_visible": rec.food_visible,
            "note": note,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "decision for organism {id} (turn-current):")?;
    writeln!(out, "  sensory inputs (nonzero):")?;
    for sensor in &o.brain.sensory {
        if sensor.neuron.activation != 0.0 {
            write_sensor(out, sensor)?;
        }
    }
    match inter_stats {
        Some(st) => writeln!(out, "  inter ({}): {}", o.brain.inter.len(), st.text())?,
        None => writeln!(out, "  inter: (none)")?,
    }
    writeln!(out, "  actions (logit -> prob):")?;
    for (k, a) in o.brain.action.iter().enumerate() {
        writeln!(
            out,
            "    {:<10} logit={:>8.3}  p={:.3}",
            format!("{:?}", a.action_type),
            a.logit,
            weights[k] / weight_sum
        )?;
    }
    writeln!(out, "    {:<10} (implicit)     p={:.3}", "Idle", idle_prob)?;
    writeln!(
        out,
        "  selected={:?} failed={} reproduction_available={} food_visible(sectors)={:?}",
        rec.selected_action, rec.action_failed, rec.reproduction_available, rec.food_visible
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
        SensoryReceptor::Vision { sector, channel } => {
            format!("vis{sector:?}:{}", channel_label(*channel))
        }
        SensoryReceptor::ContactAhead => "ContactAhead".into(),
        SensoryReceptor::ReproductionReady => "ReproductionReady".into(),
        SensoryReceptor::Energy => "Energy".into(),
        SensoryReceptor::Health => "Health".into(),
        SensoryReceptor::EnergyDelta => "EnergyDelta".into(),
        SensoryReceptor::LastActionForward => "LastActForward".into(),
        SensoryReceptor::LastActionEat => "LastActEat".into(),
    }
}

fn channel_label(c: VisionChannel) -> &'static str {
    match c {
        VisionChannel::Red => "R",
        VisionChannel::Green => "G",
        VisionChannel::Blue => "B",
        VisionChannel::Shape => "Shape",
    }
}

fn all_edges(o: &OrganismState) -> Vec<&SynapseEdge> {
    o.brain
        .sensory
        .iter()
        .flat_map(|s| s.synapses.iter())
        .chain(o.brain.inter.iter().flat_map(|n| n.synapses.iter()))
        .collect()
}

fn edges_by_neuron(o: &OrganismState) -> Vec<&SynapseEdge> {
    let mut edges = all_edges(o);
    edges.sort_by_key(|e| (e.pre_neuron_id, e.post_neuron_id));
    edges
}

fn brain_summary(
    o: &OrganismState,
    rec: Option<&types::ActionRecord>,
    fmt: Format,
    out: &mut impl Write,
) -> Result<()> {
    let b = &o.brain;
    let mut edges = all_edges(o);
    edges.sort_by(|a, c| c.weight.abs().total_cmp(&a.weight.abs()));
    let top = &edges[..TOP_SYNAPSES.min(edges.len())];

    let (alpha_min, alpha_max) = b
        .inter
        .iter()
        .map(|n| f64::from(n.alpha))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), v| {
            (mn.min(v), mx.max(v))
        });
    let eta = brain::learning_rate_at_age(&o.genome, o.age_turns);
    let g = &o.genome.plasticity;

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
            "recurrent_inputs": o.genome.topology.recurrent_inputs,
            "neurons": { "sensory": b.sensory.len(), "inter": b.inter.len(), "action": b.action.len() },
            "synapse_count": b.synapse_count,
            "top_synapses": top_json,
            "alpha": if b.inter.is_empty() { Value::Null } else { json!({ "min": alpha_min, "max": alpha_max }) },
            "plasticity": {
                "hebb_eta_gain": g.hebb_eta_gain,
                "juvenile_eta_scale": g.juvenile_eta_scale,
                "eligibility_retention": g.eligibility_retention,
                "max_weight_delta_per_tick": g.max_weight_delta_per_tick,
                "synapse_prune_threshold": g.synapse_prune_threshold,
                "effective_eta": effective_eta_round(eta),
            },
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
        "  plasticity: hebb_eta={:.4} juv_scale={:.3} elig_ret={:.3} max_dw={:.4} prune={:.4} -> effective_eta={:.5}",
        g.hebb_eta_gain,
        g.juvenile_eta_scale,
        g.eligibility_retention,
        g.max_weight_delta_per_tick,
        g.synapse_prune_threshold,
        eta
    )?;
    match rec {
        Some(r) => writeln!(out, "  utilization (this tick): {:.3}", r.utilization)?,
        None => writeln!(out, "  utilization: (no action record; step first)")?,
    }
    Ok(())
}

fn brain_synapses(o: &OrganismState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let edges = edges_by_neuron(o);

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
        let v = json!({ "id": o.id.0, "synapses": rows });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(
        out,
        "brain of organism {}: {} synapse(s):",
        o.id.0,
        edges.len()
    )?;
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

fn brain_activations(o: &OrganismState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let b = &o.brain;
    let activations = b.inter.iter().map(|n| n.neuron.activation);
    let inter_stats = Stats::of(activations.clone().map(f64::from));

    if fmt.is_json() {
        let actions: Vec<Value> = b
            .action
            .iter()
            .map(|a| json!({ "action": a.action_type, "logit": round3(a.logit) }))
            .collect();
        let v = json!({
            "id": o.id.0,
            "sensory": sensory_rows(b),
            "inter": {
                "stats": inter_stats,
                "values": activations.map(round3).collect::<Vec<_>>(),
            },
            "actions": actions,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "activations of organism {}:", o.id.0)?;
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
    writeln!(out, "  action logits:")?;
    for a in &b.action {
        writeln!(
            out,
            "    {:<10} {:>8.3}",
            format!("{:?}", a.action_type),
            a.logit
        )?;
    }
    Ok(())
}

fn brain_dot(o: &OrganismState, fmt: Format, out: &mut impl Write) -> Result<()> {
    let edges = edges_by_neuron(o);

    let mut dot = String::from("digraph brain {\n  rankdir=LR;\n");
    for s in &o.brain.sensory {
        writeln!(
            dot,
            "  \"{}\" [shape=box];",
            neuron_label(s.neuron.neuron_id)
        )?;
    }
    for n in &o.brain.inter {
        writeln!(
            dot,
            "  \"{}\" [shape=ellipse];",
            neuron_label(n.neuron.neuron_id)
        )?;
    }
    for a in &o.brain.action {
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
        let v = json!({ "id": o.id.0, "dot": dot });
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
