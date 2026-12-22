use crate::output::{Format, Stats};
use crate::{take_format, ReadCtx};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::io::Write;
use types::{
    ActionType, NeuronId, OrganismState, SensoryReceptor, SynapseEdge, VisionChannel,
    ACTION_NEURON_ID_BASE, INTER_NEURON_ID_BASE,
};

pub fn brain(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);
    let id: u64 = rest
        .first()
        .ok_or_else(|| anyhow!("brain needs an organism id"))?
        .parse()?;
    let mut view = BrainView::Summary;
    let mut i = 1;
    while i < rest.len() {
        match rest[i] {
            "--view" => {
                view =
                    BrainView::parse(rest.get(i + 1).copied().ok_or_else(|| {
                        anyhow!("--view needs summary|synapses|activations|dot")
                    })?)?;
                i += 2;
            }
            other => bail!("unknown brain arg `{other}`"),
        }
    }

    let sim = ctx.sim;
    let idx = sim
        .organisms()
        .iter()
        .position(|o| o.id.0 == id)
        .ok_or_else(|| anyhow!("no live organism with id {id}"))?;
    let o = &sim.organisms()[idx];
    let rec = sim.action_record(o.id);

    match view {
        BrainView::Summary => brain_summary(o, rec, fmt, out),
        BrainView::Synapses => brain_synapses(o, fmt, out),
        BrainView::Activations => brain_activations(o, fmt, out),
        BrainView::Dot => brain_dot(o, fmt, out),
    }
}

pub fn decide(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);
    let id: u64 = rest
        .first()
        .ok_or_else(|| anyhow!("decide needs an organism id"))?
        .parse()?;
    let temperature = ctx.sim.config().action_temperature;
    let sim = ctx.sim;
    let idx = sim
        .organisms()
        .iter()
        .position(|o| o.id.0 == id)
        .ok_or_else(|| anyhow!("no live organism with id {id}"))?;
    let o = &sim.organisms()[idx];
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

    let inter_act: Vec<f64> = o
        .brain
        .inter
        .iter()
        .map(|n| n.neuron.activation as f64)
        .collect();
    let inter_stats = Stats::of(&inter_act);

    if fmt.is_json() {
        let inputs: Vec<Value> = o
            .brain
            .sensory
            .iter()
            .map(|s| {
                json!({
                    "receptor": receptor_label(&s.receptor),
                    "activation": round3(s.neuron.activation),
                })
            })
            .collect();
        let actions: Vec<Value> = o
            .brain
            .action
            .iter()
            .enumerate()
            .map(|(k, a)| {
                json!({
                    "action": format!("{:?}", a.action_type),
                    "logit": round3(a.logit),
                    "prob": round3(weights[k] / weight_sum),
                })
            })
            .collect();
        let v = json!({
            "id": id,
            "decided": true,
            "inputs": inputs,
            "inter": inter_stats.map(|s| s.json()),
            "actions": actions,
            "idle_prob": round3(idle_prob),
            "selected": format!("{:?}", rec.selected_action),
            "action_failed": rec.action_failed,
            "reproduction_available": rec.reproduction_available,
            "recurrent_inputs": o.genome.topology.recurrent_inputs,
            "prey_in_reach": rec.prey_in_reach,
            "meal": rec.meal,
            "position": o.position,
            "forward": o.facing.forward(),
            "vision_sectors": types::VisionSector::ALL,
            "vision_half_angle_deg": sim.config().vision_fov_deg * 0.5,
            "fovea_half_angle_deg": types::FOVEA_HALF_ANGLE_DEG,
            "interaction_half_angle_deg": sim.config().interaction_fov_deg * 0.5,
            "interaction_reach": types::INTERACTION_REACH,
            "food_visible": rec.food_visible,
            "note": note,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "decision for organism {id} (turn-current):")?;
    writeln!(out, "  sensory inputs (nonzero):")?;
    for s in &o.brain.sensory {
        if s.neuron.activation != 0.0 {
            writeln!(
                out,
                "    {:<22} {:>7.3}",
                receptor_label(&s.receptor),
                s.neuron.activation
            )?;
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

enum BrainView {
    Summary,
    Synapses,
    Activations,
    Dot,
}

impl BrainView {
    fn parse(s: &str) -> Result<BrainView> {
        Ok(match s {
            "summary" => BrainView::Summary,
            "synapses" => BrainView::Synapses,
            "activations" => BrainView::Activations,
            "dot" => BrainView::Dot,
            other => bail!("unknown view `{other}` (summary|synapses|activations|dot)"),
        })
    }
}

const TOP_SYNAPSES: usize = 12;

fn neuron_label(id: NeuronId) -> String {
    if id.0 >= ACTION_NEURON_ID_BASE {
        if let Some(a) = ActionType::from_neuron_id(id) {
            return format!("act:{a:?}");
        }
        return format!("act#{}", id.0);
    }
    if id.0 >= INTER_NEURON_ID_BASE {
        return format!("i{}", id.0 - INTER_NEURON_ID_BASE);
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

fn effective_eta(o: &OrganismState) -> f32 {
    let g = &o.genome;
    let scale = if o.age_turns >= u64::from(g.lifecycle.age_of_maturity) {
        1.0
    } else {
        g.plasticity.juvenile_eta_scale.max(0.0)
    };
    g.plasticity.hebb_eta_gain.max(0.0) * scale
}

fn all_edges(o: &OrganismState) -> Vec<&SynapseEdge> {
    o.brain
        .sensory
        .iter()
        .flat_map(|s| s.synapses.iter())
        .chain(o.brain.inter.iter().flat_map(|n| n.synapses.iter()))
        .collect()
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
    let top: Vec<&SynapseEdge> = edges.iter().take(TOP_SYNAPSES).copied().collect();

    let alphas: Vec<f64> = b.inter.iter().map(|n| n.alpha as f64).collect();
    let (alpha_min, alpha_max) = alphas
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), v| {
            (mn.min(v), mx.max(v))
        });
    let eta = effective_eta(o);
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
    for e in &top {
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
    let mut edges = all_edges(o);
    edges.sort_by(|a, b| {
        a.pre_neuron_id
            .0
            .cmp(&b.pre_neuron_id.0)
            .then(a.post_neuron_id.0.cmp(&b.post_neuron_id.0))
    });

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
    let inter_vals: Vec<f64> = b.inter.iter().map(|n| n.neuron.activation as f64).collect();
    let inter_stats = Stats::of(&inter_vals);

    if fmt.is_json() {
        let sensory: Vec<Value> = b
            .sensory
            .iter()
            .map(|s| {
                json!({
                    "receptor": receptor_label(&s.receptor),
                    "activation": round3(s.neuron.activation),
                })
            })
            .collect();
        let actions: Vec<Value> = b
            .action
            .iter()
            .map(|a| json!({ "action": format!("{:?}", a.action_type), "logit": round3(a.logit) }))
            .collect();
        let v = json!({
            "id": o.id.0,
            "sensory": sensory,
            "inter": {
                "stats": inter_stats.map(|s| s.json()),
                "values": inter_vals.iter().map(|&x| round3(x as f32)).collect::<Vec<_>>(),
            },
            "actions": actions,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(out, "activations of organism {}:", o.id.0)?;
    writeln!(out, "  sensory:")?;
    for s in &b.sensory {
        writeln!(
            out,
            "    {:<22} {:>7.3}",
            receptor_label(&s.receptor),
            s.neuron.activation
        )?;
    }
    match inter_stats {
        Some(st) => {
            writeln!(out, "  inter ({}): {}", b.inter.len(), st.text())?;
            writeln!(out, "    {}", crate::output::sparkline(&inter_vals))?;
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
    let mut edges = all_edges(o);
    edges.sort_by(|a, b| {
        a.pre_neuron_id
            .0
            .cmp(&b.pre_neuron_id.0)
            .then(a.post_neuron_id.0.cmp(&b.post_neuron_id.0))
    });

    let mut dot = String::from("digraph brain {\n  rankdir=LR;\n");
    for s in &o.brain.sensory {
        dot.push_str(&format!(
            "  \"{}\" [shape=box];\n",
            neuron_label(s.neuron.neuron_id)
        ));
    }
    for n in &o.brain.inter {
        dot.push_str(&format!(
            "  \"{}\" [shape=ellipse];\n",
            neuron_label(n.neuron.neuron_id)
        ));
    }
    for a in &o.brain.action {
        dot.push_str(&format!(
            "  \"{}\" [shape=doublecircle];\n",
            neuron_label(a.neuron_id)
        ));
    }
    for e in &edges {
        dot.push_str(&format!(
            "  \"{}\" -> \"{}\" [label=\"{:.3}\"];\n",
            neuron_label(e.pre_neuron_id),
            neuron_label(e.post_neuron_id),
            e.weight
        ));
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
