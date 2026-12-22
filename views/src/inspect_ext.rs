//! Per-organism inspection reads: predicate filtering (`find`), neural
//! inspection (`brain`), and single-tick decision explanation (`decide`). Free
//! functions over a [`crate::ReadCtx`], rendering to a writer (text or JSON).

use crate::output::{Format, Stats};
use crate::{take_format, ReadCtx};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::io::Write;
use types::{
    ActionType, NeuronId, OrganismState, SensoryReceptor, SynapseEdge, VisionChannel,
    ACTION_NEURON_ID_BASE, INTER_NEURON_ID_BASE,
};

pub fn find(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);

    // Split args into the predicate expression and the trailing options.
    let mut expr_tokens: Vec<&str> = Vec::new();
    let mut fields_spec: Option<&str> = None;
    let mut limit: usize = 20;
    let mut i = 0;
    while i < rest.len() {
        match rest[i] {
            "--fields" => {
                fields_spec = Some(
                    rest.get(i + 1)
                        .copied()
                        .ok_or_else(|| anyhow!("--fields needs a comma-separated list"))?,
                );
                i += 2;
            }
            "--limit" => {
                limit = rest
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--limit needs a value"))?
                    .parse()?;
                i += 2;
            }
            tok => {
                expr_tokens.extend(tok.split_whitespace());
                i += 1;
            }
        }
    }
    if expr_tokens.is_empty() {
        bail!("find needs a predicate, e.g. `find energy > 100 and age < 50`");
    }
    let predicate = Predicate::parse(&expr_tokens)?;

    let fields: Vec<&str> = match fields_spec {
        Some(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect(),
        None => DEFAULT_FIND_FIELDS.to_vec(),
    };
    for f in &fields {
        if !is_field(f) {
            bail!("unknown --fields column `{f}`; valid: {FIND_FIELDS}");
        }
    }

    let sim = ctx.sim;
    let orgs = sim.organisms();

    let mut shown = Vec::new();
    let mut total = 0;
    for organism in orgs.iter().filter(|o| predicate.eval(ctx, o)) {
        if shown.len() < limit {
            shown.push(organism);
        }
        total += 1;
    }

    if fmt.is_json() {
        let rows: Vec<Value> = shown
            .iter()
            .map(|o| {
                let mut obj = serde_json::Map::new();
                for f in &fields {
                    obj.insert((*f).to_string(), field_json(ctx, o, f));
                }
                Value::Object(obj)
            })
            .collect();
        let v = json!({ "matched": total, "shown": shown.len(), "rows": rows });
        return writeln!(out, "{v}").map_err(Into::into);
    }

    writeln!(
        out,
        "{total} match(es){}; fields: {}",
        if total > shown.len() {
            format!(" (showing {})", shown.len())
        } else {
            String::new()
        },
        fields.join(",")
    )?;
    for o in shown {
        let cells: Vec<String> = fields
            .iter()
            .map(|f| format!("{f}={}", field_text(ctx, o, f)))
            .collect();
        writeln!(out, "  {}", cells.join(" "))?;
    }
    Ok(())
}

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

// ---------------------------------------------------------------------------
// `find` predicate grammar + field mapping
// ---------------------------------------------------------------------------

const DEFAULT_FIND_FIELDS: &[&str] = &[
    "id",
    "energy",
    "age",
    "generation",
    "consumptions",
    "reproductions",
];

/// All field names accepted by `find` predicates and `--fields` columns. Shown
/// in error messages so the command is self-documenting.
pub(super) const FIND_FIELDS: &str = "id x y z energy health max_health age generation species \
    consumptions plant prey reproductions neurons synapses vision body_mass reproduction_ready recurrent_inputs hebb_eta hue";

/// Whether `name` is a known numeric field. The same table validates both
/// predicate fields and `--fields` columns; `org_field` maps each to a value.
pub(super) fn is_field(name: &str) -> bool {
    matches!(
        name,
        "id" | "x"
            | "y"
            | "z"
            | "energy"
            | "health"
            | "max_health"
            | "age"
            | "generation"
            | "species"
            | "consumptions"
            | "plant"
            | "prey"
            | "reproductions"
            | "neurons"
            | "synapses"
            | "vision"
            | "body_mass"
            | "reproduction_ready"
            | "recurrent_inputs"
            | "hebb_eta"
            | "hue"
    )
}

/// Numeric value of `name` for organism `o` (panics-free; callers validate the
/// name first). Used by both the predicate evaluator and field printing.
pub(super) fn org_field(ctx: &ReadCtx, o: &OrganismState, name: &str) -> f64 {
    match name {
        "id" => o.id.0 as f64,
        "x" => o.position.x as f64,
        "y" => o.position.y as f64,
        "z" => o.position.z as f64,
        "energy" => o.energy as f64,
        "health" => o.health as f64,
        "max_health" => o.max_health as f64,
        "age" => o.age_turns as f64,
        "generation" => o.generation as f64,
        "species" => o.species_id.0 as f64,
        "consumptions" => o.consumptions_count as f64,
        "plant" => o.plant_consumptions_count as f64,
        "prey" => o.prey_consumptions_count as f64,
        "reproductions" => o.reproductions_count as f64,
        "neurons" => o.genome.topology.num_neurons as f64,
        "synapses" => o.brain.synapse_count as f64,
        "vision" => o.genome.topology.vision_distance as f64,
        "body_mass" => o.genome.lifecycle.body_mass as f64,
        "reproduction_ready" => f64::from(ctx.sim.reproduction_ready(o)),
        "recurrent_inputs" => f64::from(o.genome.topology.recurrent_inputs),
        "hebb_eta" => o.genome.plasticity.hebb_eta_gain as f64,
        "hue" => types::color_hue(o.genome.lifecycle.body_color) as f64,
        _ => f64::NAN,
    }
}

fn field_text(ctx: &ReadCtx, o: &OrganismState, name: &str) -> String {
    match name {
        "id" | "age" | "generation" | "species" | "consumptions" | "plant" | "prey"
        | "reproductions" | "neurons" | "synapses" | "vision" | "body_mass"
        | "reproduction_ready" | "recurrent_inputs" => {
            format!("{}", org_field(ctx, o, name) as i64)
        }
        "hebb_eta" | "hue" => format!("{:.4}", org_field(ctx, o, name)),
        _ => format!("{:.2}", org_field(ctx, o, name)),
    }
}

fn field_json(ctx: &ReadCtx, o: &OrganismState, name: &str) -> Value {
    match name {
        "id" | "age" | "generation" | "species" | "consumptions" | "plant" | "prey"
        | "reproductions" | "neurons" | "synapses" | "vision" | "body_mass"
        | "reproduction_ready" | "recurrent_inputs" => {
            json!(org_field(ctx, o, name) as u64)
        }
        _ => json!(org_field(ctx, o, name)),
    }
}

#[derive(Clone, Copy)]
enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    fn parse(s: &str) -> Option<CmpOp> {
        Some(match s {
            "<" => CmpOp::Lt,
            "<=" => CmpOp::Le,
            ">" => CmpOp::Gt,
            ">=" => CmpOp::Ge,
            "==" => CmpOp::Eq,
            "!=" => CmpOp::Ne,
            _ => return None,
        })
    }

    fn apply(self, lhs: f64, rhs: f64) -> bool {
        match self {
            CmpOp::Lt => lhs < rhs,
            CmpOp::Le => lhs <= rhs,
            CmpOp::Gt => lhs > rhs,
            CmpOp::Ge => lhs >= rhs,
            // Relative+absolute tolerance: fields are f32-derived, so an exact
            // `==` against a parsed f64 literal would almost never hold. Scale the
            // tolerance with magnitude so `energy == 100` behaves sensibly.
            CmpOp::Eq => (lhs - rhs).abs() <= 1e-6 * lhs.abs().max(rhs.abs()).max(1.0),
            CmpOp::Ne => (lhs - rhs).abs() > 1e-6 * lhs.abs().max(rhs.abs()).max(1.0),
        }
    }
}

struct Comparison {
    field: String,
    op: CmpOp,
    value: f64,
}

#[derive(Clone, Copy)]
enum Join {
    And,
    Or,
}

/// A flat left-to-right conjunction/disjunction of comparisons (no precedence,
/// no parens): `c0 J0 c1 J1 c2 ...`, evaluated left to right.
struct Predicate {
    first: Comparison,
    rest: Vec<(Join, Comparison)>,
}

impl Predicate {
    fn parse(tokens: &[&str]) -> Result<Predicate> {
        // Comparison tokens may be glued ("energy>100") or split across up to
        // three tokens ("energy > 100"); normalize to a flat token stream then
        // consume `field op value` triples separated by and/or.
        let mut flat: Vec<String> = Vec::new();
        for &t in tokens {
            split_comparison_token(t, &mut flat);
        }
        let mut iter = flat.iter().map(String::as_str).peekable();

        let first = parse_comparison(&mut iter)?;
        let mut rest = Vec::new();
        while let Some(tok) = iter.next() {
            let join = match tok {
                "and" | "&&" => Join::And,
                "or" | "||" => Join::Or,
                other => bail!("expected `and`/`or`, found `{other}`"),
            };
            rest.push((join, parse_comparison(&mut iter)?));
        }
        Ok(Predicate { first, rest })
    }

    fn eval(&self, ctx: &ReadCtx, o: &OrganismState) -> bool {
        let mut acc = self.first.eval(ctx, o);
        for (join, cmp) in &self.rest {
            let v = cmp.eval(ctx, o);
            acc = match join {
                Join::And => acc && v,
                Join::Or => acc || v,
            };
        }
        acc
    }
}

impl Comparison {
    fn eval(&self, ctx: &ReadCtx, o: &OrganismState) -> bool {
        let actual = org_field(ctx, o, &self.field);
        // A relative tolerance on an ID over a million would select neighbors.
        if matches!(self.field.as_str(), "id" | "species") {
            match self.op {
                CmpOp::Eq => return actual == self.value,
                CmpOp::Ne => return actual != self.value,
                _ => {}
            }
        }
        self.op.apply(actual, self.value)
    }
}

/// Break a glued comparison token like `energy>=100` into `["energy", ">=",
/// "100"]`, while leaving bare words (`energy`, `and`) untouched.
fn split_comparison_token(tok: &str, out: &mut Vec<String>) {
    let bytes = tok.as_bytes();
    if let Some(pos) = bytes
        .iter()
        .position(|&b| matches!(b, b'<' | b'>' | b'=' | b'!'))
    {
        let mut end = pos + 1;
        if end < bytes.len() && bytes[end] == b'=' {
            end += 1;
        }
        if pos > 0 {
            out.push(tok[..pos].to_string());
        }
        out.push(tok[pos..end].to_string());
        if end < tok.len() {
            out.push(tok[end..].to_string());
        }
    } else {
        out.push(tok.to_string());
    }
}

fn parse_comparison<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<Comparison>
where
    I: Iterator<Item = &'a str>,
{
    let field = iter
        .next()
        .ok_or_else(|| anyhow!("expected a field name"))?
        .to_string();
    if !is_field(&field) {
        bail!("unknown field `{field}` in predicate; valid: {FIND_FIELDS}");
    }
    let op_tok = iter
        .next()
        .ok_or_else(|| anyhow!("expected a comparison operator after `{field}`"))?;
    let op = CmpOp::parse(op_tok)
        .ok_or_else(|| anyhow!("bad operator `{op_tok}` (use <,<=,>,>=,==,!=)"))?;
    let val_tok = iter
        .next()
        .ok_or_else(|| anyhow!("expected a value after `{field} {op_tok}`"))?;
    let value: f64 = val_tok
        .parse()
        .map_err(|_| anyhow!("`{val_tok}` is not a number"))?;
    if !value.is_finite() {
        bail!("expected a finite number for `{field}`");
    }
    Ok(Comparison { field, op, value })
}

// ---------------------------------------------------------------------------
// `brain` views
// ---------------------------------------------------------------------------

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

/// Human-readable label for any neuron id: sensory receptors by name, action
/// neurons by action type, inter neurons by `i<index>`.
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

/// Effective per-tick learning rate, reproducing `learning_rate_scale_at_age` in
/// brain/src/plasticity.rs: 1.0 once `age >= age_of_maturity`, else the
/// genome's juvenile eta scale (>= 0).
fn effective_eta(o: &OrganismState) -> f32 {
    let g = &o.genome;
    let scale = if o.age_turns >= u64::from(g.lifecycle.age_of_maturity) {
        1.0
    } else {
        g.plasticity.juvenile_eta_scale.max(0.0)
    };
    g.plasticity.hebb_eta_gain.max(0.0) * scale
}

/// Collect every expressed outgoing edge (sensory + inter) into one slice for the
/// synapse-centric views.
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

/// Round to 3 decimals for compact, stable output.
fn round3(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

fn effective_eta_round(v: f32) -> f64 {
    ((v as f64) * 100_000.0).round() / 100_000.0
}
