use crate::genes::find_trait;
use crate::ReadCtx;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::fmt;
use std::io::Write;
use strum::{Display, EnumString, VariantNames};
use universe::parts::{self, Brain as _, Genome as _, Trait};
use universe::{Genome, OrganismState};

#[derive(Clone, Copy, Display, EnumString, VariantNames)]
#[strum(serialize_all = "snake_case")]
pub enum Field {
    Id,
    X,
    Y,
    Z,
    Energy,
    Health,
    MaxHealth,
    Age,
    Generation,
    Species,
    Consumptions,
    Plant,
    Prey,
    Reproductions,
    Neurons,
    Synapses,
    Receptors,
    BodyMass,
    ReproductionReady,
    Hue,
}

impl Field {
    fn value(self, ctx: &ReadCtx, o: &OrganismState) -> f64 {
        match self {
            Self::Id => o.id.0 as f64,
            Self::X => o.position.x as f64,
            Self::Y => o.position.y as f64,
            Self::Z => o.position.z as f64,
            Self::Energy => o.energy as f64,
            Self::Health => o.life.health as f64,
            Self::MaxHealth => o.life.max_health as f64,
            Self::Age => o.age_turns as f64,
            Self::Generation => o.generation as f64,
            Self::Species => o.species_id.0 as f64,
            Self::Consumptions => o.life.consumptions_count() as f64,
            Self::Plant => o.life.plant_consumptions_count as f64,
            Self::Prey => o.life.prey_consumptions_count as f64,
            Self::Reproductions => o.reproductions_count as f64,
            Self::Neurons => o.life.brain.network().map_or(0.0, |n| n.inter.len() as f64),
            Self::Synapses => (o.life.brain.network()).map_or(0.0, |n| f64::from(n.synapse_count)),
            Self::Receptors => o.genome.receptors().len() as f64,
            Self::BodyMass => o.genome.body().body_mass as f64,
            Self::ReproductionReady => {
                f64::from(ctx.sim.universe().reproduction_ready(ctx.sim.world(), o))
            }
            Self::Hue => o.color.hue() as f64,
        }
    }

    fn decimals(self) -> usize {
        match self {
            Self::X | Self::Y | Self::Z | Self::Energy | Self::Health | Self::MaxHealth => 2,
            Self::Hue => 4,
            Self::Id
            | Self::Age
            | Self::Generation
            | Self::Species
            | Self::Consumptions
            | Self::Plant
            | Self::Prey
            | Self::Reproductions
            | Self::Neurons
            | Self::Synapses
            | Self::Receptors
            | Self::BodyMass
            | Self::ReproductionReady => 0,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Quantity {
    Field(Field),
    Trait(&'static Trait<Genome>),
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Field(field) => write!(f, "{field}"),
            Self::Trait(gene) => f.write_str(gene.name),
        }
    }
}

impl Quantity {
    pub fn parse(name: &str) -> Result<Self> {
        let field = name.parse().ok().map(Self::Field);
        field
            .or_else(|| find_trait(name).map(Self::Trait))
            .ok_or_else(|| anyhow!("unknown field `{name}`, valid fields: {}", Self::names()))
    }

    fn names() -> String {
        let traits = <Genome as parts::Genome>::TRAITS.iter().map(|t| t.name);
        let fields = Field::VARIANTS.iter().copied();
        let extra = traits.filter(|name| !Field::VARIANTS.contains(name));
        fields.chain(extra).collect::<Vec<_>>().join(" ")
    }

    fn value(self, ctx: &ReadCtx, o: &OrganismState) -> f64 {
        match self {
            Self::Field(field) => field.value(ctx, o),
            Self::Trait(gene) => (gene.read)(&o.genome),
        }
    }

    fn decimals(self, value: f64) -> usize {
        match self {
            Self::Field(field) => field.decimals(),
            Self::Trait(_) if value.fract() == 0.0 => 0,
            Self::Trait(_) => 4,
        }
    }

    fn json(self, ctx: &ReadCtx, o: &OrganismState) -> Value {
        let v = self.value(ctx, o);
        if self.decimals(v) == 0 {
            json!(v as i64)
        } else {
            json!(v)
        }
    }

    fn text(self, ctx: &ReadCtx, o: &OrganismState) -> String {
        let v = self.value(ctx, o);
        match self.decimals(v) {
            0 => (v as i64).to_string(),
            digits => format!("{v:.digits$}"),
        }
    }
}

const DEFAULT_FIND_FIELDS: &[Field] = &[
    Field::Id,
    Field::Energy,
    Field::Age,
    Field::Generation,
    Field::Consumptions,
    Field::Reproductions,
];

pub fn find(
    ctx: &ReadCtx,
    expression: &[&str],
    fields_spec: Option<&str>,
    limit: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    let limit = limit.unwrap_or(20);
    let predicate = Predicate::parse(expression)?;

    let fields: Vec<Quantity> = match fields_spec {
        Some(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Quantity::parse)
            .collect::<Result<_>>()?,
        None => DEFAULT_FIND_FIELDS
            .iter()
            .map(|&f| Quantity::Field(f))
            .collect(),
    };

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
                    obj.insert(f.to_string(), f.json(ctx, o));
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
        fields
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )?;
    for o in shown {
        let cells: Vec<String> = fields
            .iter()
            .map(|f| format!("{f}={}", f.text(ctx, o)))
            .collect();
        writeln!(out, "  {}", cells.join(" "))?;
    }
    Ok(())
}

pub fn top(
    ctx: &ReadCtx,
    field: Quantity,
    count: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    let n = count.unwrap_or(10);
    let orgs = ctx.sim.organisms();
    let mut rows: Vec<_> = orgs.iter().map(|o| (o, field.value(ctx, o))).collect();
    rows.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.id.cmp(&b.id)));
    if fmt.is_json() {
        let rows: Vec<_> = rows.iter().take(n).map(|(o, value)| {
            json!({ "id": o.id, "value": value, "position": o.position, "generation": o.generation,
                "energy": o.energy, "age": o.age_turns, "consumptions": o.life.consumptions_count(),
                "reproductions": o.reproductions_count, "last_motors": o.life.last_motors })
        }).collect();
        return writeln!(out, "{}", json!({"field": field.to_string(), "rows": rows}))
            .map_err(Into::into);
    }
    writeln!(out, "top {n} by {field}:")?;
    for (o, value) in rows.iter().take(n) {
        writeln!(
            out,
            "  id={:<6} {field}={:<12.3} energy={:.1} age={} gen={} consum={} repro={} last={:?}",
            o.id.0,
            value,
            o.energy,
            o.age_turns,
            o.generation,
            o.life.consumptions_count(),
            o.reproductions_count,
            o.life.last_motors
        )?;
    }
    Ok(())
}

pub fn hist(ctx: &ReadCtx, field: Quantity, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let vals: Vec<_> = ctx
        .sim
        .organisms()
        .iter()
        .map(|o| field.value(ctx, o))
        .collect();
    if vals.is_empty() {
        if fmt.is_json() {
            writeln!(
                out,
                "{}",
                json!({"field": field.to_string(), "n": 0, "bins": []})
            )?;
        } else {
            writeln!(out, "(no organisms)")?;
        }
        return Ok(());
    }
    let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let bins = if min == max { 1 } else { 10 };
    let width = ((max - min) / bins as f64).max(f64::MIN_POSITIVE);
    let mut counts = vec![0u64; bins];
    for v in &vals {
        let b = (((v - min) / width) as usize).min(bins - 1);
        counts[b] += 1;
    }
    if fmt.is_json() {
        let rows: Vec<_> = counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let lo = min + i as f64 * width;
                let hi = if i + 1 == bins {
                    max
                } else {
                    min + (i + 1) as f64 * width
                };
                json!({"lo": lo, "hi": hi, "count": count})
            })
            .collect();
        return writeln!(
            out,
            "{}",
            json!({"field": field.to_string(), "n": vals.len(), "bins": rows})
        )
        .map_err(Into::into);
    }
    let peak = counts.iter().copied().max().unwrap_or(1).max(1);
    writeln!(out, "{field} histogram ({} organisms):", vals.len())?;
    for (i, c) in counts.iter().enumerate() {
        let lo = min + i as f64 * width;
        let hi = if i + 1 == bins { max } else { lo + width };
        let end = if i + 1 == bins { "]" } else { ")" };
        let bar = "#".repeat((c * 40 / peak) as usize);
        writeln!(out, "  [{lo:>9.1}, {hi:>9.1}{end} {c:>8} {bar}")?;
    }
    Ok(())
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
            CmpOp::Eq => (lhs - rhs).abs() <= 1e-6 * lhs.abs().max(rhs.abs()).max(1.0),
            CmpOp::Ne => (lhs - rhs).abs() > 1e-6 * lhs.abs().max(rhs.abs()).max(1.0),
        }
    }
}

struct Comparison {
    field: Quantity,
    op: CmpOp,
    value: f64,
}

#[derive(Clone, Copy)]
enum Join {
    And,
    Or,
}

struct Predicate {
    first: Comparison,
    rest: Vec<(Join, Comparison)>,
}

impl Predicate {
    fn parse(tokens: &[&str]) -> Result<Predicate> {
        let mut flat = Vec::new();
        for token in tokens.iter().flat_map(|s| s.split_whitespace()) {
            split_comparison_token(token, &mut flat);
        }
        if flat.is_empty() {
            bail!("find needs a predicate, e.g. `find energy > 100 and age < 50`");
        }
        let mut iter = flat.into_iter();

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
        let actual = self.field.value(ctx, o);
        if matches!(self.field, Quantity::Field(Field::Id | Field::Species)) {
            match self.op {
                CmpOp::Eq => return actual == self.value,
                CmpOp::Ne => return actual != self.value,
                _ => {}
            }
        }
        self.op.apply(actual, self.value)
    }
}

fn split_comparison_token<'a>(tok: &'a str, out: &mut Vec<&'a str>) {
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
            out.push(&tok[..pos]);
        }
        out.push(&tok[pos..end]);
        if end < tok.len() {
            out.push(&tok[end..]);
        }
    } else {
        out.push(tok);
    }
}

fn parse_comparison<'a>(iter: &mut impl Iterator<Item = &'a str>) -> Result<Comparison> {
    let name = iter
        .next()
        .ok_or_else(|| anyhow!("expected a field name"))?;
    let field = Quantity::parse(name)?;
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
