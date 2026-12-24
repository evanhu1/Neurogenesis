use crate::genes::{links, traits, Link};
use crate::kinds::{changed, changed_text, label, meals};
use crate::output::{num, table, write_json};
use crate::ReadCtx;
use anyhow::{bail, Result};
use metrics::{LifeRecord, Lives};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;
use strum::VariantArray;
use universe::parts::{Action, Meals, Sense};
use universe::OrganismState;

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
            let record = LifeRecord {
                meals: meals(ctx, &record),
                ..record
            };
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
            json!({ "id": id, "past": past, "now": alive.ok().map(organism_json) }),
        );
    }
    if let Some((lives, record)) = past {
        write_past(ctx, lives, &record, out)?;
    }
    match alive {
        Ok(o) => write_organism(o, out),
        Err(_) => Ok(()),
    }
}

fn write_past(ctx: &ReadCtx, lives: &Lives, life: &LifeRecord, out: &mut impl Write) -> Result<()> {
    let end = life.died.unwrap_or(ctx.sim.turn());
    let Meals { water, prey } = meals(ctx, life);
    writeln!(
        out,
        "organism {}, kind {}: born turn {}, {} at age {}, {} offspring, took {} from the water and {} from prey",
        life.id,
        label(ctx.kinds()?.of(life.id)),
        life.born,
        if life.died.is_some() { "died" } else { "alive" },
        end - life.born,
        life.offspring,
        num(water.into()),
        num(prey.into()),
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

fn organism_json(o: &OrganismState) -> Value {
    let traits = traits(&o.genome).map(|(name, v)| (name.to_owned(), json!(v)));
    let named = |values: Vec<(String, f32)>| values.into_iter().collect::<BTreeMap<_, _>>();
    json!({
        "position": o.position, "facing": o.facing, "energy": o.energy,
        "age": o.age_turns, "generation": o.generation, "offspring": o.reproductions_count,
        "meals": o.life.meals, "wound": o.life.wound,
        "genome": o.genome, "traits": traits.collect::<Map<_, _>>(),
        "senses": named(senses(o)), "drives": named(drives(o)), "thrust": o.life.thrust(),
    })
}

fn write_organism(o: &OrganismState, out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "now: energy {}, generation {}, at {:.2} facing {:.2}, lost {} to bites",
        num(o.energy.into()),
        o.generation,
        o.position,
        o.facing,
        num(o.life.wound.into()),
    )?;
    let traits = traits(&o.genome).map(|(name, value)| format!("{name} {}", num(value)));
    writeln!(out, "traits: {}", traits.collect::<Vec<_>>().join(", "))?;
    let list = |values: Vec<(String, f32)>| {
        let live = values.into_iter().filter(|(_, value)| *value != 0.0);
        let named = live.map(|(name, value)| format!("{name} {}", num(value.into())));
        named.collect::<Vec<_>>().join(", ")
    };
    writeln!(out, "senses, zeros left out: {}", list(senses(o)))?;
    writeln!(out, "drives: {}", list(drives(o))).map_err(Into::into)
}

fn senses(o: &OrganismState) -> Vec<(String, f32)> {
    let named = Sense::VARIANTS.iter().zip(o.life.senses);
    named
        .map(|(sense, value)| (format!("{sense:?}"), value))
        .collect()
}

fn drives(o: &OrganismState) -> Vec<(String, f32)> {
    let named = Action::VARIANTS.iter().zip(o.life.drives);
    named
        .map(|(action, value)| (format!("{action:?}"), value))
        .collect()
}

pub fn brain(ctx: &ReadCtx, id: u64, dot: bool, out: &mut impl Write) -> Result<()> {
    let o = ctx.organism(id)?;
    let mut links: Vec<_> = links(&o.genome).collect();
    links.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    if dot {
        return out.write_all(graph(&links)?.as_bytes()).map_err(Into::into);
    }
    let signal = |link: &Link| o.life.senses[link.from as usize];
    if ctx.format.is_json() {
        let links = links.iter().map(|link| {
            json!({ "from": link.from, "to": link.to, "weight": link.weight, "signal": signal(link) })
        });
        return write_json(out, json!({ "id": id, "links": links.collect::<Vec<_>>() }));
    }
    writeln!(out, "brain of organism {id}: {} links", links.len())?;
    let rows = links.iter().map(|link| {
        vec![
            format!("{:?}", link.from),
            format!("{:?}", link.to),
            num(link.weight.into()),
            num(signal(link).into()),
        ]
    });
    let header = ["from", "to", "weight", "signal"];
    table(out, &header, &rows.collect::<Vec<_>>()).map_err(Into::into)
}

fn graph(links: &[Link]) -> Result<String> {
    let mut dot = String::from("digraph brain {\n  rankdir=LR;\n");
    for link in links {
        let Link { from, to, weight } = link;
        writeln!(dot, "  \"{from:?}\" -> \"{to:?}\" [label=\"{weight:.2}\"];")?;
    }
    dot.push_str("}\n");
    Ok(dot)
}
