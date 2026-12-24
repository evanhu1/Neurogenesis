use crate::output::{num, table, write_json, Stats};
use crate::selection::select;
use crate::ReadCtx;
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::Write;
use universe::{fit, OrganismState};

pub(super) struct Trait {
    pub name: &'static str,
    group: &'static str,
    pub read: fn(&OrganismState) -> f64,
}

const fn body(name: &'static str, read: fn(&OrganismState) -> f64) -> Trait {
    let group = "body";
    Trait { name, group, read }
}

pub(super) const TRAITS: &[Trait] = &[
    body("ripe", |o| o.life.motors.ripe.into()),
    body("cannibal", |o| fit(o.life.motors.mouth, o.color).into()),
    Trait {
        name: "links",
        group: "brain",
        read: |o| o.genome.links.len() as f64,
    },
];

pub(super) fn find_trait(name: &str) -> Option<&'static Trait> {
    TRAITS.iter().find(|t| t.name == name)
}

pub fn traits(organism: &OrganismState) -> impl Iterator<Item = (&'static str, f64)> + '_ {
    TRAITS.iter().map(|t| (t.name, (t.read)(organism)))
}

pub(super) fn means(organisms: &[OrganismState]) -> BTreeMap<String, f64> {
    let mean = |t: &Trait| {
        let total: f64 = organisms.iter().map(t.read).sum();
        (t.name.to_owned(), total / organisms.len() as f64)
    };
    if organisms.is_empty() {
        return BTreeMap::new();
    }
    TRAITS.iter().map(mean).collect()
}

#[derive(Serialize)]
struct GenomeView {
    population: usize,
    genes: BTreeMap<&'static str, GenomeGeneStat>,
    #[serde(flatten)]
    changes: Option<GenomeDrift>,
}

#[derive(Serialize)]
struct GenomeDrift {
    baseline_turn: Option<u64>,
    drift: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct GenomeGeneStat {
    group: &'static str,
    stats: Option<Stats>,
}

pub fn genome(ctx: &ReadCtx, expression: Option<&str>, out: &mut impl Write) -> Result<()> {
    let chosen = select(ctx, expression)?;
    let start = &ctx.recorder.gene_means_at_start;
    let genes: BTreeMap<_, _> = TRAITS
        .iter()
        .map(|t| {
            let stats = Stats::of(chosen.iter().map(|o| (t.read)(o)));
            let group = t.group;
            (t.name, GenomeGeneStat { group, stats })
        })
        .collect();
    let drift: BTreeMap<_, _> = genes
        .iter()
        .filter_map(|(&name, gene)| {
            let change = gene.stats?.mean - start.get(name)?;
            Some((name.to_owned(), change))
        })
        .collect();
    let baseline_turn = ctx.recorder.started_turn;
    if ctx.format.is_json() {
        return write_json(
            out,
            GenomeView {
                population: chosen.len(),
                genes,
                changes: Some(GenomeDrift {
                    baseline_turn: Some(baseline_turn),
                    drift,
                }),
            },
        );
    }

    writeln!(
        out,
        "{} organisms; change is the mean now minus the mean at turn {baseline_turn}",
        chosen.len()
    )?;
    let mut header = vec!["trait", "change"];
    header.extend(Stats::COLUMNS);
    let rows: Vec<_> = TRAITS
        .iter()
        .filter_map(|t| {
            let change = drift.get(t.name).map_or("-".into(), |&v| signed(v));
            let mut row = vec![t.name.to_owned(), change];
            row.extend(genes[t.name].stats?.cells());
            Some(row)
        })
        .collect();
    table(out, &header, &rows).map_err(Into::into)
}

pub(super) fn signed(value: f64) -> String {
    let text = num(value);
    if value > 0.0 {
        format!("+{text}")
    } else {
        text
    }
}
