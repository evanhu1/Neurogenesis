use crate::{take_format, App};
use anyhow::{anyhow, bail, Result};
use std::io::Write;
use strum::EnumString;
use views::{BrainView, Field};

#[derive(EnumString)]
#[strum(serialize_all = "kebab-case")]
pub(super) enum ReadCommand {
    Turn,
    #[strum(serialize = "scorecard", serialize = "pillars")]
    Scorecard,
    State,
    Eco,
    Food,
    Lineage,
    Genome,
    Timeseries,
    Inspect,
    Top,
    Hist,
    Find,
    Brain,
    Decide,
}

impl ReadCommand {
    pub(super) fn run(self, app: &App, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (format, rest) = take_format(app.format, args);
        let ctx = app.world.read(format);
        let mut args = rest.into_iter();
        match self {
            Self::Turn => views::turn(&ctx, out),
            Self::Scorecard => views::scorecard(&ctx, out),
            Self::State => views::state(&ctx, out),
            Self::Eco => views::eco(&ctx, out),
            Self::Food => views::food(&ctx, out),
            Self::Lineage => views::lineage(&ctx, out),
            Self::Genome => {
                let mut gene = None;
                let mut drift = false;
                while let Some(arg) = args.next() {
                    match arg {
                        "--gene" => {
                            gene = Some(args.next().ok_or_else(|| anyhow!("--gene needs a name"))?)
                        }
                        "--drift" => drift = true,
                        other => bail!("unknown genome arg `{other}`"),
                    }
                }
                views::genome(&ctx, gene, drift, out)
            }
            Self::Timeseries => {
                let mut cols = None;
                let mut last = None;
                while let Some(arg) = args.next() {
                    match arg {
                        "--cols" => {
                            cols =
                                Some(args.next().ok_or_else(|| {
                                    anyhow!("--cols needs a comma-separated list")
                                })?)
                        }
                        "--last" => {
                            last = Some(
                                args.next()
                                    .ok_or_else(|| anyhow!("--last needs a value"))?
                                    .parse()?,
                            )
                        }
                        other => bail!("unknown timeseries arg `{other}`"),
                    }
                }
                views::timeseries(&ctx, cols, last, out)
            }
            Self::Inspect => views::inspect(&ctx, organism_id("inspect", args.next())?, out),
            Self::Decide => views::decide(&ctx, organism_id("decide", args.next())?, out),
            Self::Brain => {
                let id = organism_id("brain", args.next())?;
                let mut view = BrainView::default();
                while let Some(arg) = args.next() {
                    match arg {
                        "--view" => {
                            view = BrainView::parse(args.next().ok_or_else(|| {
                                anyhow!("--view needs summary|synapses|activations|dot")
                            })?)?
                        }
                        other => bail!("unknown brain arg `{other}`"),
                    }
                }
                views::brain(&ctx, id, view, out)
            }
            Self::Top => {
                let field = Field::parse(args.next().ok_or_else(|| anyhow!("top needs a field"))?)?;
                let n = args.next().map(str::parse).transpose()?;
                views::top(&ctx, field, n, out)
            }
            Self::Hist => {
                let field =
                    Field::parse(args.next().ok_or_else(|| anyhow!("hist needs a field"))?)?;
                views::hist(&ctx, field, out)
            }
            Self::Find => {
                let mut expression = Vec::new();
                let mut fields = None;
                let mut limit = None;
                while let Some(arg) = args.next() {
                    match arg {
                        "--fields" => {
                            fields =
                                Some(args.next().ok_or_else(|| {
                                    anyhow!("--fields needs a comma-separated list")
                                })?)
                        }
                        "--limit" => {
                            limit = Some(
                                args.next()
                                    .ok_or_else(|| anyhow!("--limit needs a value"))?
                                    .parse()?,
                            )
                        }
                        word => expression.push(word),
                    }
                }
                views::find(&ctx, &expression, fields, limit, out)
            }
        }
    }
}

fn organism_id(command: &str, id: Option<&str>) -> Result<u64> {
    Ok(id
        .ok_or_else(|| anyhow!("{command} needs an organism id"))?
        .parse()?)
}
