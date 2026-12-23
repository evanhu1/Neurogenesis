use serde::Serialize;
use std::io::Write;

pub(super) fn write_json(out: &mut impl Write, report: impl Serialize) -> anyhow::Result<()> {
    let ordered = serde_json::to_value(report)?;
    writeln!(out, "{ordered}")?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    Text,
    Json,
}

impl Format {
    pub fn from_flag(json: bool) -> Self {
        if json {
            Self::Json
        } else {
            Self::Text
        }
    }

    pub fn is_json(self) -> bool {
        self == Format::Json
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(super) struct Stats {
    pub n: usize,
    pub min: f64,
    pub p50: f64,
    pub mean: f64,
    pub p90: f64,
    pub max: f64,
}

impl Stats {
    pub(super) fn of(values: impl Iterator<Item = f64>) -> Option<Self> {
        let mut v: Vec<_> = values.collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        Some(Stats {
            n,
            min: v[0],
            p50: percentile(&v, 0.50),
            mean,
            p90: percentile(&v, 0.90),
            max: v[n - 1],
        })
    }

    pub(super) const COLUMNS: [&str; 5] = ["min", "p50", "mean", "p90", "max"];

    pub(super) fn cells(&self) -> [String; 5] {
        [self.min, self.p50, self.mean, self.p90, self.max].map(num)
    }

    pub(super) fn text(&self) -> String {
        let cells = self.cells();
        let pairs = Self::COLUMNS.iter().zip(&cells);
        let pairs: Vec<_> = pairs
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        pairs.join(" ")
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let idx = ((sorted.len() as f64 * q) as usize).min(sorted.len() - 1);
    sorted[idx]
}

pub(super) fn downsample<T>(rows: &[T], value: impl Fn(&T) -> f64) -> Vec<f64> {
    let buckets = rows.len().min(40);
    (0..buckets)
        .map(|index| {
            let lo = index * rows.len() / buckets;
            let hi = (index + 1) * rows.len() / buckets;
            rows[lo..hi].iter().map(&value).sum::<f64>() / (hi - lo) as f64
        })
        .collect()
}

const SPARK_LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

pub(super) fn sparkline(vals: &[f64]) -> String {
    if vals.is_empty() {
        return String::new();
    }
    let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    vals.iter()
        .map(|&v| {
            let level = if span <= 0.0 {
                0
            } else {
                (((v - min) / span) * (SPARK_LEVELS.len() - 1) as f64).round() as usize
            };
            SPARK_LEVELS[level.min(SPARK_LEVELS.len() - 1)]
        })
        .collect()
}

pub fn num(value: f64) -> String {
    if !value.is_finite() {
        return "-".into();
    }
    if value.fract() == 0.0 && value.abs() < 1e15 {
        return format!("{value:.0}");
    }
    let digits = 3 - value.abs().log10().floor() as i32;
    let text = format!("{value:.*}", digits.clamp(0, 8) as usize);
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

pub fn opt(value: Option<f64>) -> String {
    num(value.unwrap_or(f64::NAN))
}

pub fn table(
    out: &mut impl Write,
    header: &[impl AsRef<str>],
    rows: &[Vec<String>],
) -> std::io::Result<()> {
    let header: Vec<_> = header.iter().map(|cell| cell.as_ref().to_owned()).collect();
    let lines = || std::iter::once(&header).chain(rows);
    let widths: Vec<_> = (0..header.len())
        .map(|column| {
            let cells = lines().filter_map(|line| line.get(column));
            cells.map(|cell| cell.chars().count()).max().unwrap_or(0)
        })
        .collect();
    let numeric: Vec<_> = (0..header.len())
        .map(|column| {
            let mut cells = rows.iter().filter_map(|row| row.get(column));
            cells.all(|cell| cell == "-" || cell.parse::<f64>().is_ok())
        })
        .collect();
    for line in lines() {
        let cells = line.iter().zip(widths.iter().zip(&numeric));
        let cells: Vec<_> = cells
            .map(|(cell, (&width, numeric))| {
                if *numeric {
                    format!("{cell:>width$}")
                } else {
                    format!("{cell:<width$}")
                }
            })
            .collect();
        writeln!(out, "  {}", cells.join("  ").trim_end())?;
    }
    Ok(())
}
