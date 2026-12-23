use crate::program::Program;
use crate::{built_program, root};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use views::output::{num, table, Format};

const FILE: &str = "scores.jsonl";
const SHORT_ID: usize = 8;

pub type Changes = BTreeMap<String, Value>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub program: String,
    pub judge: String,
    pub bytes: usize,
    pub commit: String,
    pub time: u64,
    pub note: Option<String>,
    pub settings: Changes,
    pub seed: u64,
    pub turns: u64,
    pub richness: i64,
    pub new_kinds: usize,
    pub lucky_kinds: usize,
    pub births: u64,
    pub population: usize,
    pub rates: BTreeMap<String, Option<f64>>,
}

pub fn default_folder() -> PathBuf {
    root().join("artifacts/research")
}

pub fn read(folder: &Path) -> Result<Vec<Record>> {
    let path = folder.join(FILE);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let parse = |(index, line)| {
        serde_json::from_str(line).with_context(|| format!("{} line {}", path.display(), index + 1))
    };
    text.lines().enumerate().map(parse).collect()
}

pub fn append(folder: &Path, record: &Record) -> Result<()> {
    fs::create_dir_all(folder)?;
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join(FILE))?;
    file.write_all(&line).map_err(Into::into)
}

pub fn program_folder(folder: &Path, id: &str) -> PathBuf {
    folder.join("programs").join(id)
}

pub fn keep_source(folder: &Path, program: &Program) -> Result<()> {
    let kept = program_folder(folder, &program.id);
    if !kept.exists() {
        let staged = kept.with_extension(std::process::id().to_string());
        copy_tree(&root().join("universe"), &staged.join("universe"))?;
        place(&staged, &kept)?;
    }
    Ok(())
}

pub fn place(staged: &Path, kept: &Path) -> Result<()> {
    if kept.exists() || fs::rename(staged, kept).is_err() && kept.exists() {
        return fs::remove_dir_all(staged).map_err(Into::into);
    }
    if staged.exists() {
        fs::rename(staged, kept)?;
    }
    Ok(())
}

pub fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    if from.is_file() {
        fs::copy(from, to)?;
        return Ok(());
    }
    fs::create_dir_all(to)?;
    let entries = fs::read_dir(from).with_context(|| format!("reading {}", from.display()))?;
    for entry in entries {
        let entry = entry?;
        copy_tree(&entry.path(), &to.join(entry.file_name()))?;
    }
    Ok(())
}

pub fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |time| time.as_secs())
}

pub fn commit() -> String {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(root())
            .args(args)
            .output();
        output.ok().filter(|o| o.status.success()).map(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            text.trim().to_owned()
        })
    };
    let Some(head) = git(&["rev-parse", "--short", "HEAD"]) else {
        return "-".into();
    };
    let edited = git(&["status", "--porcelain", "--", "universe/src"]);
    if edited.is_some_and(|files| !files.is_empty()) {
        head + "+"
    } else {
        head
    }
}

pub fn short(id: &str) -> &str {
    &id[..id.len().min(SHORT_ID)]
}

pub fn describe(settings: &Changes) -> String {
    if settings.is_empty() {
        return "defaults".into();
    }
    let pairs = settings.iter().map(|(name, value)| {
        let name = name.rsplit('.').next().unwrap_or(name);
        let value = value.as_f64().map_or(value.to_string(), num);
        format!("{name}={value}")
    });
    let pairs: Vec<_> = pairs.collect();
    pairs.join(" ")
}

pub struct Mean {
    pub mean: f64,
    pub error: f64,
}

impl Mean {
    pub fn of(values: &[f64]) -> Self {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let spread: f64 = values.iter().map(|value| (value - mean).powi(2)).sum();
        Self {
            mean,
            error: (spread / (n - 1.0) / n).sqrt(),
        }
    }
}

fn age(time: u64) -> String {
    let minutes = now().saturating_sub(time) / 60;
    match minutes {
        0..=59 => format!("{minutes}m"),
        60..=2879 => format!("{}h", minutes / 60),
        _ => format!("{}d", minutes / 1440),
    }
}

pub fn print_log(folder: &Path, limit: usize, format: Format, out: &mut impl Write) -> Result<()> {
    let records = read(folder)?;
    if format.is_json() {
        return writeln!(out, "{}", serde_json::to_string(&records)?).map_err(Into::into);
    }
    if records.is_empty() {
        return writeln!(out, "nothing scored yet; run `cargo cli score`").map_err(Into::into);
    }
    let judge = built_program().judge;
    let mut groups: BTreeMap<_, Vec<&Record>> = BTreeMap::new();
    for record in &records {
        let settings = describe(&record.settings);
        let key = (&record.program, &record.judge, record.turns, settings);
        groups.entry(key).or_default().push(record);
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, runs)| runs.iter().map(|run| run.time).max());
    let rows: Vec<_> = groups[groups.len().saturating_sub(limit)..]
        .iter()
        .map(|((program, scored_by, turns, settings), runs)| {
            let last = runs[runs.len() - 1];
            let richness: Vec<_> = runs.iter().map(|run| run.richness as f64).collect();
            let alive: Vec<_> = runs.iter().map(|run| run.population as f64).collect();
            let richness = Mean::of(&richness);
            let stale = if **scored_by == judge { "" } else { "*" };
            vec![
                age(last.time),
                format!("{stale}{}", short(program)),
                last.commit.clone(),
                last.bytes.to_string(),
                turns.to_string(),
                runs.len().to_string(),
                num(richness.mean),
                num(richness.error),
                num(Mean::of(&alive).mean.round()),
                settings.clone(),
                last.note.clone().unwrap_or_default(),
            ]
        })
        .collect();
    let header = [
        "age", "program", "commit", "bytes", "turns", "seeds", "richness", "se", "alive",
        "settings", "note",
    ];
    table(out, &header, &rows)?;
    writeln!(
        out,
        "* scored by an earlier kernel, so not comparable. Source of each program: {}",
        folder.join("programs").display()
    )
    .map_err(Into::into)
}
