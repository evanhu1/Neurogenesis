use crate::{world_config_from_toml_parts, WorldConfig};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};

pub struct WorldConfigSource {
    path: PathBuf,
    world: String,
    seed: String,
}

impl WorldConfigSource {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let world = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read world config from {}", path.display()))?;
        let seed_path = path.with_file_name("seed_genome.toml");
        let seed = std::fs::read_to_string(&seed_path).with_context(|| {
            format!(
                "failed to read seed genome config from {}",
                seed_path.display()
            )
        })?;
        Ok(Self {
            path: path.to_owned(),
            world,
            seed,
        })
    }

    pub fn resolve(&self, settings: &[(String, String)]) -> Result<WorldConfig> {
        if settings.is_empty() {
            return world_config_from_toml_parts(&self.world, &self.seed)
                .context("world config TOML failed schema deserialization")
                .with_context(|| {
                    format!("failed to parse world config from {}", self.path.display())
                });
        }
        let world = apply_config_overrides(&self.world, settings, false)?;
        let seed = apply_config_overrides(&self.seed, settings, true)?;
        world_config_from_toml_parts(&world, &seed)
            .map_err(|e| anyhow!("config after --set failed schema validation: {e}"))
    }
}

pub fn parse_setting(setting: &str) -> Option<(String, String)> {
    let (key, value) = setting.split_once('=')?;
    Some((key.trim().to_owned(), value.trim().to_owned()))
}

fn apply_config_overrides<'a>(
    raw: &'a str,
    sets: &[(String, String)],
    seed: bool,
) -> Result<std::borrow::Cow<'a, str>> {
    let mut settings = sets
        .iter()
        .filter(|(key, _)| key.starts_with("seed.") == seed)
        .peekable();
    if settings.peek().is_none() {
        return Ok(raw.into());
    }
    let mut doc: toml::Table = raw
        .parse()
        .map_err(|e| anyhow!("config TOML parse failed: {e}"))?;
    for (name, val) in settings {
        let key = name.strip_prefix("seed.").unwrap_or(name);
        let slot = if doc.contains_key(key) {
            doc.get_mut(key)
        } else {
            doc.iter_mut()
                .find_map(|(_, section)| section.as_table_mut()?.get_mut(key))
        };
        *slot.ok_or_else(|| anyhow!("unknown setting `{name}`"))? = coerce_toml_value(val);
    }
    Ok(toml::to_string(&doc)?.into())
}

fn coerce_toml_value(raw: &str) -> toml::Value {
    if let Ok(i) = raw.parse::<i64>() {
        return toml::Value::Integer(i);
    }
    if let Ok(f) = raw.parse::<f64>() {
        return toml::Value::Float(f);
    }
    if let Ok(b) = raw.parse::<bool>() {
        return toml::Value::Boolean(b);
    }
    toml::Value::String(raw.to_string())
}
