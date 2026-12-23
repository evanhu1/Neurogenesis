use anyhow::{anyhow, Result};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;

const SUGGESTIONS: usize = 3;

pub fn parse_setting(setting: &str) -> Option<(String, String)> {
    let (key, value) = setting.split_once('=')?;
    Some((key.trim().to_owned(), value.trim().to_owned()))
}

pub fn resolve_settings<S>(overrides: &[(String, String)]) -> Result<S>
where
    S: Default + Serialize + DeserializeOwned,
{
    override_settings(S::default(), overrides)
}

pub fn override_settings<S>(settings: S, overrides: &[(String, String)]) -> Result<S>
where
    S: Serialize + DeserializeOwned,
{
    if overrides.is_empty() {
        return Ok(settings);
    }
    let mut tree = serde_json::to_value(settings)?;
    for (name, value) in overrides {
        let Some(slot) = find(&mut tree, name) else {
            return Err(anyhow!(
                "unknown setting `{name}`; the closest are {}",
                closest(&tree, name).join(", ")
            ));
        };
        *slot = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.clone()));
    }
    serde_json::from_value(tree).map_err(|e| anyhow!("invalid setting: {e}"))
}

pub fn list_settings<S: Serialize>(settings: &S) -> Result<Vec<(String, Value)>> {
    let mut list = Vec::new();
    flatten("", serde_json::to_value(settings)?, &mut list);
    Ok(list)
}

fn flatten(prefix: &str, value: Value, list: &mut Vec<(String, Value)>) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                let name = if prefix.is_empty() {
                    key
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(&name, value, list);
            }
        }
        value => list.push((prefix.to_owned(), value)),
    }
}

fn closest(tree: &Value, name: &str) -> Vec<String> {
    let mut list = Vec::new();
    flatten("", tree.clone(), &mut list);
    let name = bare(name);
    let mut scored: Vec<_> = list
        .into_iter()
        .map(|(key, _)| (strsim::jaro_winkler(bare(&key), name), key))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let keys = scored.into_iter().map(|(_, key)| key);
    keys.take(SUGGESTIONS).collect()
}

fn bare(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

fn find<'a>(settings: &'a mut Value, name: &str) -> Option<&'a mut Value> {
    let fields = settings.as_object_mut()?;
    if let Some((group, key)) = name.split_once('.') {
        return fields.get_mut(group)?.as_object_mut()?.get_mut(key);
    }
    if fields.get(name).is_some_and(|value| !value.is_object()) {
        return fields.get_mut(name);
    }
    fields
        .values_mut()
        .find_map(|group| group.as_object_mut()?.get_mut(name))
}
