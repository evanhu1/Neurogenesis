use anyhow::{anyhow, Result};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;

pub fn parse_setting(setting: &str) -> Option<(String, String)> {
    let (key, value) = setting.split_once('=')?;
    Some((key.trim().to_owned(), value.trim().to_owned()))
}

pub fn resolve_settings<S>(overrides: &[(String, String)]) -> Result<S>
where
    S: Default + Serialize + DeserializeOwned,
{
    if overrides.is_empty() {
        return Ok(S::default());
    }
    let mut settings = serde_json::to_value(S::default())?;
    for (name, value) in overrides {
        let slot = find(&mut settings, name).ok_or_else(|| anyhow!("unknown setting `{name}`"))?;
        *slot = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.clone()));
    }
    serde_json::from_value(settings).map_err(|e| anyhow!("invalid setting: {e}"))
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
