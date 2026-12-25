use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub world_width: u32,
    pub matter: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            world_width: 50,
            matter: 0.045,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<(), String> {
        if self.matter.is_finite() && self.matter > 0.0 {
            Ok(())
        } else {
            Err("matter must be finite and greater than zero".into())
        }
    }
}
