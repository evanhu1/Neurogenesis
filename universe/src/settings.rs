use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub world_width: u32,
    pub founders: u32,
    pub blooms: u32,
    pub matter: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            world_width: 96,
            founders: 4_000,
            blooms: 30,
            matter: 2_000_000.0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<(), String> {
        if self.founders > 0 && self.blooms > 0 && self.matter.is_finite() && self.matter > 0.0 {
            Ok(())
        } else {
            Err("founders, blooms and matter must be finite and greater than zero".into())
        }
    }
}
