pub use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

pub const ORGANISM_RADIUS: f32 = 0.32;
pub const FOOD_RADIUS: f32 = 0.23;
pub const INTERACTION_REACH: f32 = 1.45;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(transparent)]
pub struct Orientation(pub Quat);

impl Orientation {
    pub fn forward(self) -> Vec3 {
        self.0 * Vec3::X
    }

    pub fn yaw(self, radians: f32) -> Self {
        Self((self.0 * Quat::from_rotation_y(-radians)).normalize())
    }

    pub fn pitch(self, radians: f32) -> Self {
        Self((self.0 * Quat::from_rotation_z(radians)).normalize())
    }

    pub fn steer(self, yaw: f32, pitch: f32) -> Self {
        if yaw == 0.0 && pitch == 0.0 {
            return self;
        }
        let axis = Vec3::new(0.0, -yaw, pitch) * std::f32::consts::FRAC_PI_4;
        Self((self.0 * Quat::from_scaled_axis(axis)).normalize())
    }

    pub fn opposite(self) -> Self {
        Self(self.0 * Quat::from_xyzw(0.0, 1.0, 0.0, 0.0))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VisualReceptor {
    pub axis: Vec3,
    pub focus: f32,
}

impl Default for VisualReceptor {
    fn default() -> Self {
        Self {
            axis: Vec3::X,
            focus: 0.0,
        }
    }
}
