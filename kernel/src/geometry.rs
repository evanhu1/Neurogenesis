pub use glam::{IVec3, Quat, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

pub const ORGANISM_RADIUS: f32 = 0.32;
pub const ITEM_RADIUS: f32 = 0.23;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(transparent)]
pub struct Orientation(pub Quat);

impl Orientation {
    pub fn forward(self) -> Vec3 {
        self.0 * Vec3::X
    }

    pub fn pitch(self, radians: f32) -> Self {
        Self((self.0 * Quat::from_rotation_z(radians)).normalize())
    }

    pub fn steer(self, turn: Vec2) -> Self {
        let axis = Vec3::new(0.0, -turn.x, turn.y);
        Self((self.0 * Quat::from_scaled_axis(axis)).normalize())
    }

    pub fn opposite(self) -> Self {
        Self(self.0 * Quat::from_xyzw(0.0, 1.0, 0.0, 0.0))
    }
}
