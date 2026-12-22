//! Right-handed body frame. +X is forward, +Y is up, +Z is right.
//! Positions serialize as [x, y, z], rotations as [x, y, z, w].
pub use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

pub const ORGANISM_RADIUS: f32 = 0.32;
pub const FOOD_RADIUS: f32 = 0.23;
pub use config::FOVEA_HALF_ANGLE_DEG;
pub const INTERACTION_REACH: f32 = 1.45;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(transparent)]
pub struct Orientation(pub Quat);

impl Orientation {
    pub fn forward(self) -> Vec3 {
        self.0 * Vec3::X
    }

    /// Positive yaw turns right. Applying rotations in local space permits
    /// uninterrupted pitching through the poles, including inverted flight.
    pub fn yaw(self, radians: f32) -> Self {
        Self((self.0 * Quat::from_rotation_y(-radians)).normalize())
    }

    pub fn pitch(self, radians: f32) -> Self {
        Self((self.0 * Quat::from_rotation_z(radians)).normalize())
    }

    pub fn opposite(self) -> Self {
        Self(self.0 * Quat::from_xyzw(0.0, 1.0, 0.0, 0.0))
    }
}

/// Receptive fields of a forward spherical cap. The central field is
/// surrounded by eight equal azimuths in the observer's local frame.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, strum::VariantArray)]
#[repr(u8)]
pub enum VisionSector {
    Forward,
    Right,
    UpRight,
    Up,
    UpLeft,
    Left,
    DownLeft,
    Down,
    DownRight,
}

impl VisionSector {
    pub const ALL: &'static [Self] = <Self as strum::VariantArray>::VARIANTS;
    pub const COUNT: usize = Self::ALL.len();

    /// Classify the center of a visible object in body space. The boundaries
    /// are great circles. No angular stepping or horizontal-plane projection.
    #[inline]
    pub fn for_direction(local: Vec3, outer_cos_sq: f32) -> Option<Self> {
        let inner = FOVEA_HALF_ANGLE_DEG.to_radians().cos().powi(2);
        let d2 = local.length_squared();
        let forward2 = local.x * local.x;
        if local.x <= 0.0 || forward2 < d2 * outer_cos_sq {
            return None;
        }
        if forward2 >= d2 * inner {
            return Some(Self::Forward);
        }
        // tan(22.5°) partitions each quadrant without an atan2.
        const K: f32 = std::f32::consts::SQRT_2 - 1.0;
        let (up, right) = (local.y, local.z);
        Some(if up.abs() <= right.abs() * K {
            if right > 0.0 {
                Self::Right
            } else {
                Self::Left
            }
        } else if right.abs() <= up.abs() * K {
            if up > 0.0 {
                Self::Up
            } else {
                Self::Down
            }
        } else {
            match (right > 0.0, up > 0.0) {
                (true, true) => Self::UpRight,
                (true, false) => Self::DownRight,
                (false, true) => Self::UpLeft,
                (false, false) => Self::DownLeft,
            }
        })
    }
}
