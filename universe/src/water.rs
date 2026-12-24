use kernel::Vec3;
use serde::{Deserialize, Serialize};

pub(crate) const CELL: f32 = 3.0;
const KEEP: f32 = 0.95;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Water {
    side: usize,
    scale: f32,
    cells: Vec<Vec3>,
}

impl Water {
    pub fn new(width: f32) -> Self {
        let side = (width / CELL).max(2.0) as usize;
        Self {
            side,
            scale: side as f32 / width,
            cells: vec![Vec3::ZERO; side.pow(3)],
        }
    }

    pub fn leak(&mut self, place: Vec3, scent: Vec3) {
        for (cell, share) in self.corners(place) {
            self.cells[cell] += share * scent;
        }
    }

    pub fn smell(&self, place: Vec3) -> Vec3 {
        let corners = self.corners(place).into_iter();
        corners.map(|(cell, share)| share * self.cells[cell]).sum()
    }

    pub fn spread(&mut self) {
        let side = self.side;
        let still = self.cells.clone();
        let row = |y: usize, z: usize| &still[(z % side * side + y % side) * side..][..side];
        for (at, cells) in self.cells.chunks_exact_mut(side).enumerate() {
            let (y, z) = (at % side, at / side);
            let here = row(y, z);
            let (over, under) = (row(y + 1, z), row(y + side - 1, z));
            let (north, south) = (row(y, z + 1), row(y, z + side - 1));
            for x in 0..side {
                let east = here[if x + 1 < side { x + 1 } else { 0 }];
                let west = here[if x > 0 { x - 1 } else { side - 1 }];
                let beside = east + west + north[x] + south[x];
                cells[x] = KEEP / 7.0 * (here[x] + over[x] + under[x] + beside);
            }
        }
    }

    fn corners(&self, place: Vec3) -> [(usize, f32); 8] {
        let place = place * self.scale + self.side as f32;
        std::array::from_fn(|corner| {
            let (mut cell, mut share) = (0, 1.0);
            for axis in 0..3 {
                let far = corner >> axis & 1;
                let part = place[axis].fract();
                cell = cell * self.side + (place[axis] as usize + far) % self.side;
                share *= if far == 1 { part } else { 1.0 - part };
            }
            (cell, share)
        })
    }
}
