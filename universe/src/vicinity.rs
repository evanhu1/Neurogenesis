use kernel::{Vec3, Vec4};
use std::array::from_fn;

const CELL_WIDTH: f32 = 4.5;
const LANES: usize = 4;

pub trait Sensor<const TRAITS: usize> {
    fn feel(&mut self, offset: [Vec4; 3], near: Vec4, traits: [Vec4; TRAITS]);
}

#[derive(Debug)]
pub struct Vicinity<const TRAITS: usize> {
    width: f32,
    side: usize,
    starts: Vec<u32>,
    places: [Vec<f32>; 3],
    traits: [Vec<f32>; TRAITS],
}

impl<const TRAITS: usize> Default for Vicinity<TRAITS> {
    fn default() -> Self {
        Self {
            width: 0.0,
            side: 0,
            starts: Vec::new(),
            places: from_fn(|_| Vec::new()),
            traits: from_fn(|_| Vec::new()),
        }
    }
}

impl<const TRAITS: usize> Vicinity<TRAITS> {
    pub fn chart<T>(
        &mut self,
        width: f32,
        things: &[T],
        place: impl Fn(&T) -> Vec3,
        traits: impl Fn(&T) -> [f32; TRAITS],
    ) {
        self.width = width;
        self.side = (width / CELL_WIDTH).max(1.0) as usize;
        self.starts.clear();
        self.starts.resize(self.side.pow(3) + 2, 0);
        for thing in things {
            let cell = self.cell(place(thing));
            self.starts[cell + 2] += 1;
        }
        for cell in 2..self.starts.len() {
            self.starts[cell] += self.starts[cell - 1];
        }
        for column in self.places.iter_mut().chain(&mut self.traits) {
            column.clear();
            column.resize(things.len() + LANES, 0.0);
        }
        for thing in things {
            let position = place(thing);
            let cell = self.cell(position);
            let slot = self.starts[cell + 1] as usize;
            self.starts[cell + 1] += 1;
            for (column, value) in self.places.iter_mut().zip(position.to_array()) {
                column[slot] = value;
            }
            for (column, value) in self.traits.iter_mut().zip(traits(thing)) {
                column[slot] = value;
            }
        }
    }

    #[inline(always)]
    pub fn near(&self, center: Vec3, range: f32, sensor: &mut impl Sensor<TRAITS>) {
        let side = self.side as i32;
        let (y_first, y_last) = self.span(center.y, range);
        let (z_first, z_last) = self.span(center.z, range);
        for z in z_first..=z_last {
            let z_gap = self.gap(center.z, z);
            for y in y_first.max(0)..=y_last.min(side - 1) {
                let y_gap = self.gap(center.y, y);
                let breadth = range * range - z_gap * z_gap - y_gap * y_gap;
                if breadth <= 0.0 {
                    continue;
                }
                let (first, last) = self.span(center.x, breadth.sqrt());
                let runs = if first < 0 {
                    [(first + side, side), (0, last + 1)]
                } else if last >= side {
                    [(first, side), (0, last + 1 - side)]
                } else {
                    [(first, last + 1), (0, 0)]
                };
                let row = (z.rem_euclid(side) * side + y) * side;
                for (first, end) in runs {
                    let start = self.starts[(row + first) as usize] as usize;
                    let end = self.starts[(row + end) as usize] as usize;
                    self.pass(start, end, center, range, sensor);
                }
            }
        }
    }

    #[inline(always)]
    fn pass(
        &self,
        start: usize,
        end: usize,
        center: Vec3,
        range: f32,
        sensor: &mut impl Sensor<TRAITS>,
    ) {
        const ORDER: Vec4 = Vec4::new(0.0, 1.0, 2.0, 3.0);
        let (width, half) = (Vec4::splat(self.width), Vec4::splat(self.width * 0.5));
        let nearest = |d: Vec4| {
            let d = d - Vec4::select(d.cmpgt(half), width, Vec4::ZERO);
            d + Vec4::select(d.cmplt(-half), width, Vec4::ZERO)
        };
        let [xs, ys, zs] = &self.places;
        let shrink = Vec4::splat(1.0 / (range * range));
        for at in (start..end).step_by(LANES) {
            let x = nearest(Vec4::from_slice(&xs[at..]) - center.x);
            let y = Vec4::from_slice(&ys[at..]) - center.y;
            let z = nearest(Vec4::from_slice(&zs[at..]) - center.z);
            let d2 = x * x + y * y + z * z;
            let there = ORDER.cmplt(Vec4::splat((end - at) as f32)) & d2.cmpgt(Vec4::ZERO);
            let near = (Vec4::ONE - d2 * shrink).max(Vec4::ZERO);
            let near = Vec4::select(there, near * near / (Vec4::ONE + d2), Vec4::ZERO);
            let traits = from_fn(|k| Vec4::from_slice(&self.traits[k][at..]));
            sensor.feel([x, y, z], near, traits);
        }
    }

    #[inline(always)]
    fn span(&self, along: f32, range: f32) -> (i32, i32) {
        let first = ((along - range) * self.scale()).floor() as i32;
        let last = ((along + range) * self.scale()).floor() as i32;
        if last - first + 1 < self.side as i32 {
            (first, last)
        } else {
            (0, self.side as i32 - 1)
        }
    }

    #[inline(always)]
    fn gap(&self, along: f32, cell: i32) -> f32 {
        let from_middle = (cell as f32 + 0.5) / self.scale() - along;
        let wrapped = from_middle - (from_middle / self.width).round() * self.width;
        (wrapped.abs() - 0.5 / self.scale()).max(0.0)
    }

    #[inline(always)]
    fn scale(&self) -> f32 {
        self.side as f32 / self.width
    }

    fn cell(&self, position: Vec3) -> usize {
        let scale = self.scale();
        let axis = |along: f32| ((along * scale) as usize).min(self.side - 1);
        (axis(position.z) * self.side + axis(position.y)) * self.side + axis(position.x)
    }
}

#[derive(Clone, Copy, Default)]
pub struct Trace {
    total: Vec4,
    strongest: Vec4,
    source: [Vec4; 3],
}

impl Trace {
    #[inline(always)]
    pub fn add(&mut self, strength: Vec4, offset: [Vec4; 3]) {
        let stronger = strength.cmpgt(self.strongest);
        self.total += strength;
        self.strongest = self.strongest.max(strength);
        for (source, offset) in self.source.iter_mut().zip(offset) {
            *source = Vec4::select(stronger, offset, *source);
        }
    }

    pub fn total(&self) -> f32 {
        self.total.element_sum()
    }

    pub fn strongest(&self) -> (f32, Vec3) {
        let at = self.strongest.max_position();
        let source = Vec3::from_array(self.source.map(|axis| axis[at]));
        (self.strongest[at], source)
    }
}
