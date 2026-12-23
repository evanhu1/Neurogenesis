use kernel::{Vec3, Vec4};

const LANES: usize = 4;
const BLOCK: usize = 8;
const BATCH: usize = 32;
const BINS_PER_ROW: usize = 2;

pub trait Sensor<const TRAITS: usize> {
    fn feel(&mut self, near: Near<TRAITS>);
}

#[derive(Debug, Clone, Copy)]
pub struct Near<const TRAITS: usize> {
    pub offset: [Vec4; 3],
    pub d2: Vec4,
    pub traits: [Vec4; TRAITS],
    pub index: [u32; LANES],
}

#[derive(Debug)]
pub struct Vicinity<const TRAITS: usize> {
    width: f32,
    side: usize,
    bins: usize,
    starts: Vec<u32>,
    order: Vec<u32>,
    places: [Vec<f32>; 3],
    traits: Vec<[f32; TRAITS]>,
}

impl<const TRAITS: usize> Default for Vicinity<TRAITS> {
    fn default() -> Self {
        Self {
            width: 0.0,
            side: 0,
            bins: 0,
            starts: Vec::new(),
            order: Vec::new(),
            places: Default::default(),
            traits: Vec::new(),
        }
    }
}

struct Batch {
    offset: [[f32; BATCH]; 3],
    d2: [f32; BATCH],
    slots: [u32; BATCH],
    filled: usize,
}

impl<const TRAITS: usize> Vicinity<TRAITS> {
    pub fn chart<T: Iterator<Item = (Vec3, [f32; TRAITS])>>(
        &mut self,
        width: f32,
        range: f32,
        count: usize,
        things: impl Fn() -> T,
    ) {
        self.width = width;
        self.side = (width / range).max(1.0) as usize;
        self.bins = self.side * BINS_PER_ROW;
        self.starts.clear();
        self.starts.resize(self.side.pow(2) * self.bins + 2, 0);
        for (position, _) in things() {
            let cell = self.cell(position);
            self.starts[cell + 2] += 1;
        }
        for cell in 2..self.starts.len() {
            self.starts[cell] += self.starts[cell - 1];
        }
        self.order.resize(count + 1, 0);
        self.traits.resize(count + 1, [0.0; TRAITS]);
        self.traits[count] = [0.0; TRAITS];
        for column in &mut self.places {
            column.resize(count + BLOCK, 0.0);
        }
        for (index, (position, traits)) in things().enumerate() {
            let cell = self.cell(position);
            let slot = self.starts[cell + 1] as usize;
            self.starts[cell + 1] += 1;
            self.order[slot] = index as u32;
            self.traits[slot] = traits;
            for (column, value) in self.places.iter_mut().zip(position.to_array()) {
                column[slot] = value;
            }
        }
    }

    #[inline(always)]
    pub fn feel(&self, center: Vec3, range: f32, sensor: &mut impl Sensor<TRAITS>) {
        let limit = range * range;
        let mut batch = Batch {
            offset: [[2.0 * range; BATCH]; 3],
            d2: [limit; BATCH],
            slots: [0; BATCH],
            filled: 0,
        };
        let (runs, count) = self.runs(center, range);
        for &(start, end) in &runs[..count] {
            let mut at = start as usize;
            let end = end as usize;
            while at < end {
                let x = self.apart(0, at, center.x, self.width);
                let y = self.apart(1, at, center.y, 0.0);
                let z = self.apart(2, at, center.z, self.width);
                let mut d2 = [0.0; BLOCK];
                for i in 0..BLOCK {
                    d2[i] = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
                }
                let mut near = 0_u32;
                for (i, &d2) in d2.iter().enumerate() {
                    near |= u32::from((d2 < limit) & (d2 > 0.0)) << i;
                }
                near &= u32::MAX >> (32 - (end - at).min(BLOCK));
                while near != 0 {
                    let i = near.trailing_zeros() as usize % BLOCK;
                    near &= near - 1;
                    let to = batch.filled % BATCH;
                    batch.offset[0][to] = x[i];
                    batch.offset[1][to] = y[i];
                    batch.offset[2][to] = z[i];
                    batch.d2[to] = d2[i];
                    batch.slots[to] = (at + i) as u32;
                    batch.filled += 1;
                    if batch.filled == BATCH {
                        self.deliver(&mut batch, limit, sensor);
                    }
                }
                at += BLOCK;
            }
        }
        self.deliver(&mut batch, limit, sensor);
    }

    #[inline(always)]
    fn apart(&self, axis: usize, at: usize, center: f32, lap: f32) -> [f32; BLOCK] {
        let places: &[f32; BLOCK] = self.places[axis][at..at + BLOCK].try_into().unwrap();
        let half = self.width * 0.5;
        let mut offsets = [0.0; BLOCK];
        for i in 0..BLOCK {
            let apart = places[i] - center;
            let over = if apart > half { lap } else { 0.0 };
            let under = if apart < -half { lap } else { 0.0 };
            offsets[i] = apart - over + under;
        }
        offsets
    }

    #[inline(always)]
    fn deliver(&self, batch: &mut Batch, limit: f32, sensor: &mut impl Sensor<TRAITS>) {
        let nobody = self.traits.len() - 1;
        let filled = batch.filled.next_multiple_of(LANES);
        for lane in batch.filled..filled {
            batch.d2[lane] = limit;
            batch.slots[lane] = nobody as u32;
        }
        let mut at = 0;
        while at < filled {
            let mut near = Near {
                offset: [Vec4::ZERO; 3],
                d2: Vec4::from_slice(&batch.d2[at..at + LANES]),
                traits: [Vec4::ZERO; TRAITS],
                index: [0; LANES],
            };
            for axis in 0..3 {
                near.offset[axis] = Vec4::from_slice(&batch.offset[axis][at..at + LANES]);
            }
            let slot = |lane: usize| batch.slots[at + lane] as usize;
            let (a, b, c, d) = (
                &self.traits[slot(0)],
                &self.traits[slot(1)],
                &self.traits[slot(2)],
                &self.traits[slot(3)],
            );
            for t in 0..TRAITS {
                near.traits[t] = Vec4::new(a[t], b[t], c[t], d[t]);
            }
            for lane in 0..LANES {
                near.index[lane] = self.order[slot(lane)];
            }
            sensor.feel(near);
            at += LANES;
        }
        batch.filled = 0;
    }

    #[inline(always)]
    fn runs(&self, center: Vec3, range: f32) -> ([(u32, u32); 18], usize) {
        let (side, bins) = (self.side as i32, self.bins as i32);
        let (rows_per_unit, bins_per_unit) =
            (self.side as f32 / self.width, self.bins as f32 / self.width);
        let first = ((center.x - range) * bins_per_unit + bins as f32) as i32 - bins;
        let last = ((center.x + range) * bins_per_unit) as i32;
        let spans = if last - first + 1 >= bins {
            [(0, bins), (0, 0)]
        } else if first < 0 {
            [(first + bins, bins), (0, last + 1)]
        } else if last >= bins {
            [(first, bins), (0, last + 1 - bins)]
        } else {
            [(first, last + 1), (0, 0)]
        };
        let y = ((center.y * rows_per_unit) as i32).min(side - 1);
        let z = ((center.z * rows_per_unit) as i32).min(side - 1);
        let (bottom, top) = ((y - 1).max(0), (y + 1).min(side - 1));
        let (back, front) = if side < 3 {
            (0, side - 1)
        } else {
            (z - 1, z + 1)
        };
        let (mut runs, mut count) = ([(0, 0); 18], 0);
        for z in back..=front {
            let layer = if z < 0 {
                z + side
            } else if z >= side {
                z - side
            } else {
                z
            };
            for y in bottom..=top {
                let row = (layer * side + y) * bins;
                for (first, end) in spans {
                    let start = self.starts[(row + first) as usize];
                    let end = self.starts[(row + end) as usize];
                    runs[count] = (start, end);
                    count += usize::from(start < end);
                }
            }
        }
        (runs, count)
    }

    fn cell(&self, position: Vec3) -> usize {
        let part = |along: f32, parts: usize| {
            ((along * (parts as f32 / self.width)) as usize).min(parts - 1)
        };
        let row = part(position.z, self.side) * self.side + part(position.y, self.side);
        row * self.bins + part(position.x, self.bins)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Trace {
    pub total: f32,
    pub strongest: f32,
    pub source: Vec3,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Tracer {
    total: Vec4,
    strongest: Vec4,
    source: [Vec4; 3],
}

impl Tracer {
    #[inline(always)]
    pub fn add(&mut self, strength: Vec4, offset: [Vec4; 3]) {
        let stronger = strength.cmpgt(self.strongest);
        self.total += strength;
        self.strongest = self.strongest.max(strength);
        for (source, offset) in self.source.iter_mut().zip(offset) {
            *source = Vec4::select(stronger, offset, *source);
        }
    }

    pub fn trace(&self) -> Trace {
        let at = self.strongest.max_position();
        Trace {
            total: self.total.element_sum(),
            strongest: self.strongest[at],
            source: Vec3::from_array(self.source.map(|axis| axis[at])),
        }
    }
}
