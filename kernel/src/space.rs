use crate::{EntityId, Item, ItemId, Organism, OrganismId, Vec3, ITEM_RADIUS, ORGANISM_RADIUS};

#[macro_export]
macro_rules! vectorized {
    ($vis:vis fn $name:ident($($arg:ident: $type:ty),* $(,)?) $(-> $output:ty)? $body:block) => {
        $vis fn $name($($arg: $type),*) $(-> $output)? {
            #[inline(always)]
            fn portable($($arg: $type),*) $(-> $output)? $body

            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $type),*) $(-> $output)? {
                    portable($($arg),*)
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    return unsafe { avx2($($arg),*) };
                }
            }
            portable($($arg),*)
        }
    };
}
const GLANCE: f32 = 0.25;
pub(crate) const MAX_BODY_RADIUS: f32 = ORGANISM_RADIUS.max(ITEM_RADIUS);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Body {
    pub kind: EntityId,
    pub position: Vec3,
    pub radius: f32,
}

impl Body {
    pub fn organism<G, L>(o: &Organism<G, L>) -> Self {
        Self {
            kind: EntityId::Organism(o.id),
            position: o.position,
            radius: ORGANISM_RADIUS,
        }
    }

    pub fn item<K>(item: &Item<K>) -> Self {
        Self {
            kind: EntityId::Item(item.id),
            position: item.position,
            radius: ITEM_RADIUS,
        }
    }
}

#[inline]
pub fn wrap(p: Vec3, width: f32) -> Vec3 {
    let component = |x: f32| {
        let v = x.rem_euclid(width);
        if v < width {
            v
        } else {
            0.0
        }
    };
    Vec3::new(component(p.x), component(p.y), component(p.z))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Traits {
    pub kind: EntityId,
    pub radius: f32,
}

const LANES: usize = 8;
type Lanes = [f32; LANES];

#[derive(Debug, Default, Clone)]
pub struct Space {
    pub width: f32,
    side: i32,
    scale: f32,
    stride: usize,
    starts: Vec<u32>,
    positions: [Vec<f32>; 3],
    traits: Vec<Traits>,
    pub(crate) len: usize,
}

impl PartialEq for Space {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.side == other.side
            && self.scale == other.scale
            && self.starts == other.starts
            && self.len == other.len
            && self.bodies().eq(other.bodies())
    }
}

struct Span {
    start: usize,
    end: usize,
    shift: [f32; 3],
}

struct Spans<'a> {
    space: &'a Space,
    whole: bool,
    limit: f32,
    middle: Vec3,
    y: i32,
    y_range: (i32, i32),
    z: i32,
    z_end: i32,
    row: usize,
    shift: [f32; 3],
    columns: [(usize, usize, f32); 2],
    column: usize,
    column_count: usize,
}

#[inline(always)]
fn gap_squared(cell: i32, middle: f32) -> f32 {
    let gap = ((cell as f32 + 0.5 - middle).abs() - 0.500_1).max(0.0);
    gap * gap
}

impl Iterator for Spans<'_> {
    type Item = Span;

    #[inline(always)]
    fn next(&mut self) -> Option<Span> {
        while self.column == self.column_count {
            self.y += 1;
            if self.y > self.y_range.1 {
                self.z += 1;
                self.y = self.y_range.0;
            }
            if self.z > self.z_end {
                return None;
            }
            let gap = gap_squared(self.z, self.middle.z) + gap_squared(self.y, self.middle.y);
            if gap > self.limit {
                continue;
            }
            let (y, dy) = self.space.wrap_cell(self.y);
            let (z, dz) = self.space.wrap_cell(self.z);
            self.row = (z * self.space.side + y) as usize;
            self.shift = [0.0, dy, dz];
            self.column = 0;
        }
        let (first, end, dx) = self.columns[self.column % 2];
        self.column += 1;
        let starts = self.row * (self.space.side as usize + 1);
        let base = self.row * self.space.stride;
        Some(Span {
            start: base + self.space.starts[starts + first] as usize,
            end: base + self.space.starts[starts + end] as usize,
            shift: [dx, self.shift[1], self.shift[2]],
        })
    }
}

#[inline(always)]
fn offsets(column: &Lanes, center: f32, shift: f32) -> Lanes {
    let mut offsets = [0.0; LANES];
    for i in 0..LANES {
        offsets[i] = (column[i] - center) + shift;
    }
    offsets
}

#[inline(always)]
fn wrapped_offsets(column: &Lanes, center: f32, width: f32) -> Lanes {
    let half = width * 0.5;
    let mut offsets = [0.0; LANES];
    for i in 0..LANES {
        let d = column[i] - center;
        offsets[i] = if d > half {
            d - width
        } else if d < -half {
            d + width
        } else {
            d
        };
    }
    offsets
}

#[inline(always)]
fn lanes(column: &[f32], start: usize) -> &Lanes {
    column[start..start + LANES].try_into().unwrap()
}

#[inline]
fn floor_to_i32(v: f32) -> i32 {
    let truncated = v as i32;
    truncated - i32::from(truncated as f32 > v)
}

impl Space {
    pub fn new(width: u32) -> Self {
        let side = (width / 3).clamp(1, 96) as i32;
        Self {
            width: width as f32,
            side,
            scale: side as f32 / width as f32,
            stride: 0,
            starts: vec![0; (side as usize).pow(2) * (side as usize + 1)],
            positions: Default::default(),
            traits: Vec::new(),
            len: 0,
        }
        .with_stride(4 * LANES)
    }

    #[inline]
    fn cell(&self, position: Vec3) -> (usize, usize) {
        let scaled = position * self.scale;
        let n = self.side as usize;
        let axis = |v: f32| (v as usize).min(n - 1);
        (axis(scaled.z) * n + axis(scaled.y), axis(scaled.x))
    }

    fn with_stride(&self, stride: usize) -> Self {
        let rows = (self.side as usize).pow(2);
        let empty = Traits {
            kind: EntityId::Item(ItemId(0)),
            radius: 0.0,
        };
        let mut space = Self {
            stride,
            starts: self.starts.clone(),
            positions: std::array::from_fn(|_| vec![0.0; rows * stride]),
            traits: vec![empty; rows * stride],
            ..*self
        };
        for row in 0..rows {
            let (from, to) = (row * self.stride, row * stride);
            let filled = self.filled(row);
            space.traits[to..to + filled].copy_from_slice(&self.traits[from..from + filled]);
            for (new, old) in space.positions.iter_mut().zip(&self.positions) {
                new[to..to + filled].copy_from_slice(&old[from..from + filled]);
            }
        }
        space
    }

    fn filled(&self, row: usize) -> usize {
        let cells = self.side as usize + 1;
        self.starts[row * cells + cells - 1] as usize
    }

    fn body(&self, slot: usize) -> Body {
        let Traits { kind, radius } = self.traits[slot];
        Body {
            kind,
            position: Vec3::from_array(self.positions.each_ref().map(|axis| axis[slot])),
            radius,
        }
    }

    fn bodies(&self) -> impl Iterator<Item = Body> + '_ {
        (0..(self.side as usize).pow(2)).flat_map(move |row| {
            let start = row * self.stride;
            (start..start + self.filled(row)).map(|slot| self.body(slot))
        })
    }

    fn find(&self, row: usize, x: usize, kind: EntityId) -> Result<usize, usize> {
        let starts = &self.starts[row * (self.side as usize + 1) + x..][..2];
        let base = row * self.stride;
        let (start, end) = (base + starts[0] as usize, base + starts[1] as usize);
        self.traits[start..end]
            .binary_search_by_key(&kind, |t| t.kind)
            .map(|i| start + i)
            .map_err(|i| start + i)
    }

    fn later_starts(&mut self, row: usize, x: usize) -> &mut [u32] {
        let cells = self.side as usize + 1;
        &mut self.starts[row * cells + x + 1..(row + 1) * cells]
    }

    pub(crate) fn insert(&mut self, body: Body) {
        let (row, x) = self.cell(body.position);
        if self.filled(row) + LANES >= self.stride {
            *self = self.with_stride(self.stride * 2);
        }
        let end = row * self.stride + self.filled(row);
        let slot = match self.find(row, x, body.kind) {
            Ok(slot) | Err(slot) => slot,
        };
        debug_assert!(self.find(row, x, body.kind).is_err());
        for (axis, value) in self.positions.iter_mut().zip(body.position.to_array()) {
            axis.copy_within(slot..end, slot + 1);
            axis[slot] = value;
        }
        self.traits.copy_within(slot..end, slot + 1);
        self.traits[slot] = Traits {
            kind: body.kind,
            radius: body.radius,
        };
        for start in self.later_starts(row, x) {
            *start += 1;
        }
        self.len += 1;
    }

    pub(crate) fn remove(&mut self, position: Vec3, kind: EntityId) -> Body {
        let (row, x) = self.cell(position);
        let end = row * self.stride + self.filled(row);
        let slot = self.find(row, x, kind).expect("missing spatial body");
        let body = self.body(slot);
        for axis in &mut self.positions {
            axis.copy_within(slot + 1..end, slot);
        }
        self.traits.copy_within(slot + 1..end, slot);
        for start in self.later_starts(row, x) {
            *start -= 1;
        }
        self.len -= 1;
        body
    }

    pub(crate) fn relocate(&mut self, from: Vec3, to: Vec3, kind: EntityId) {
        let (row, x) = self.cell(from);
        if (row, x) != self.cell(to) {
            let body = self.remove(from, kind);
            self.insert(Body {
                position: to,
                ..body
            });
            return;
        }
        let slot = self.find(row, x, kind).expect("missing spatial body");
        for (axis, value) in self.positions.iter_mut().zip(to.to_array()) {
            axis[slot] = value;
        }
    }

    #[inline]
    fn cells(&self, origin: f32, distance: f32) -> (i32, i32) {
        (
            floor_to_i32((origin - distance) * self.scale),
            floor_to_i32((origin + distance) * self.scale),
        )
    }

    #[inline(always)]
    fn wrap_cell(&self, cell: i32) -> (i32, f32) {
        if cell < 0 {
            (cell + self.side, -self.width)
        } else if cell >= self.side {
            (cell - self.side, self.width)
        } else {
            (cell, 0.0)
        }
    }

    fn spans(&self, center: Vec3, distance: f32) -> Spans<'_> {
        let n = self.side;
        let scaled = distance * self.scale;
        let whole = scaled * 2.0 + 1.0 >= n as f32;
        let mut limit = f32::INFINITY;
        let (mut y_range, mut z_range) = ((0, n - 1), (0, n - 1));
        let mut columns = [(0, n as usize, 0.0); 2];
        let mut column_count = 1;
        if !whole {
            limit = scaled * scaled;
            y_range = self.cells(center.y, distance);
            z_range = self.cells(center.z, distance);
            let (lo, hi) = self.cells(center.x, distance);
            let n = n as usize;
            if lo < 0 {
                columns = [
                    ((lo + self.side) as usize, n, -self.width),
                    (0, (hi + 1) as usize, 0.0),
                ];
                column_count = 2;
            } else if hi >= self.side {
                columns = [
                    (lo as usize, n, 0.0),
                    (0, (hi + 1) as usize - n, self.width),
                ];
                column_count = 2;
            } else {
                columns[0] = (lo as usize, (hi + 1) as usize, 0.0);
            }
        }
        Spans {
            space: self,
            whole,
            limit,
            middle: center * self.scale,
            y: y_range.0 - 1,
            y_range,
            z: z_range.0,
            z_end: z_range.1,
            row: 0,
            shift: [0.0; 3],
            columns,
            column: column_count,
            column_count,
        }
    }

    #[inline(always)]
    pub(crate) fn any_near(
        &self,
        center: Vec3,
        distance: f32,
        mut matches: impl FnMut(&Traits, Vec3, f32) -> bool,
    ) -> bool {
        let radius2 = distance * distance;
        let spans = self.spans(center, distance);
        let whole = spans.whole;
        let [xs, ys, zs] = self.positions.each_ref().map(Vec::as_slice);
        for Span {
            mut start,
            end,
            shift,
        } in spans
        {
            while start < end {
                let (xs, ys, zs) = (lanes(xs, start), lanes(ys, start), lanes(zs, start));
                let (x, y, z) = if whole {
                    (
                        wrapped_offsets(xs, center.x, self.width),
                        wrapped_offsets(ys, center.y, self.width),
                        wrapped_offsets(zs, center.z, self.width),
                    )
                } else {
                    (
                        offsets(xs, center.x, shift[0]),
                        offsets(ys, center.y, shift[1]),
                        offsets(zs, center.z, shift[2]),
                    )
                };
                let mut d2 = [0.0; LANES];
                for i in 0..LANES {
                    d2[i] = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
                }
                let mut hits = 0_u32;
                for (i, &d2) in d2.iter().enumerate() {
                    hits |= u32::from(d2 <= radius2) << i;
                }
                hits &= u32::MAX >> (32 - (end - start).min(LANES));
                while hits != 0 {
                    let i = hits.trailing_zeros() as usize % LANES;
                    hits &= hits - 1;
                    if matches(&self.traits[start + i], Vec3::new(x[i], y[i], z[i]), d2[i]) {
                        return true;
                    }
                }
                start += LANES;
            }
        }
        false
    }

    pub fn blocked(&self, position: Vec3, radius: f32) -> bool {
        blocked(self, position, radius, None)
    }

    pub(crate) fn stops(&self, id: OrganismId, to: Vec3) -> bool {
        blocked(self, to, ORGANISM_RADIUS, Some(EntityId::Organism(id)))
    }

    pub fn nearest_ahead<G, L>(&self, o: &Organism<G, L>, reach: f32) -> Option<EntityId> {
        nearest_ahead(self, o.position, o.id, o.facing.forward(), reach)
    }

    pub fn nearest_organism<G, L>(
        &self,
        o: &Organism<G, L>,
        reach: f32,
    ) -> Option<(OrganismId, Vec3)> {
        nearest_organism(self, o.position, o.id, reach)
    }

    #[inline(always)]
    fn nearest<T: Copy + PartialOrd>(
        &self,
        center: Vec3,
        reach: f32,
        suits: impl Fn(EntityId, Vec3) -> Option<T>,
    ) -> Option<(T, Vec3)> {
        let search = |reach| {
            let mut nearest = None;
            self.any_near(center, reach, |body, way, d2| {
                if let Some(found) = suits(body.kind, way) {
                    if nearest.is_none_or(|(least, one, _)| (d2, found) < (least, one)) {
                        nearest = Some((d2, found, way));
                    }
                }
                false
            });
            nearest
        };
        let (_, found, way) = search(reach * GLANCE).or_else(|| search(reach))?;
        Some((found, way))
    }
}

vectorized! {
    fn blocked(space: &Space, position: Vec3, radius: f32, except: Option<EntityId>) -> bool {
        space.any_near(position, radius + MAX_BODY_RADIUS, |body, _, d2| {
            Some(body.kind) != except && d2 < (radius + body.radius).powi(2)
        })
    }
}

vectorized! {
    fn nearest_ahead(
        space: &Space,
        position: Vec3,
        id: OrganismId,
        forward: Vec3,
        reach: f32,
    ) -> Option<EntityId> {
        let ahead = |kind, way: Vec3| {
            (kind != EntityId::Organism(id) && forward.dot(way) > 0.0).then_some(kind)
        };
        space.nearest(position, reach, ahead).map(|(kind, _)| kind)
    }
}

vectorized! {
    fn nearest_organism(
        space: &Space,
        position: Vec3,
        id: OrganismId,
        reach: f32,
    ) -> Option<(OrganismId, Vec3)> {
        space.nearest(position, reach, |kind, _| match kind {
            EntityId::Organism(other) if other != id => Some(other),
            _ => None,
        })
    }
}
