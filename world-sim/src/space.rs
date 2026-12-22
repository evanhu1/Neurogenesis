use types::{
    FoodId, FoodState, OrganismId, OrganismState, RgbColor, Vec3, FOOD_RADIUS, INTERACTION_REACH,
    ORGANISM_RADIUS,
};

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
pub(crate) use vectorized;

pub(crate) const MAX_BODY_RADIUS: f32 = ORGANISM_RADIUS.max(FOOD_RADIUS);

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum Kind {
    Organism(OrganismId),
    Food(FoodId),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Body {
    pub kind: Kind,
    pub position: Vec3,
    pub radius: f32,
    pub color: RgbColor,
}

impl Body {
    pub fn organism(o: &OrganismState) -> Self {
        Self {
            kind: Kind::Organism(o.id),
            position: o.position,
            radius: ORGANISM_RADIUS,
            color: o.genome.lifecycle.body_color,
        }
    }

    pub fn food(f: &FoodState) -> Self {
        Self {
            kind: Kind::Food(f.id),
            position: f.position,
            radius: FOOD_RADIUS,
            color: f.color,
        }
    }
}

#[inline]
pub(crate) fn wrap(p: Vec3, width: f32) -> Vec3 {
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

#[inline]
pub(crate) fn swept_distance_squared(offset: Vec3, travel: Vec3, width: f32) -> f32 {
    let d2 = travel.length_squared();
    if d2 == 0.0 {
        return offset.length_squared();
    }
    let closest = |image: Vec3| {
        let t = (image.dot(travel) / d2).clamp(0.0, 1.0);
        (image - t * travel).length_squared()
    };
    let mut best = closest(offset);
    let end = offset - travel;
    if end.abs().max_element() <= width * 0.5 {
        return best;
    }
    let shifts = |v: f32| {
        [0.0, -width.copysign(v)]
            .into_iter()
            .take(if v.abs() > width * 0.5 { 2 } else { 1 })
    };
    for x in shifts(end.x) {
        for y in shifts(end.y) {
            for z in shifts(end.z) {
                best = best.min(closest(offset + Vec3::new(x, y, z)));
            }
        }
    }
    best
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Traits {
    pub kind: Kind,
    pub radius: f32,
}

#[derive(Debug, Default, Clone, Copy)]
struct Look {
    color: [f32; 3],
    food: bool,
}

const LANES: usize = 8;
type Lanes = [f32; LANES];

#[derive(Debug, Default, Clone)]
pub(crate) struct Space {
    pub width: f32,
    interaction_cos_sq: f32,
    side: i32,
    scale: f32,
    stride: usize,
    starts: Vec<u32>,
    positions: [Vec<f32>; 3],
    looks: Vec<Look>,
    traits: Vec<Traits>,
    pub len: usize,
}

impl PartialEq for Space {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.interaction_cos_sq == other.interaction_cos_sq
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

#[derive(Debug, Default)]
pub(crate) struct Nearby {
    lanes: [Vec<f32>; 3],
    slots: Vec<u32>,
    hits: Vec<u32>,
    pub count: usize,
    pub offsets: [Vec<f32>; 3],
    pub distances: Vec<f32>,
    pub colors: [Vec<f32>; 3],
    pub food: bool,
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
    pub fn new(config: &types::WorldConfig) -> Self {
        let width = config.world_width;
        let side = (width / 3).clamp(1, 96) as i32;
        Self {
            width: width as f32,
            interaction_cos_sq: config
                .interaction_half_angle_deg()
                .to_radians()
                .cos()
                .powi(2),
            side,
            scale: side as f32 / width as f32,
            stride: 0,
            starts: vec![0; (side as usize).pow(2) * (side as usize + 1)],
            positions: Default::default(),
            looks: Vec::new(),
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
            kind: Kind::Food(FoodId(0)),
            radius: 0.0,
        };
        let mut space = Self {
            stride,
            starts: self.starts.clone(),
            positions: std::array::from_fn(|_| vec![0.0; rows * stride]),
            looks: vec![Look::default(); rows * stride],
            traits: vec![empty; rows * stride],
            ..*self
        };
        for row in 0..rows {
            let (from, to) = (row * self.stride, row * stride);
            let filled = self.filled(row);
            space.traits[to..to + filled].copy_from_slice(&self.traits[from..from + filled]);
            space.looks[to..to + filled].copy_from_slice(&self.looks[from..from + filled]);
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
        let [r, g, b] = self.looks[slot].color;
        let Traits { kind, radius } = self.traits[slot];
        Body {
            kind,
            position: Vec3::from_array(self.positions.each_ref().map(|axis| axis[slot])),
            radius,
            color: RgbColor { r, g, b },
        }
    }

    fn bodies(&self) -> impl Iterator<Item = Body> + '_ {
        (0..(self.side as usize).pow(2)).flat_map(move |row| {
            let start = row * self.stride;
            (start..start + self.filled(row)).map(|slot| self.body(slot))
        })
    }

    fn find(&self, row: usize, x: usize, kind: Kind) -> Result<usize, usize> {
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

    pub fn insert(&mut self, body: Body) {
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
        self.looks.copy_within(slot..end, slot + 1);
        self.looks[slot] = Look {
            color: [body.color.r, body.color.g, body.color.b],
            food: matches!(body.kind, Kind::Food(_)),
        };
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

    pub fn remove(&mut self, position: Vec3, kind: Kind) -> Body {
        let (row, x) = self.cell(position);
        let end = row * self.stride + self.filled(row);
        let slot = self.find(row, x, kind).expect("missing spatial body");
        let body = self.body(slot);
        for axis in &mut self.positions {
            axis.copy_within(slot + 1..end, slot);
        }
        self.looks.copy_within(slot + 1..end, slot);
        self.traits.copy_within(slot + 1..end, slot);
        for start in self.later_starts(row, x) {
            *start -= 1;
        }
        self.len -= 1;
        body
    }

    pub fn relocate(&mut self, from: Vec3, to: Vec3, kind: Kind) {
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
    pub fn any_near(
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

    pub fn gather(&self, center: Vec3, distance: f32, exclude: Kind, nearby: &mut Nearby) {
        gather(self, center, distance, exclude, nearby);
    }

    pub fn blocked(&self, position: Vec3, radius: f32) -> bool {
        blocked(self, position, radius)
    }

    pub fn target_ahead(&self, organism: &OrganismState) -> Option<Kind> {
        target_ahead(self, organism)
    }
}

vectorized! {
    fn gather(space: &Space, center: Vec3, distance: f32, exclude: Kind, nearby: &mut Nearby) {
        let radius2 = distance * distance;
        let Nearby { lanes: scratch, slots, hits, count, offsets: out, distances, colors, food } =
            nearby;
        let capacity = space.len + LANES;
        if hits.len() < capacity {
            hits.resize(capacity, 0);
            slots.resize(capacity, 0);
            distances.resize(capacity, 0.0);
            for column in scratch.iter_mut().chain(out.iter_mut()).chain(colors.iter_mut()) {
                column.resize(capacity, 0.0);
            }
        }

        let spans = space.spans(center, distance);
        let whole = spans.whole;
        let positions = space.positions.each_ref().map(Vec::as_slice);
        let center = center.to_array();
        let mut filled = 0;
        for Span { start, end, shift } in spans {
            let (mut from, mut to) = (start, filled);
            filled += end - start;
            while from < end {
                for axis in 0..3 {
                    let positions = lanes(positions[axis], from);
                    let moved = if whole {
                        wrapped_offsets(positions, center[axis], space.width)
                    } else {
                        offsets(positions, center[axis], shift[axis])
                    };
                    scratch[axis][to..to + LANES].copy_from_slice(&moved);
                }
                let slots: &mut [u32; LANES] = (&mut slots[to..to + LANES]).try_into().unwrap();
                for (i, slot) in slots.iter_mut().enumerate() {
                    *slot = (from + i) as u32;
                }
                from += LANES;
                to += LANES;
            }
        }

        let [x, y, z] = scratch.each_ref().map(|column| &column[..filled]);
        let slots = &slots[..filled];
        let d2 = &mut distances[..filled];
        for i in 0..filled {
            d2[i] = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        }
        let mut found = 0;
        for (i, &d2) in d2.iter().enumerate() {
            hits[found] = i as u32;
            found += usize::from(d2 <= radius2);
        }
        let own = hits[..found].iter().position(|&i| {
            d2[i as usize] == 0.0 && space.traits[slots[i as usize] as usize].kind == exclude
        });
        if let Some(own) = own {
            hits.copy_within(own + 1..found, own);
            found -= 1;
        }
        *count = found;
        let hits = &hits[..found];
        for (from, to) in [x, y, z].into_iter().zip(out) {
            for (to, &i) in to.iter_mut().zip(hits) {
                *to = from[i as usize];
            }
        }
        for (i, &hit) in hits.iter().enumerate() {
            distances[i] = distances[hit as usize];
        }
        for distance in &mut distances[..found] {
            *distance = distance.sqrt();
        }
        *food = false;
        let [reds, greens, blues] = colors.each_mut().map(|column| &mut column[..found]);
        for (i, &hit) in hits.iter().enumerate() {
            let look = &space.looks[slots[hit as usize] as usize];
            [reds[i], greens[i], blues[i]] = look.color;
            *food |= look.food;
        }
    }
}

vectorized! {
    fn blocked(space: &Space, position: Vec3, radius: f32) -> bool {
        space.any_near(position, radius + MAX_BODY_RADIUS, |body, _, d2| {
            d2 < (radius + body.radius).powi(2)
        })
    }
}

vectorized! {
    fn target_ahead(space: &Space, organism: &OrganismState) -> Option<Kind> {
        let forward = organism.facing.forward();
        let mut best: Option<(f32, Kind)> = None;
        space.any_near(organism.position, INTERACTION_REACH, |b, d, d2| {
            if b.kind == Kind::Organism(organism.id) {
                return false;
            }
            let along = forward.dot(d);
            if along > 0.0
                && along * along >= space.interaction_cos_sq * d2
                && best.is_none_or(|hit| (d2, b.kind) < hit)
            {
                best = Some((d2, b.kind));
            }
            false
        });
        best.map(|(_, kind)| kind)
    }
}
