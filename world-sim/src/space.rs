//! Periodic Euclidean geometry. Buckets are a transient broad phase only.
//! They neither define positions nor limit the number of bodies in a region.
use types::{
    organism_visual, FoodId, FoodState, OrganismId, OrganismState, TerrainBody, TerrainType, Vec3,
    VisualProperties, FOOD_RADIUS, INTERACTION_REACH, ORGANISM_RADIUS,
};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum Kind {
    Mountain(usize),
    Organism(OrganismId),
    Food(FoodId),
    Spikes(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Body {
    pub kind: Kind,
    pub position: Vec3,
    pub radius: f32,
    pub visual: VisualProperties,
}

impl Body {
    pub fn organism(o: &OrganismState) -> Self {
        Self {
            kind: Kind::Organism(o.id),
            position: o.position,
            radius: ORGANISM_RADIUS,
            visual: organism_visual(o.genome.lifecycle.body_color),
        }
    }

    pub fn food(f: &FoodState) -> Self {
        Self {
            kind: Kind::Food(f.id),
            position: f.position,
            radius: FOOD_RADIUS,
            visual: f.visual,
        }
    }

    pub fn terrain(index: usize, terrain: &TerrainBody) -> Self {
        Self {
            kind: match terrain.terrain_type {
                TerrainType::Spikes => Kind::Spikes(index),
                TerrainType::Mountain => Kind::Mountain(index),
            },
            position: terrain.position,
            radius: terrain.radius,
            visual: terrain.visual,
        }
    }

    pub fn solid(self) -> bool {
        !matches!(self.kind, Kind::Spikes(_))
    }
}

#[inline]
pub(crate) fn wrap(p: Vec3, width: f32) -> Vec3 {
    // A tiny negative remainder can round up to exactly the period.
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

/// Shortest displacement between two canonical points. Exactly antipodal
/// components retain their signs so delta(b,a) == -delta(a,b).
#[inline]
pub(crate) fn delta(from: Vec3, to: Vec3, width: f32) -> Vec3 {
    let d = to - from;
    let half = Vec3::splat(width * 0.5);
    let period = Vec3::splat(width);
    Vec3::select(
        d.cmpgt(half),
        d - period,
        Vec3::select(d.cmplt(-half), d + period, d),
    )
}

/// Minimum distance over a whole movement, including two bodies travelling
/// at once. The nearest periodic copy may change mid-sweep in small worlds.
/// Relative travel is at most two strides, no longer than one period.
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
    // Each crossed axis has two possible images, one on each side of
    // the seam. A single midpoint image can miss diagonal crossings.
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

#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Space {
    pub width: f32,
    pub vision_cos_sq: f32,
    pub peripheral_axis: (f32, f32),
    interaction_cos_sq: f32,
    side: i32,
    scale: f32,
    pub max_radius: f32,
    buckets: Vec<Vec<Body>>,
    pub len: usize,
}

impl Space {
    pub fn new(config: &types::WorldConfig) -> Self {
        let width = config.world_width;
        let outer = config.vision_fov_deg * 0.5;
        let middle = (types::FOVEA_HALF_ANGLE_DEG + outer) * 0.5;
        let side = (width / 3).clamp(1, 96) as i32;
        Self {
            width: width as f32,
            vision_cos_sq: outer.to_radians().cos().powi(2),
            peripheral_axis: middle.to_radians().sin_cos(),
            interaction_cos_sq: (config.interaction_fov_deg * 0.5)
                .to_radians()
                .cos()
                .powi(2),
            side,
            scale: side as f32 / width as f32,
            max_radius: ORGANISM_RADIUS,
            buckets: vec![Vec::new(); (side as usize).pow(3)],
            len: 0,
        }
    }

    #[inline]
    fn index(&self, position: Vec3) -> usize {
        let scaled = position * self.scale;
        let n = self.side as usize;
        let axis = |v: f32| (v as usize).min(n - 1);
        (axis(scaled.z) * n + axis(scaled.y)) * n + axis(scaled.x)
    }

    pub fn insert(&mut self, body: Body) {
        let idx = self.index(body.position);
        let bucket = &mut self.buckets[idx];
        // Stable traversal, even after arbitrary relocations or a reload.
        let slot = bucket.partition_point(|b| b.kind < body.kind);
        debug_assert!(bucket.get(slot).is_none_or(|b| b.kind != body.kind));
        bucket.insert(slot, body);
        self.max_radius = self.max_radius.max(body.radius);
        self.len += 1;
    }

    pub fn remove(&mut self, position: Vec3, kind: Kind) -> Body {
        let idx = self.index(position);
        let bucket = &mut self.buckets[idx];
        let slot = bucket
            .binary_search_by_key(&kind, |b| b.kind)
            .expect("missing spatial body");
        self.len -= 1;
        bucket.remove(slot)
    }

    /// For a query strictly smaller than the period, an unwrapped bucket
    /// range tells us the periodic displacement of *all* its bodies. Visit
    /// the parts of the range outside the canonical box without per-body
    /// remainder or minimum-image operations. Distances are in bucket units.
    #[inline]
    fn axis(&self, origin: f32, distance: f32) -> impl Iterator<Item = (i32, f32, f32)> + Clone {
        let lo = ((origin - distance) * self.scale).floor() as i32;
        let hi = ((origin + distance) * self.scale).floor() as i32;
        let n = self.side;
        let width = self.width;
        let center = origin * self.scale;
        (lo..=hi).map(move |i| {
            let (index, shift) = if i < 0 {
                (i + n, -width)
            } else if i >= n {
                (i - n, width)
            } else {
                (i, 0.0)
            };
            // A conservative lower bound to the closest center. Allow for
            // rounding near bucket boundaries, including wrapped ones.
            let gap = ((i as f32 + 0.5 - center).abs() - 0.500_1).max(0.0);
            (index, shift, gap * gap)
        })
    }

    /// Visit each center inside the periodic sphere exactly once. Buckets
    /// only reject distant candidates. All hits use exact world coordinates.
    #[inline]
    pub fn any_near(
        &self,
        center: Vec3,
        distance: f32,
        mut matches: impl FnMut(&Body, Vec3, f32) -> bool,
    ) -> bool {
        let radius2 = distance * distance;
        let n = self.side;
        let scaled = distance * self.scale;
        if scaled * 2.0 + 1.0 >= n as f32 {
            // The query can reach both copies of a bucket in small worlds.
            // Enumerate its contents once and choose the nearest image per body.
            for body in self.buckets.iter().flatten() {
                let offset = delta(center, body.position, self.width);
                let d2 = offset.length_squared();
                if d2 <= radius2 && matches(body, offset, d2) {
                    return true;
                }
            }
            return false;
        }
        let limit = scaled * scaled;
        let xs = self.axis(center.x, distance);
        let ys = self.axis(center.y, distance);
        for (z, dz, z2) in self.axis(center.z, distance) {
            for (y, dy, y2) in ys.clone() {
                let row = (z * n + y) * n;
                let yz2 = z2 + y2;
                if yz2 > limit {
                    continue;
                }
                for (x, dx, x2) in xs.clone() {
                    if yz2 + x2 > limit {
                        continue;
                    }
                    let shift = Vec3::new(dx, dy, dz);
                    for body in &self.buckets[(row + x) as usize] {
                        let offset = (body.position - center) + shift;
                        let d2 = offset.length_squared();
                        if d2 <= radius2 && matches(body, offset, d2) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    pub fn blocked(&self, position: Vec3, radius: f32) -> bool {
        self.any_near(position, radius + self.max_radius, |body, _, d2| {
            body.solid() && d2 < (radius + body.radius).powi(2)
        })
    }

    pub fn wall_at(&self, position: Vec3, radius: f32) -> bool {
        self.any_near(position, radius + self.max_radius, |body, _, d2| {
            matches!(body.kind, Kind::Mountain(_)) && d2 < (radius + body.radius).powi(2)
        })
    }

    pub fn crosses_spikes(&self, position: Vec3, travel: Vec3) -> bool {
        self.any_near(
            position,
            travel.length() + self.max_radius,
            |body, offset, _| {
                matches!(body.kind, Kind::Spikes(_))
                    && swept_distance_squared(offset, travel, self.width)
                        <= body.radius * body.radius
            },
        )
    }

    pub fn crosses_rock(&self, origin: Vec3, travel: Vec3, radius: f32) -> bool {
        self.any_near(
            origin,
            travel.length() + radius + self.max_radius,
            |body, offset, _| {
                matches!(body.kind, Kind::Mountain(_))
                    && swept_distance_squared(offset, travel, self.width)
                        < (body.radius + radius).powi(2)
            },
        )
    }

    /// First reachable body in a forward grasp cone. Look up after movement,
    /// so a target can escape. An intervening rock always blocks the strike.
    pub fn target_ahead(&self, organism: &OrganismState) -> Option<Kind> {
        let origin = organism.position;
        let forward = organism.facing.forward();
        let mut best: Option<(f32, Kind, Vec3)> = None;
        self.any_near(origin, INTERACTION_REACH, |b, d, d2| {
            if !b.solid() || b.kind == Kind::Organism(organism.id) {
                return false;
            }
            let along = forward.dot(d);
            if along > 0.0
                && along * along >= self.interaction_cos_sq * d2
                && best.is_none_or(|(dist, kind, _)| (d2, b.kind) < (dist, kind))
            {
                best = Some((d2, b.kind, d));
            }
            false
        });
        let (_, kind, travel) = best?;
        let blocked = self.crosses_rock(origin, travel, 0.0);
        (!blocked).then_some(kind)
    }
}
