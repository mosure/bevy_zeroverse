//! Fit a small collision proxy to the actual clothes for this lowering clip.
//! Thigh points are carried by the same femur rotation as the trouser mesh.
use super::*;

const RINGS: usize = 4;
const QUADRANTS: usize = 4;
const COLUMNS: usize = 7;
const ROWS: usize = 5;

/// A patch contains actual surface vertices relative to the hip. Its bounds
/// cheaply rule out whole regions before testing the individual points.
struct ThighPatch {
    center: Vec3,
    half_extent: Vec3,
    points: Vec<Vec3>,
}

impl ThighPatch {
    fn new(mut points: Vec<Vec3>) -> Option<Self> {
        let &first = points.first()?;
        points.sort_unstable_by_key(|p| p.to_array().map(f32::to_bits));
        points.dedup();
        let (min, max) = points
            .iter()
            .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        Some(Self {
            center: 0.5 * (min + max),
            half_extent: 0.5 * (max - min),
            points,
        })
    }
}

struct Thigh {
    patches: Vec<ThighPatch>,
    radius: f32,
}

struct Ribs {
    /// Front and back of the clothed torso at each chest-local XY cell.
    depth: [(f32, f32); COLUMNS * ROWS],
    cells_per_metre: Vec2,
    bounds: (Vec3, Vec3),
}

impl Ribs {
    fn fit(body: &HumanAssembly, j: &[Vec3; 21], chest: Quat) -> Self {
        let width = j[5].distance(j[9]);
        let height = j[2].distance(j[0]);
        let local = chest.inverse();
        let (bottom, top) = (0.425 * height, 0.98 * height);
        let half_width = 0.385 * width;
        let margin = 0.006;
        let left = -half_width - margin;
        let base = bottom - margin;
        let cells_per_metre = Vec2::new(
            COLUMNS as f32 / (-2. * left),
            ROWS as f32 / (top + margin - base),
        );
        let padding = cells_per_metre * margin;
        let last = UVec2::new(COLUMNS as u32 - 1, ROWS as u32 - 1);
        let mut depth = [(f32::INFINITY, f32::NEG_INFINITY); COLUMNS * ROWS];
        for surface in [HumanSurface::Shirt, HumanSurface::Top, HumanSurface::Skin] {
            let Some(part) = body.parts.get(&surface) else {
                continue;
            };
            let bindings = body
                .activity_skin
                .as_ref()
                .map(|skin| (&skin.parts[&surface], &skin.palette));
            for (v_index, &v) in part.positions.iter().enumerate().step_by(3) {
                let p = local * (Vec3::from(v) - j[0]);
                if p.x.abs() > -left
                    || !(base..=top + margin).contains(&p.y)
                    || p.z.abs() > 0.75 * width
                {
                    continue;
                }
                if bindings.is_some_and(|(indices, palette)| {
                    palette[indices[v_index] as usize].bones[0] > 3
                }) {
                    continue;
                }
                let xy = (p.xy() - Vec2::new(left, base)) * cells_per_metre;
                // Tissue and cloth near a cell edge contribute to both neighbours.
                let low = (xy - padding).max(Vec2::ZERO).as_uvec2().min(last);
                let high = (xy + padding).as_uvec2().min(last);
                for row in low.y..=high.y {
                    for col in low.x..=high.x {
                        let (front, back) = &mut depth[row as usize * COLUMNS + col as usize];
                        *front = front.min(p.z);
                        *back = back.max(p.z);
                    }
                }
            }
        }
        let mut bounds = (
            Vec3::new(left, base, f32::INFINITY),
            Vec3::new(-left, top + margin, f32::NEG_INFINITY),
        );
        for (front, back) in &mut depth {
            if *back - *front < 0.15 * width {
                *front = front.min(-0.42 * width);
                *back = back.max(0.35 * width);
            }
            *front -= margin;
            *back += margin;
            bounds.0.z = bounds.0.z.min(*front);
            bounds.1.z = bounds.1.z.max(*back);
        }
        Self {
            depth,
            bounds,
            cells_per_metre,
        }
    }

    fn contains(&self, p: Vec3) -> bool {
        if p.cmplt(self.bounds.0).any() || p.cmpgt(self.bounds.1).any() {
            return false;
        }
        let xy = (p.xy() - self.bounds.0.xy()) * self.cells_per_metre;
        let cell = (xy.y as usize).min(ROWS - 1) * COLUMNS + (xy.x as usize).min(COLUMNS - 1);
        let (front, back) = self.depth[cell];
        (front..=back).contains(&p.z)
    }
}

impl Thigh {
    fn fit(body: &HumanAssembly, j: &[Vec3; 21], i: usize, bare_thigh: bool) -> Self {
        let k = 13 + 4 * i;
        let axis = j[k + 1] - j[k];
        let len = axis.length();
        let along = axis / len;
        let right = (j[9] - j[5])
            .reject_from_normalized(along)
            .normalize_or(Vec3::X);
        let front = along.cross(right);
        let mut max_radius_sq = (0.18 * len).powi(2);
        let mut patches: [[Vec<Vec3>; QUADRANTS]; RINGS] = Default::default();
        // A thigh can be clothed above the hem and bare below it. Use the
        // vertices on both sides, including the mixed material edges.
        for surface in [HumanSurface::Trousers, HumanSurface::Skin] {
            if surface == HumanSurface::Skin && !bare_thigh {
                continue;
            }
            let Some(part) = body.parts.get(&surface) else {
                continue;
            };
            let bindings = body
                .activity_skin
                .as_ref()
                .map(|skin| (&skin.parts[&surface], &skin.palette));
            for (v_index, &v) in part.positions.iter().enumerate() {
                let delta = Vec3::from(v) - j[k];
                let t = delta.dot(along) / len;
                if !(0.29..1.0).contains(&t) {
                    continue;
                }
                let radial = delta - t * axis;
                if bindings.map_or_else(
                    || radial.length_squared() > (0.32 * len).powi(2),
                    |(indices, palette)| {
                        let primary = usize::from(palette[indices[v_index] as usize].bones[0]);
                        primary != k && primary != k + 1
                    },
                ) {
                    continue;
                }
                max_radius_sq = max_radius_sq.max(radial.length_squared());
                let ring = (((t - 0.29) * (RINGS as f32 / 0.71)) as usize).min(RINGS - 1);
                let quadrant =
                    usize::from(radial.dot(right) >= 0.) + 2 * usize::from(radial.dot(front) >= 0.);
                patches[ring][quadrant].push(delta);
            }
        }
        for (r, quadrants) in patches.iter_mut().enumerate() {
            let center = (0.29 + (r as f32 + 0.5) * (0.71 / RINGS as f32)) * axis;
            // Retain a bounded anatomical envelope on rigs without a surface.
            if quadrants.iter().all(Vec::is_empty) {
                for s in 0..8 {
                    let (sin, cos) = (s as f32 * TAU / 8.).sin_cos();
                    quadrants[0].push(center + (right * cos + front * sin) * (0.18 * len));
                }
            }
            quadrants[0].push(center);
        }
        Thigh {
            patches: patches
                .into_iter()
                .flatten()
                .filter_map(ThighPatch::new)
                .collect(),
            radius: max_radius_sq.sqrt(),
        }
    }
}

pub(super) struct Clearance {
    ribs: Ribs,
    thighs: [Thigh; 2],
}

impl Clearance {
    pub(super) fn fit(
        body: &HumanAssembly,
        j: &[Vec3; 21],
        chest: Quat,
        person: &IndoorHuman,
    ) -> Self {
        let bare_thigh = !body.parts.contains_key(&HumanSurface::Trousers)
            || person
                .appearance
                .as_ref()
                .is_some_and(|a| a.garment.trouser_coverage < 0.);
        Self {
            ribs: Ribs::fit(body, j, chest),
            thighs: std::array::from_fn(|i| Thigh::fit(body, j, i, bare_thigh)),
        }
    }

    pub(super) fn clears(&self, i: usize, hip: Vec3, knee: Vec3, femur: Quat) -> bool {
        let thigh = &self.thighs[i];
        let r = Vec3::splat(thigh.radius);
        if (hip.max(knee) + r).cmplt(self.ribs.bounds.0).any()
            || (hip.min(knee) - r).cmpgt(self.ribs.bounds.1).any()
        {
            return true;
        }
        let femur = Mat3::from_quat(femur);
        let extent_rotation =
            Mat3::from_cols(femur.x_axis.abs(), femur.y_axis.abs(), femur.z_axis.abs());
        thigh.patches.iter().all(|patch| {
            let center = hip + femur * patch.center;
            let span = extent_rotation * patch.half_extent;
            if (center + span).cmplt(self.ribs.bounds.0).any()
                || (center - span).cmpgt(self.ribs.bounds.1).any()
            {
                return true;
            }
            patch
                .points
                .iter()
                .all(|&delta| !self.ribs.contains(hip + femur * delta))
        })
    }
}
