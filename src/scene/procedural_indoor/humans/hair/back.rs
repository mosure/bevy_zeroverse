//! Hair resting against the front and back of a fitted garment. Both
//! sides come from one projection in the torso's bind frame. Discard
//! the depth fields and the routing offsets after fitting the groom.
use super::super::{HumanAssembly, HumanSurface};
use super::*;
use std::sync::OnceLock;

const W: usize = 29;
const H: usize = 53;
const STEP: f32 = 0.016;

/// Additional relief above the fitted body, e.g. a folded blazer lapel.
/// Keep offsets into the three garment batches so we can use the final,
/// sewn surface without treating the whole bent arm as part of the chest.
pub(in super::super) struct RaisedPanels([usize; 3]);

impl RaisedPanels {
    const FABRIC: [HumanSurface; 3] = [HumanSurface::Top, HumanSurface::Shirt, HumanSurface::Seam];

    pub(in super::super) fn mark(h: &IndoorHuman, mesh: &HumanAssembly) -> Option<Self> {
        h.appearance.as_ref()?.hair_program.collar_drape.then(|| {
            Self(Self::FABRIC.map(|part| mesh.parts.get(&part).map_or(0, |g| g.indices.len())))
        })
    }

    pub(super) fn project(self, chest: &mut Drape, mesh: &HumanAssembly, frame: &HairFrame<'_>) {
        let local = frame.torso.inverse();
        for (part, start) in Self::FABRIC.into_iter().zip(self.0) {
            let Some(g) = mesh.parts.get(&part) else {
                continue;
            };
            for tri in g.indices[start..].as_chunks::<3>().0 {
                chest.support(tri.map(|i| local.transform_point3(g.positions[i as usize].into())));
            }
        }
    }
}

pub(super) struct Drape {
    lower: Vec2,
    z: [[f32; W]; H],
    sleeves: Sleeves,
}

impl Drape {
    pub(super) fn empty(frame: &HairFrame<'_>) -> Self {
        Self {
            lower: frame.head_origin.xy()
                - Vec2::new((W - 1) as f32 * STEP * 0.5, (H - 4) as f32 * STEP),
            z: [[f32::NEG_INFINITY; W]; H],
            sleeves: Sleeves::default(),
        }
    }

    fn torso(name: &str) -> bool {
        [
            "spine", "neck", "breast", "clavicle", "scapula", "pelvis", "root",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
    }

    pub(super) fn fit(
        frame: &HairFrame<'_>,
        garment: &[Vec3],
        faces: &[i64],
        dominant: &[usize],
        labels: &[String],
        mut front: Option<&mut Self>,
    ) -> Self {
        // All fitted Anny bodies share this topology, including the neck and
        // shoulder girdle. Ignore arms crossing the chest and nearby chairs.
        static TOPOLOGY: OnceLock<super::super::face::projection::Topology> = OnceLock::new();
        let topology = TOPOLOGY.get_or_init(|| {
            let belongs: Vec<_> = labels.iter().map(|name| Self::torso(name)).collect();
            super::super::face::projection::Topology::new(faces, garment.len(), |i| {
                belongs[dominant[i]]
            })
        });
        let mut field = Self::empty(frame);
        let local = frame.torso.inverse();
        topology.for_each_fitted_triangle(garment, local, |tri| {
            field.insert(tri, front.as_deref_mut())
        });
        if let Some(chest) = front {
            // Include the join between upper sleeve and chest, where the
            // outer sections turn over the shoulder. Keep the back projection
            // unchanged. A raised forearm must never lift an entire lock.
            static SHOULDERS: OnceLock<Vec<[usize; 4]>> = OnceLock::new();
            let joins = SHOULDERS.get_or_init(|| {
                let supported: Vec<_> = labels
                    .iter()
                    .map(|s| s.starts_with("shoulder") || s.starts_with("upperarm01"))
                    .collect();
                let joins = |i: usize| supported[dominant[i]];
                faces
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|quad| quad.map(|i| i as usize))
                    .filter(|q| {
                        q.iter().copied().any(joins)
                            && q.iter()
                                .copied()
                                .all(|i| joins(i) || Self::torso(&labels[dominant[i]]))
                    })
                    .collect()
            });
            // Continue supporting the shoulder cap in depth. Below
            // that, a raised sleeve is a side boundary. Projecting it on
            // the chest lifts the ends into hands and bent elbows.
            static SLEEVES: OnceLock<Vec<usize>> = OnceLock::new();
            let arms = SLEEVES.get_or_init(|| {
                dominant
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| labels[b].starts_with("upperarm").then_some(i))
                    .collect()
            });
            for &i in arms {
                chest
                    .sleeves
                    .include(local.transform_point3(garment[i]), chest.lower.y);
            }
            for quad in joins {
                let [a, b, c, d] = quad.map(|i| local.transform_point3(garment[i]));
                chest.support([a, b, c]);
                chest.support([a, c, d]);
            }
        }
        field
    }

    fn insert(&mut self, triangle: [Vec3; 3], mut front: Option<&mut Self>) {
        Self::samples(self.lower, triangle, |x, y, depth| {
            self.z[y][x] = self.z[y][x].max(depth);
            if let Some(other) = front.as_deref_mut() {
                other.z[y][x] = other.z[y][x].max(-depth);
            }
        });
    }

    fn support(&mut self, triangle: [Vec3; 3]) {
        // A narrow ridge on a collar may fit entirely between samples.
        // Give its nearest four samples a short, sloping shoulder. Do
        // this only for the extra garment panels and sleeve joins.
        for p in triangle {
            if p.z > 0. {
                continue;
            }
            let Some((x, y, f)) = self.position(p) else {
                continue;
            };
            for dy in 0..2 {
                for dx in 0..2 {
                    let d = (f - Vec2::new(dx as f32, dy as f32)).length();
                    let z = &mut self.z[y + dy][x + dx];
                    *z = z.max(-p.z - STEP * 0.82 * d);
                }
            }
        }
        Self::samples(self.lower, triangle, |x, y, depth| {
            self.z[y][x] = self.z[y][x].max(-depth);
        });
    }

    fn samples(lower: Vec2, [a, b, c]: [Vec3; 3], mut hit: impl FnMut(usize, usize, f32)) {
        let grid = |p: Vec3| (p.xy() - lower) / STEP;
        let (v, u, w) = (grid(a), grid(b), grid(c));
        let ab = u - v;
        let ac = w - v;
        let det = ab.perp_dot(ac);
        if det.abs() < 1e-7 {
            return;
        }
        let lo = v.min(u).min(w).ceil().max(Vec2::ZERO).as_ivec2();
        let hi = v
            .max(u)
            .max(w)
            .floor()
            .min(Vec2::new((W - 1) as f32, (H - 1) as f32))
            .as_ivec2();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let pt = Vec2::new(x as f32, y as f32) - v;
                let s = pt.perp_dot(ac) / det;
                let t = ab.perp_dot(pt) / det;
                if s >= -1e-5 && t >= -1e-5 && s + t <= 1.00001 {
                    let depth = a.z + (b.z - a.z) * s + (c.z - a.z) * t;
                    hit(x as usize, y as usize, depth);
                }
            }
        }
    }

    fn position(&self, p: Vec3) -> Option<(usize, usize, Vec2)> {
        let cell = (p.xy() - self.lower) / STEP;
        if cell.min_element() < 0. || cell.x >= (W - 1) as f32 || cell.y >= (H - 1) as f32 {
            return None;
        }
        Some((cell.x as usize, cell.y as usize, cell.fract()))
    }

    fn surface<const FRONT: bool>(&self, x: usize, y: usize, f: Vec2) -> Option<f32> {
        let a = self.z[y][x];
        let b = self.z[y][x + 1];
        let c = self.z[y + 1][x];
        let d = self.z[y + 1][x + 1];
        let edge = a.max(b).max(c).max(d);
        if !edge.is_finite() {
            return None;
        }
        let valid = |p: f32| if p.is_finite() { p } else { edge };
        let z = valid(a)
            .lerp(valid(b), f.x)
            .lerp(valid(c).lerp(valid(d), f.x), f.y);
        // Sparse lapel relief can fall between grid nodes.
        Some(if FRONT { z.lerp(edge, 0.21) } else { z })
    }

    /// Fit neighbouring fibres together. One raised shoulder can support its
    /// own side of the fall while the opposite side still follows the nape.
    pub(super) fn route<const FRONT: bool>(
        &self,
        points: &mut [[f32; 3]],
        weights: &[u8],
        frame: &HairFrame<'_>,
        seated: bool,
    ) {
        let local = frame.torso.inverse();
        let side = if FRONT { -1. } else { 1. };
        let outward = frame.torso.transform_vector3(Vec3::Z) * side;
        let mut offsets = [[0.0_f32; W]; H];
        if FRONT && self.sleeves.raised {
            self.sleeves
                .tuck(points, weights, frame, self.lower.y, local);
        }
        let mut covered = false;
        for (v, &w) in points.iter().zip(weights) {
            if w == 0 {
                continue;
            }
            let p = local.transform_point3(Vec3::from(*v));
            let Some((x, y, f)) = self.position(p) else {
                continue;
            };
            let Some(z) = self.surface::<FRONT>(x, y, f) else {
                continue;
            };
            // The sampled back can round away from the grid between nodes.
            // A moving collar can reach one grid cell farther during a turn.
            // The head/torso blend needs additional clearance at the neck.
            let support = f32::from(w) / 255.;
            // In a moving groom the neck and the garment rotate on different
            // bones. Reserve extra clearance where the influences cross over.
            // An already posed static groom only needs the local cloth offset.
            let margin = if frame.animated {
                let crossover = 4. * support * (1. - support);
                if FRONT {
                    // The low lengths share the chest bone. Allow the
                    // collar extra room as the head rolls or turns.
                    0.010 + (1. - support) * 0.00765 + 0.009 * crossover
                } else if seated {
                    // The collar supports a seated fall earlier. Keep room
                    // for neck rotation without the larger allowance needed
                    // for independent shoulder roll during a running stride.
                    0.013 + (1. - support) * 0.025 + 0.020 * crossover
                } else {
                    STEP + (1. - support) * 0.028 + 2. * STEP * crossover
                }
            } else {
                0.5 * STEP
            };
            let delta = z + margin - p.z * side;
            if delta <= 0. {
                continue;
            }
            covered = true;
            for row in &mut offsets[y..=y + 1] {
                row[x] = row[x].max(delta);
                row[x + 1] = row[x + 1].max(delta);
            }
        }
        if !covered {
            return;
        }
        // Continuous support across a lock and down its length. The maximum
        // preserves measured clearance at the contact instead of averaging it away.
        let slope = if FRONT { 0.42 } else { 0.64 };
        for row in &mut offsets {
            for x in 1..W {
                row[x] = row[x].max(row[x - 1] - slope * STEP);
            }
            for x in (0..W - 1).rev() {
                row[x] = row[x].max(row[x + 1] - slope * STEP);
            }
        }
        // At the front, taper the correction quickly below the collar.
        // The ends should not stick out beyond the chest. At the back
        // retain the flatter fall and support against a seat.
        let rise = if FRONT { 0.39 } else { 0.47 };
        let descent = if FRONT {
            0.76
        } else if seated {
            0.39
        } else {
            0.14
        };
        for x in 0..W {
            for y in 1..H {
                offsets[y][x] = offsets[y][x].max(offsets[y - 1][x] - rise * STEP);
            }
            for y in (0..H - 1).rev() {
                offsets[y][x] = offsets[y][x].max(offsets[y + 1][x] - descent * STEP);
            }
        }
        if FRONT {
            // Soften the sides of a folded collar without averaging
            // away clearance at a narrow ridge.
            for _ in 0..2 {
                let prev = offsets;
                for y in 1..H - 1 {
                    for x in 1..W - 1 {
                        let mean = 0.25
                            * (prev[y + 1][x] + prev[y - 1][x] + prev[y][x - 1] + prev[y][x + 1]);
                        offsets[y][x] = mean.max(prev[y][x]);
                    }
                }
            }
        }
        for (v, &w) in points.iter_mut().zip(weights) {
            if w == 0 {
                continue;
            }
            let p = Vec3::from(*v);
            if let Some((x, y, f)) = self.position(local.transform_point3(p)) {
                let at = |row: usize| offsets[row][x].lerp(offsets[row][x + 1], f.x);
                let root_blend = if FRONT {
                    // Weight already eases in at the head. Start lifting
                    // before the collar so the first few edges do not kink.
                    (f32::from(w) / 170.).min(1.).sqrt()
                } else {
                    super::cut::smooth(f32::from(w) / 96.)
                };
                *v = (p + outward * (at(y).lerp(at(y + 1), f.y) * root_blend)).to_array();
            }
        }
    }
}

/// When someone leans over a table, the longest tips can reach the
/// opposite thigh. Let those ends bunch up on the lap. Use the fitted
/// trousers in the same frame as the torso-driven ends of the hair.
pub(super) fn clear_lap(
    mesh: &mut HumanAssembly,
    front: std::ops::Range<usize>,
    frame: &HairFrame<'_>,
) {
    let local = frame.torso.inverse();
    let point = |v: [f32; 3]| local.transform_point3(v.into());
    let ends = &mesh.parts[&HumanSurface::Hair].positions[front.clone()];
    let mut lowest = [f32::INFINITY; 2];
    for &v in ends {
        let p = point(v);
        let k = usize::from(p.x > 0.);
        lowest[k] = lowest[k].min(p.y);
    }
    if lowest[0].min(lowest[1]) > frame.head_origin.y - 0.355 {
        return;
    }
    let Some(legs) = mesh.parts.get(&HumanSurface::Trousers) else {
        return;
    };
    let mut fold = [0_f32; 2];
    for &raw in &legs.positions {
        let p = point(raw);
        if p.x.abs() < 0.16 && (-0.262..-0.085).contains(&p.z) {
            let k = usize::from(p.x > 0.);
            fold[k] = fold[k].max(p.y + 0.010 - lowest[k]);
        }
    }
    if fold == [0., 0.] {
        return;
    }
    let up = frame.torso.transform_vector3(Vec3::Y);
    for raw in &mut mesh.part(HumanSurface::Hair).positions[front] {
        let p = point(*raw);
        let k = usize::from(p.x > 0.);
        let rise = fold[k].min(0.071);
        let d = (p.y - lowest[k]) / (0.105 + rise);
        let amount = rise * super::cut::smooth(1. - d);
        if amount > 0. {
            *raw = (Vec3::from(*raw) + up * amount).to_array()
        }
    }
}

/// Inner edge of each upper sleeve in the chest frame. Treat the
/// two falls independently. Work on the complete bunch to keep
/// neighbouring strands together, including duplicated seam vertices.
struct Sleeves {
    edge: [[f32; 2]; H],
    raised: bool,
}

impl Default for Sleeves {
    fn default() -> Self {
        Self {
            edge: [[f32::INFINITY; 2]; H],
            raised: false,
        }
    }
}

impl Sleeves {
    fn include(&mut self, p: Vec3, bottom: f32) {
        // Omit arms at the side and elbows held out in front of the hair.
        if p.z >= -0.099 || p.z <= -0.265 || p.x.abs() >= 0.19 {
            return;
        }
        let row = (p.y - bottom) / STEP;
        if !(0. ..(H - 1) as f32).contains(&row) {
            return;
        }
        let y = row as usize;
        let side = usize::from(p.x > 0.);
        for r in &mut self.edge[y.saturating_sub(1)..=(y + 2).min(H - 1)] {
            r[side] = r[side].min(p.x.abs());
        }
        self.raised = true;
    }

    fn tuck(
        &self,
        points: &mut [[f32; 3]],
        weights: &[u8],
        frame: &HairFrame<'_>,
        bottom: f32,
        local: Mat4,
    ) {
        let loose = |p: Vec3| super::cut::smooth((frame.head_origin.y - p.y - 0.12) / 0.15);
        let mut pull = [0.0_f32; 2];
        for (&raw, &w) in points.iter().zip(weights) {
            if w == 0 {
                continue;
            }
            let p = local.transform_point3(raw.into());
            let side = usize::from(p.x > 0.);
            let y = (p.y - bottom) / STEP;
            if !(0. ..(H - 1) as f32).contains(&y) {
                continue;
            }
            let edge = self.edge[y as usize][side];
            let amount = p.x.abs() + 0.008 - edge;
            let descent = loose(p);
            if amount > 0. && descent > 0. {
                pull[side] = pull[side].max((amount / descent.max(0.55)).min(0.053));
            }
        }
        if pull == [0., 0.] {
            return;
        }
        let axis = frame.torso.transform_vector3(Vec3::X);
        for (raw, &w) in points.iter_mut().zip(weights) {
            if w == 0 {
                continue;
            }
            let v = Vec3::from(*raw);
            let p = local.transform_point3(v);
            // Preserve the separation at the centre and let the longest
            // tips fan back out over the lap, below the upper sleeve.
            let free = super::cut::smooth((p.y - 0.13) / 0.14);
            let k = pull[usize::from(p.x > 0.)] * loose(p) * free;
            if k > 0. {
                *raw = (v - axis * (k * (p.x / 0.075).clamp(-1., 1.))).into();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_projection_supports_opposite_falls_without_pulling_the_roots() {
        let frame = HairFrame {
            head: Mat4::IDENTITY,
            torso: Mat4::from_rotation_y(0.46),
            head_origin: Vec3::new(0., 0.7, 0.),
            groom_bounds: None,
            eye_level: None,
            forehead: None,
            animated: false,
        };
        let mut front = Drape::empty(&frame);
        let mut back = Drape::empty(&frame);
        for z in [-0.083, 0.051, -0.021] {
            let surface = [
                Vec3::new(-0.22, 0., z),
                Vec3::new(0.22, 0., z),
                Vec3::new(0., 0.6, z),
            ];
            back.insert(surface, Some(&mut front));
        }
        let p = frame
            .torso
            .transform_point3(Vec3::new(0., 0.28, 0.))
            .to_array();
        let mut pair = [p, p];
        let mut other = pair;
        front.route::<true>(&mut pair, &[255, 0], &frame, false);
        back.route::<false>(&mut other, &[255, 0], &frame, false);
        let location = |v: [f32; 3]| frame.torso.inverse().transform_point3(v.into());
        assert_eq!(pair[1], p);
        assert_eq!(other[1], p);
        assert!((location(pair[0]).z + 0.083 + 0.5 * STEP).abs() < 1e-6);
        assert!((location(other[0]).z - 0.051 - 0.5 * STEP).abs() < 1e-6);
        let fitted = pair;
        front.route::<true>(&mut pair, &[255, 0], &frame, false);
        assert!(location(pair[0]).distance(location(fitted[0])) < 1e-6);
    }

    #[test]
    fn a_low_tip_follows_the_lap_without_lifting_the_other_side() {
        let frame = HairFrame {
            head: Mat4::IDENTITY,
            torso: Mat4::IDENTITY,
            head_origin: Vec3::Y * 0.68,
            groom_bounds: None,
            eye_level: None,
            forehead: None,
            animated: false,
        };
        let mut mesh = HumanAssembly::default();
        let lock = [
            [-0.11, 0.55, -0.07],
            [-0.11, 0.17, -0.17],
            [-0.11, 0.11, -0.18],
            [0.09, 0.14, -0.16],
        ];
        mesh.part(HumanSurface::Hair).positions.extend(lock);
        mesh.part(HumanSurface::Trousers)
            .positions
            .extend([[-0.10, 0.141, -0.17], [0.11, 0.28, -0.45]]);
        clear_lap(&mut mesh, 0..4, &frame);
        let points = &mesh.parts[&HumanSurface::Hair].positions;
        assert_eq!(points[0], lock[0]);
        assert_eq!(points[3], lock[3]);
        assert!(points[2][1] > 0.15 && points[1][1] > points[2][1]);
    }

    #[test]
    fn a_folded_sleeve_guides_its_own_length_clear_of_the_elbow() {
        let frame = HairFrame {
            head: Mat4::IDENTITY,
            torso: Mat4::IDENTITY,
            head_origin: Vec3::Y * 0.7,
            groom_bounds: None,
            eye_level: None,
            forehead: None,
            animated: false,
        };
        let mut sleeve = Sleeves::default();
        sleeve.include(Vec3::new(0.055, 0.3, -0.285), 0.);
        sleeve.include(Vec3::new(0.052, 0.3, 0.068), 0.);
        assert!(!sleeve.raised);
        sleeve.include(Vec3::new(-0.084, 0.3, -0.165), 0.);
        let mut points = [
            [-0.105, 0.30, -0.167],
            [0.105, 0.30, -0.167],
            [-0.105, 0.66, -0.1],
            [-0.105, 0.09, -0.1],
            [-0.105, 0.30, -0.167],
        ];
        let original = points;
        sleeve.tuck(
            &mut points,
            &[255, 255, 0, 255, 255],
            &frame,
            0.,
            Mat4::IDENTITY,
        );
        assert_eq!(&points[1..4], &original[1..4]);
        assert!((points[0][0] + 0.076).abs() < 1e-6);
        assert_eq!(points[0], points[4]);
    }

    #[test]
    fn a_lapel_between_samples_still_supports_the_lock() {
        let mut field = Drape {
            lower: Vec2::ZERO,
            z: [[f32::NEG_INFINITY; W]; H],
            sleeves: Sleeves::default(),
        };
        field.support([
            Vec3::new(0.007, 0.007, -0.13),
            Vec3::new(0.009, 0.007, -0.13),
            Vec3::new(0.008, 0.009, -0.13),
        ]);
        assert!(field.surface::<true>(0, 0, Vec2::splat(0.5)).unwrap() > 0.121);
    }

    #[test]
    fn a_raised_shoulder_only_lifts_the_fibres_it_supports() {
        let mut field = Drape {
            lower: Vec2::new(-0.224, 0.),
            z: [[0.; W]; H],
            sleeves: Sleeves::default(),
        };
        for row in &mut field.z {
            row[5..=7].fill(0.065);
        }
        let frame = HairFrame {
            head: Mat4::IDENTITY,
            torso: Mat4::IDENTITY,
            head_origin: Vec3::ZERO,
            groom_bounds: None,
            eye_level: None,
            forehead: None,
            animated: true,
        };
        let mut points = [
            [-0.128, 0.14, 0.010],
            [0.128, 0.14, 0.018],
            [-0.128, 0.15, 0.01],
        ];
        field.route::<false>(&mut points, &[255, 255, 0], &frame, false);
        assert!(points[0][2] >= 0.065 + STEP * 0.74);
        assert_eq!(points[1], [0.128, 0.14, 0.018]);
        assert_eq!(points[2], [-0.128, 0.15, 0.01]);
    }
}
