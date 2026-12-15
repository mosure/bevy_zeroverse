//! The posterior surface of the fitted clothing in the torso's bind frame.
//! A small height field routes complete sections of hair outside the garment.
//! The field and the routing offsets are discarded after the groom is built.
use super::*;
use std::sync::OnceLock;

const W: usize = 29;
const H: usize = 53;
const STEP: f32 = 0.016;

pub(super) struct Back {
    lower: Vec2,
    z: [[f32; W]; H],
}

impl Back {
    pub(super) fn fit(
        frame: &HairFrame<'_>,
        garment: &[Vec3],
        faces: &[i64],
        dominant: &[usize],
        labels: &[String],
    ) -> Self {
        // All fitted Anny bodies share this topology, including the neck and
        // shoulder girdle. Ignore arms crossing the chest and nearby chairs.
        static TOPOLOGY: OnceLock<super::super::face::projection::Topology> = OnceLock::new();
        let topology = TOPOLOGY.get_or_init(|| {
            let belongs: Vec<_> = labels
                .iter()
                .map(|name| {
                    [
                        "spine", "neck", "breast", "clavicle", "scapula", "pelvis", "root",
                    ]
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
                })
                .collect();
            super::super::face::projection::Topology::new(faces, garment.len(), |i| {
                belongs[dominant[i]]
            })
        });
        let mut field = Self {
            lower: frame.head_origin.xy()
                - Vec2::new((W - 1) as f32 * STEP * 0.5, (H - 4) as f32 * STEP),
            z: [[f32::NEG_INFINITY; W]; H],
        };
        topology.for_each_fitted_triangle(garment, frame.torso.inverse(), |tri| field.insert(tri));
        field
    }

    fn insert(&mut self, [a, b, c]: [Vec3; 3]) {
        let grid = |p: Vec3| (p.xy() - self.lower) / STEP;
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
                    let z = &mut self.z[y as usize][x as usize];
                    *z = z.max(a.z + (b.z - a.z) * s + (c.z - a.z) * t);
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

    fn surface(&self, x: usize, y: usize, f: Vec2) -> Option<f32> {
        let a = self.z[y][x];
        let b = self.z[y][x + 1];
        let c = self.z[y + 1][x];
        let d = self.z[y + 1][x + 1];
        let edge = a.max(b).max(c).max(d);
        if !edge.is_finite() {
            return None;
        }
        let valid = |p: f32| if p.is_finite() { p } else { edge };
        Some(
            valid(a)
                .lerp(valid(b), f.x)
                .lerp(valid(c).lerp(valid(d), f.x), f.y),
        )
    }

    /// Fit neighbouring fibres together. One raised shoulder can support its
    /// own side of the fall while the opposite side still follows the nape.
    pub(super) fn route(
        &self,
        points: &mut [[f32; 3]],
        weights: &[u8],
        frame: &HairFrame<'_>,
        seated: bool,
    ) {
        let local = frame.torso.inverse();
        let back = frame.torso.transform_vector3(Vec3::Z);
        let mut offsets = [[0.0_f32; W]; H];
        for (v, &w) in points.iter().zip(weights) {
            if w == 0 {
                continue;
            }
            let p = local.transform_point3(Vec3::from(*v));
            let Some((x, y, f)) = self.position(p) else {
                continue;
            };
            let Some(z) = self.surface(x, y, f) else {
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
                if seated {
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
            let delta = (z + margin - p.z).max(0.);
            for row in &mut offsets[y..=y + 1] {
                row[x] = row[x].max(delta);
                row[x + 1] = row[x + 1].max(delta);
            }
        }
        // Continuous support across a lock and down its length. The maximum
        // preserves measured clearance at the contact instead of averaging it away.
        for row in &mut offsets {
            for x in 1..W {
                row[x] = row[x].max(row[x - 1] - 0.64 * STEP);
            }
            for x in (0..W - 1).rev() {
                row[x] = row[x].max(row[x + 1] - 0.64 * STEP);
            }
        }
        // Below the collar the chair presses the tips back towards the
        // shirt. The same profile fits still and movable seats.
        let descent = if seated { 0.39 } else { 0.14 };
        for x in 0..W {
            for y in 1..H {
                offsets[y][x] = offsets[y][x].max(offsets[y - 1][x] - 0.47 * STEP);
            }
            for y in (0..H - 1).rev() {
                offsets[y][x] = offsets[y][x].max(offsets[y + 1][x] - descent * STEP);
            }
        }
        for (v, &w) in points.iter_mut().zip(weights) {
            if w == 0 {
                continue;
            }
            let p = Vec3::from(*v);
            if let Some((x, y, f)) = self.position(local.transform_point3(p)) {
                let at = |row: usize| offsets[row][x].lerp(offsets[row][x + 1], f.x);
                let root_blend = super::cut::smooth(f32::from(w) / 96.);
                *v = (p + back * (at(y).lerp(at(y + 1), f.y) * root_blend)).to_array();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raised_shoulder_only_lifts_the_fibres_it_supports() {
        let mut field = Back {
            lower: Vec2::new(-0.224, 0.),
            z: [[0.; W]; H],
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
        field.route(&mut points, &[255, 255, 0], &frame, false);
        assert!(points[0][2] >= 0.065 + STEP * 0.74);
        assert_eq!(points[1], [0.128, 0.14, 0.018]);
        assert_eq!(points[2], [-0.128, 0.15, 0.01]);
    }
}
