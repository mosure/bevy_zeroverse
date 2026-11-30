//! Fit a small collision proxy to the actual clothes for this lowering clip.
//! Thigh points are carried by the same femur rotation as the trouser mesh.
use super::*;

const RINGS: usize = 4;
const SIDES: usize = 8;

pub(super) struct Clearance {
    thighs: [Vec<Vec3>; 2],
    /// Three bands of the clothed ribs, in the fitted chest frame.
    ribs: [(Vec3, Vec3); 3],
    bounds: (Vec3, Vec3),
}

impl Clearance {
    pub(super) fn fit(body: &HumanAssembly, j: &[Vec3; 21], chest: Quat) -> Self {
        let width = j[5].distance(j[9]);
        let height = j[2].distance(j[0]);
        let local = chest.inverse();
        let (bottom, top) = (0.425 * height, 0.98 * height);
        let band = (top - bottom) / 3.;
        let mut depth = [(f32::INFINITY, f32::NEG_INFINITY); 3];
        for surface in [HumanSurface::Shirt, HumanSurface::Top, HumanSurface::Skin] {
            let Some(part) = body.parts.get(&surface) else {
                continue;
            };
            for &v in part.positions.iter().step_by(5) {
                let p = local * (Vec3::from(v) - j[0]);
                if p.x.abs() < 0.38 * width
                    && (bottom..top).contains(&p.y)
                    && p.z.abs() < 0.75 * width
                {
                    let b = (((p.y - bottom) / band) as usize).min(2);
                    depth[b] = (depth[b].0.min(p.z), depth[b].1.max(p.z));
                }
            }
        }
        let ribs = std::array::from_fn(|i| {
            let (front, back) = depth[i];
            let (front, back) = if front < back {
                (front, back)
            } else {
                (-0.42 * width, 0.35 * width)
            };
            let low = bottom + i as f32 * band;
            let margin = 0.009;
            (
                Vec3::new(-0.385 * width, low, front) - Vec3::splat(margin),
                Vec3::new(0.385 * width, low + band, back) + Vec3::splat(margin),
            )
        });
        let thighs = std::array::from_fn(|i| {
            let k = 13 + 4 * i;
            let axis = j[k + 1] - j[k];
            let len = axis.length();
            let along = axis / len;
            let right = (j[9] - j[5])
                .reject_from_normalized(along)
                .normalize_or(Vec3::X);
            let front = along.cross(right);
            let directions: [Vec3; SIDES] = std::array::from_fn(|s| {
                let (sin, cos) = (s as f32 * TAU / SIDES as f32).sin_cos();
                right * cos + front * sin
            });
            let mut samples = [[(f32::NEG_INFINITY, Vec3::ZERO); SIDES]; RINGS];
            if let Some(part) = body
                .parts
                .get(&HumanSurface::Trousers)
                .or_else(|| body.parts.get(&HumanSurface::Skin))
            {
                for &v in part.positions.iter().step_by(3) {
                    let delta = Vec3::from(v) - j[k];
                    let t = delta.dot(along) / len;
                    if !(0.29..1.0).contains(&t) {
                        continue;
                    }
                    let radial = delta - t * axis;
                    if radial.length_squared() > (0.32 * len).powi(2) {
                        continue;
                    }
                    let ring = (((t - 0.29) * (RINGS as f32 / 0.71)) as usize).min(RINGS - 1);
                    for (sample, dir) in samples[ring].iter_mut().zip(directions) {
                        let r = radial.dot(dir);
                        if r > sample.0 {
                            *sample = (r, delta);
                        }
                    }
                }
            }
            let mut thigh = Vec::with_capacity(RINGS * (SIDES + 1));
            for (r, ring) in samples.into_iter().enumerate() {
                let center = (0.29 + (r as f32 + 0.5) * (0.71 / RINGS as f32)) * axis;
                thigh.push(center);
                for ((radius, v), dir) in ring.into_iter().zip(directions) {
                    thigh.push(if radius.is_finite() {
                        v
                    } else {
                        center + 0.18 * len * dir
                    });
                }
            }
            thigh
        });
        let bounds = ribs
            .iter()
            .copied()
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
            .unwrap();
        Self {
            ribs,
            thighs,
            bounds,
        }
    }

    pub(super) fn clears(&self, i: usize, hip: Vec3, knee: Vec3, femur: Quat) -> bool {
        let r = Vec3::splat(0.32 * hip.distance(knee));
        if (hip.max(knee) + r).cmplt(self.bounds.0).any()
            || (hip.min(knee) - r).cmpgt(self.bounds.1).any()
        {
            return true;
        }
        let femur = Mat3::from_quat(femur);
        self.thighs[i].iter().all(|v| {
            let p = hip + femur * *v;
            !self
                .ribs
                .iter()
                .any(|&(lo, hi)| lo.cmple(p).all() && hi.cmpge(p).all())
        })
    }
}
