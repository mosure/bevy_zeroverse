//! Open perimeter bays in a garden wall. The parapet, piers and lintel are all
//! part of the structural wall section. There is no glazing in these openings.
use super::*;
use crate::scene::procedural_indoor::architecture::facade::WindowOpening;

pub(crate) const INTRODUCED: u32 = 420;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenFrontage {
    pub sill_m: f32,
    pub head_m: f32,
    /// Ordered clear horizontal spans, measured from the middle of the wall.
    pub bays_m: Vec<Vec2>,
}

impl OpenFrontage {
    pub(in crate::scene::procedural_indoor::envelope) fn edges(seed: u64) -> [bool; 4] {
        let mut r = stream(seed, u64::from_le_bytes(*b"YardEdge"));
        let count = match r.random_range(0..100) {
            0..40 => 0,
            40..80 => 1,
            _ => 2,
        };
        let outer = [0, 1, 3];
        let first = r.random_range(0..3);
        let next = (first + r.random_range(1..=2)) % 3;
        let mut open = [false; 4];
        for edge in [outer[first], outer[next]].into_iter().take(count) {
            open[edge] = true;
        }
        open
    }

    pub(in crate::scene::procedural_indoor::envelope) fn sample(
        seed: u64,
        edge: usize,
        span: f32,
        height: f32,
    ) -> Self {
        let mut r = stream(
            seed,
            u64::from_le_bytes(*b"BayPiers").wrapping_add(edge as u64),
        );
        let mut datum = stream(seed, u64::from_le_bytes(*b"BayLevel"));
        // The parapet and underside of the lintel often turn a corner at the
        // same elevation. Individual bays still follow their own wall span.
        let levels = if datum.random_bool(0.68) {
            &mut datum
        } else {
            &mut r
        };
        let sill_m = levels.random_range(0.72..1.17);
        let head_m = height - levels.random_range(0.27..0.58);
        let end_m = r.random_range(0.50..0.90);
        let available = span - 2. * end_m;
        // A single framed outlook, a pair of large openings, or a longer loggia.
        let (count, frontage) = match r.random_range(0..100) {
            0..24 => (1, r.random_range(2.45..4.75_f32).min(available)),
            24..51 => (2, (available * r.random_range(0.56..0.89)).min(8.8)),
            _ => {
                let length = available * r.random_range(0.78..1.);
                let pitch = r.random_range(2.8..4.3);
                ((length / pitch).ceil().clamp(3., 6.) as usize, length)
            }
        };
        let pier = r.random_range(0.34..0.69);
        let clear = frontage - pier * (count - 1) as f32;
        let start = -0.5 * span + end_m + (available - frontage) * r.random_range(0.02..0.98);
        let mut weights = [0.; 6];
        let widths = &mut weights[..count];
        widths.fill_with(|| r.random_range(0.86..1.14));
        let total = widths.iter().sum::<f32>();
        let mut left = start;
        let bays_m = widths
            .iter()
            .map(|&w| {
                let right = left + clear * w / total;
                let bay = Vec2::new(left, right);
                left = right + pier;
                bay
            })
            .collect();
        Self {
            sill_m,
            head_m,
            bays_m,
        }
    }

    pub(crate) fn bounds(&self) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        self.bays_m
            .iter()
            .map(|b| (Vec2::new(b.x, self.sill_m), Vec2::new(b.y, self.head_m)))
    }

    /// Cross-section of the plinth, lintel, end returns and intermediate piers.
    pub(crate) fn wall_solids(&self, span: f32, height: f32, mut emit: impl FnMut(Vec2, Vec2)) {
        let half = span * 0.5;
        emit(Vec2::new(-half, 0.), Vec2::new(half, self.sill_m));
        emit(Vec2::new(-half, self.head_m), Vec2::new(half, height));
        let mut x = -half;
        for b in &self.bays_m {
            emit(Vec2::new(x, self.sill_m), Vec2::new(b.x, self.head_m));
            x = b.y;
        }
        emit(Vec2::new(x, self.sill_m), Vec2::new(half, self.head_m));
    }

    pub(in crate::scene::procedural_indoor::envelope) fn wall_cuts(&self) -> Vec<WindowOpening> {
        self.bounds()
            .map(|(min, max)| WindowOpening {
                min,
                max,
                columns: 1,
                transom: 0.,
                transoms: Vec::new(),
                operable: false,
                glazing: None,
            })
            .collect()
    }

    pub(in crate::scene::procedural_indoor::envelope) fn valid(
        &self,
        span: f32,
        height: f32,
    ) -> bool {
        (0.65..=1.25).contains(&self.sill_m)
            && (self.sill_m + 1.0..=height - 0.20).contains(&self.head_m)
            && (1..=6).contains(&self.bays_m.len())
            && self.bays_m.iter().all(|b| {
                b.is_finite()
                    && b.x >= -0.5 * span + 0.44
                    && b.y <= 0.5 * span - 0.44
                    && (1.0..=5.7).contains(&(b.y - b.x))
            })
            && self.bays_m.windows(2).all(|w| w[1].x - w[0].y >= 0.30)
    }

    /// The front and back of the masonry plus the four returns of each clear
    /// opening. Bounds are in wall coordinates, with negative Z outdoors.
    pub(in crate::scene::procedural_indoor::envelope) fn ray_hit_before(
        &self,
        origin: Vec3,
        ray: Vec3,
        span: f32,
        height: f32,
        thickness: f32,
        limit: f32,
    ) -> Option<f32> {
        let (z0, z1) = axis_interval(origin.z, ray.z, -thickness, 0.)?;
        let (x0, x1) = axis_interval(origin.x, ray.x, -span * 0.5, span * 0.5)?;
        let (y0, y1) = axis_interval(origin.y, ray.y, 0., height)?;
        let near = z0.max(x0).max(y0);
        let far = z1.min(x1).min(y1);
        if near > far || far <= 1e-5 || near >= limit {
            return None;
        }
        let clear = |t| {
            let p: Vec3 = origin + ray * t;
            p.y > self.sill_m
                && p.y < self.head_m
                && self.bays_m.iter().any(|b| p.x > b.x && p.x < b.y)
        };
        if near > 1e-5 && !clear(near) {
            return Some(near);
        }
        let mut hit = if far < limit && !clear(far) {
            far
        } else {
            limit
        };
        if let Some((sill, lintel)) = axis_interval(origin.y, ray.y, self.sill_m, self.head_m) {
            for b in &self.bays_m {
                if let Some((left, right)) = axis_interval(origin.x, ray.x, b.x, b.y) {
                    let begin = left.max(sill);
                    let end = right.min(lintel);
                    if begin <= end {
                        for t in [begin, end] {
                            if t > 1e-5 && t >= near && t <= far && t < hit {
                                hit = t;
                            }
                        }
                    }
                }
            }
        }
        (hit < limit).then_some(hit)
    }
}

fn axis_interval(origin: f32, direction: f32, lo: f32, hi: f32) -> Option<(f32, f32)> {
    if direction.abs() < 1e-8 {
        return (lo..=hi)
            .contains(&origin)
            .then_some((f32::NEG_INFINITY, f32::INFINITY));
    }
    let a = (lo - origin) / direction;
    let b = (hi - origin) / direction;
    Some((a.min(b), a.max(b)))
}

#[cfg(test)]
mod tests;
