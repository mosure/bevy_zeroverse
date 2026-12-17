//! Elliptical garden openings. The same sixteen chords define the wall
//! returns, the two optical apertures and the metered area. A shared rise
//! lines up the springs along a gallery even when the spans vary.
use super::*;

// Quarter circle at 11.25 degree intervals. Distances from the side
// and the crown respectively, in units of half span and rise.
const QUARTER: [(f32, f32); 9] = [
    (0., 1.),
    (0.019_214_72, 0.804_909_7),
    (0.076_120_47, 0.617_316_54),
    (0.168_530_39, 0.444_429_76),
    (0.292_893_23, 0.292_893_23),
    (0.444_429_76, 0.168_530_39),
    (0.617_316_54, 0.076_120_47),
    (0.804_909_7, 0.019_214_72),
    (1., 0.),
];
const N: usize = 2 * (QUARTER.len() - 1);

#[derive(Clone, Copy)]
pub(crate) struct Arch {
    pub span: Vec2,
    pub head: f32,
    pub rise: f32,
}

impl OpenFrontage {
    pub(in crate::scene::procedural_indoor::envelope) fn sample_arch(
        &mut self,
        seed: u64,
        edge: usize,
        lining: f32,
    ) {
        let mut r = stream(seed, u64::from_le_bytes(*b"ArcHeads"));
        // Mostly agree at corners, with occasional changes of construction.
        let chance = if r.random_bool(0.42) { 0.86 } else { 0.066 };
        let ratio = r.random_range(0.16..0.50);
        let mut finish = stream(seed, u64::from_le_bytes(*b"BayHead0") + edge as u64);
        if !finish.random_bool(chance) {
            return;
        }
        let width = self
            .bays_m
            .iter()
            .map(|b| b.y - b.x)
            .fold(f32::INFINITY, f32::min);
        let clearance = (self.head_m - self.sill_m) * 0.44;
        let rise = (width * ratio)
            .min(clearance)
            .min(self.head_m - (lining + 0.065).max(1.93));
        if rise >= 0.19 {
            self.arch_rise_m = Some(rise);
        }
    }

    pub(super) fn arch(&self, span: Vec2) -> Option<Arch> {
        self.arch_rise_m.map(|rise| Arch {
            span,
            head: self.head_m,
            rise,
        })
    }

    /// Diffuse area and direct area perpendicular to the sun. The inner and
    /// outer apertures coincide for diffuse area. Their solar projections
    /// overlap by less at oblique incidence. Symmetry permits unsigned shifts.
    pub(crate) fn bay_admission(&self, lo: Vec2, hi: Vec2, shift: Vec2, incidence: f32) -> Vec2 {
        let size = hi - lo;
        let Some(arch) = self.arch(Vec2::new(lo.x, hi.x)) else {
            return Vec2::new(
                size.element_product(),
                (size - shift).max(Vec2::ZERO).element_product() * incidence,
            );
        };
        let points: [Vec2; N + 1] = std::array::from_fn(|k| arch.point(k) - lo);
        let area = points
            .windows(2)
            .map(|p| (p[1].x - p[0].x) * (p[1].y + p[0].y) * 0.5)
            .sum::<f32>();
        let sun = if incidence > 0. && shift.cmplt(size).all() {
            overlap(&points, shift).min(area) * incidence
        } else {
            0.
        };
        Vec2::new(area, sun)
    }
}

impl Arch {
    pub(super) fn point(self, i: usize) -> Vec2 {
        let (u, drop) = QUARTER[i.min(N - i)];
        let dx = (self.span.y - self.span.x) * 0.5 * u;
        let x = match (i * 2).cmp(&N) {
            std::cmp::Ordering::Less => self.span.x + dx,
            std::cmp::Ordering::Equal => self.span.element_sum() * 0.5,
            std::cmp::Ordering::Greater => self.span.y - dx,
        };
        Vec2::new(x, self.head - self.rise * drop)
    }

    pub fn chords(self) -> impl Iterator<Item = (Vec2, Vec2)> {
        let mut a = self.point(0);
        (1..=N).map(move |i| {
            let b = self.point(i);
            let chord = (a, b);
            a = b;
            chord
        })
    }

    /// The caller has already clipped to the rectangle between jambs.
    pub(super) fn clear(self, p: Vec2) -> bool {
        p.y < self.head - self.rise || self.chords().all(|(a, b)| (b - a).perp_dot(p - a) < 0.)
    }

    /// Clip a ray interval against the inside half planes of a convex arch.
    /// Intervals below spring level require no further work.
    pub(super) fn clip(self, o: Vec2, d: Vec2, mut start: f32, mut end: f32) -> Option<(f32, f32)> {
        if d.y == 0. && o.y < self.head - self.rise
            || (o.y + d.y * start).max(o.y + d.y * end) < self.head - self.rise
        {
            return Some((start, end));
        }
        for (a, b) in self.chords() {
            let edge = b - a;
            let slope = edge.perp_dot(d);
            let distance = edge.perp_dot(a - o);
            if slope > 0. {
                end = end.min(distance / slope);
            } else if slope < 0. {
                start = start.max(distance / slope);
            } else if distance < 0. {
                return None;
            }
            if start > end {
                return None;
            }
        }
        Some((start, end))
    }
}

/// Integrate the lower of two piecewise linear heads above the higher sill.
/// Merge their breakpoints in order. Within one span they cross at most once.
fn overlap(points: &[Vec2; N + 1], shift: Vec2) -> f32 {
    fn area(left: f32, right: f32) -> f32 {
        let hi = left.max(right);
        let lo = left.min(right);
        if hi <= 0. {
            0.
        } else if lo >= 0. {
            (hi + lo) * 0.5
        } else {
            0.5 * hi * hi / (hi - lo)
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.;
    while i < N && j < N {
        let a = points[i] - Vec2::Y * shift.y;
        let b = points[i + 1] - Vec2::Y * shift.y;
        let c = points[j] + Vec2::X * shift.x;
        let d = points[j + 1] + Vec2::X * shift.x;
        let l = a.x.max(c.x);
        let r = b.x.min(d.x);
        if r > l {
            let at = |p: Vec2, q: Vec2, x: f32| p.y + (q.y - p.y) * ((x - p.x) / (q.x - p.x));
            let (al, ar) = (at(a, b, l), at(a, b, r));
            let (cl, cr) = (at(c, d, l), at(c, d, r));
            let (low, high) = (al.min(cl), ar.min(cr));
            let u = al - cl;
            let v = ar - cr;
            let contribution = if u * v < 0. {
                let t = u / (u - v);
                let cross = al + t * (ar - al);
                t * area(low, cross) + (1. - t) * area(cross, high)
            } else {
                area(low, high)
            };
            sum += (r - l) * contribution;
        }
        if b.x <= d.x {
            i += 1;
        }
        if d.x <= b.x {
            j += 1;
        }
    }
    sum
}
