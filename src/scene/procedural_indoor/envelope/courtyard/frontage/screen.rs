//! Punched masonry or batten screens on unroofed terraces. Each side
//! finishes with a solid end return. Air, depth and shadow use the actual
//! slot dimensions through the full wall thickness.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParapetScreen {
    pub bottom_m: f32,
    pub top_m: f32,
    pub gap_m: f32,
    pub pitch_m: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    screen: ParapetScreen,
    left: f32,
    n: usize,
}

impl ParapetScreen {
    pub(super) fn sample(seed: u64, sill: f32) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"YardSlot"));
        if !r.random_bool(0.48) {
            return None;
        }
        let gap_m = r.random_range(0.059..0.099);
        let pitch_m = r.random_range(0.168..0.298);
        Some(Self {
            bottom_m: r.random_range(0.18..0.64),
            top_m: sill - r.random_range(0.079..0.158),
            gap_m,
            pitch_m,
        })
    }
}

impl OpenFrontage {
    pub(crate) fn screen_layout(&self) -> Option<Layout> {
        let s = self.screen?;
        let &[bay] = self.bays_m.as_slice() else {
            return None;
        };
        if !(0.12..=0.70).contains(&s.bottom_m)
            || !(s.bottom_m + 0.17..=self.sill_m - 0.068).contains(&s.top_m)
            || !(0.05..=0.10).contains(&s.gap_m)
            || !(0.16..=0.33).contains(&s.pitch_m)
            || !bay.is_finite()
        {
            return None;
        }
        let span = bay.y - bay.x;
        let n = ((span - 0.38) / s.pitch_m).floor() as usize;
        if !(1..=144).contains(&n) {
            return None;
        }
        let length = (n - 1) as f32 * s.pitch_m + s.gap_m;
        Some(Layout {
            screen: s,
            left: bay.x + 0.5 * (span - length),
            n,
        })
    }
}

impl Layout {
    fn gap(self, i: usize) -> (Vec2, Vec2) {
        let s = self.screen;
        let x = self.left + i as f32 * s.pitch_m;
        (Vec2::new(x, s.bottom_m), Vec2::new(x + s.gap_m, s.top_m))
    }

    pub(super) fn openings(self) -> impl Iterator<Item = (Vec2, Vec2)> {
        (0..self.n).map(move |i| self.gap(i))
    }

    /// Use one extended light source with the projected area of all
    /// clear slots. Do not install a daylight circuit for each opening.
    pub(crate) fn admission(self, shift: Vec2, incidence: f32) -> (Vec2, Vec2, Vec2) {
        let (lo, hi) = self.gap(0);
        let size = hi - lo;
        let clear = Vec2::new(
            size.element_product(),
            (size - shift).max(Vec2::ZERO).element_product() * incidence,
        );
        (lo, self.gap(self.n - 1).1, clear * self.n as f32)
    }

    /// Entry into a slot means there is exactly one possible near hit:
    /// the exit from that slot, if it is still inside the depth slab.
    /// Consult a single aperture, independent of the number of battens.
    pub(super) fn first_hit(
        self,
        eye: Vec3,
        ray: Vec3,
        near: f32,
        far: f32,
        limit: f32,
    ) -> Option<f32> {
        let p = eye + near.max(0.) * ray;
        let i = ((p.x - self.left) / self.screen.pitch_m).floor() as usize;
        if i < self.n {
            let (lo, hi) = self.gap(i);
            if p.xy().cmpgt(lo).all() && p.xy().cmplt(hi).all() {
                let x = axis_interval(eye.x, ray.x, lo.x, hi.x)?.1;
                let y = axis_interval(eye.y, ray.y, lo.y, hi.y)?.1;
                let end = x.min(y);
                return (end > 1e-5 && end <= far && end < limit).then_some(end);
            }
        }
        if near > 1e-5 {
            return Some(near);
        }
        // Rare origins inside masonry (e.g. a contact probe) see the
        // closest return or exterior face, whichever comes first.
        let mut hit = far;
        if let Some((start, end)) =
            axis_interval(eye.y, ray.y, self.screen.bottom_m, self.screen.top_m)
        {
            for (lo, hi) in self.openings() {
                if let Some((a, b)) = axis_interval(eye.x, ray.x, lo.x, hi.x) {
                    let enter = a.max(start);
                    if enter > 1e-5 && enter <= b.min(end) {
                        hit = hit.min(enter);
                    }
                }
            }
        }
        (hit < limit).then_some(hit)
    }
}
