//! A lift cord picks up blades from below. The suspended portion remains on its
//! ladder pitch and the picked-up blades nest on the moving bottom rail.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SlatStock {
    pub depth_m: f32,
    pub thickness_m: f32,
    pub crown_m: f32,
    pub nesting_gap_m: f32,
}

impl SlatStock {
    pub(super) fn sample(r: &mut impl Rng, material: Surface) -> Self {
        let (depth_m, thickness_m, crown_ratio) = match material {
            Surface::Metal => {
                let depth = if r.random_bool(0.43) {
                    r.random_range(0.024..0.031)
                } else {
                    r.random_range(0.044..0.055)
                };
                (
                    depth,
                    r.random_range(0.00030..0.00065),
                    r.random_range(0.036..0.065),
                )
            }
            Surface::WoodEdge => (
                r.random_range(0.045..0.065),
                r.random_range(0.0026..0.0042),
                r.random_range(0.001..0.008),
            ),
            _ => (
                r.random_range(0.036..0.064),
                r.random_range(0.0015..0.0036),
                r.random_range(0.010..0.038),
            ),
        };
        Self {
            depth_m,
            thickness_m,
            crown_m: depth_m * crown_ratio,
            nesting_gap_m: r.random_range(0.00025..0.00075),
        }
    }

    pub(super) fn valid(self, pitch: f32) -> bool {
        (0.80..=1.06).contains(&(pitch / self.depth_m))
            && self.packed_pitch(1.2) < pitch
            && (0.023..=0.066).contains(&self.depth_m)
            && (0.00025..=0.0045).contains(&self.thickness_m)
            && (0.0..=self.depth_m * 0.066).contains(&self.crown_m)
            && (0.0002..=0.0008).contains(&self.nesting_gap_m)
    }

    fn packed_pitch(self, tilt: f32) -> f32 {
        let (sin, cos) = tilt.sin_cos();
        // Minimum clearance between two parallel curved shells, measured
        // vertically at a *common depth*, including the steepest blade edge.
        let slope = 4. * self.crown_m / self.depth_m;
        (self.thickness_m + self.nesting_gap_m) / (cos - slope * sin.abs()).max(0.1)
    }

    pub(super) fn layout(
        self,
        height: f32,
        ladder_pitch: f32,
        coverage: f32,
        tilt: f32,
    ) -> SlatLayout {
        let count = (height / ladder_pitch).floor().clamp(2., 80.) as usize;
        let pitch = height / count as f32;
        let (sin, cos) = tilt.sin_cos();
        let packed = self.packed_pitch(tilt);
        let mut top = f32::NEG_INFINITY;
        let mut bottom = f32::INFINITY;
        for i in 0..=6 {
            let v = i as f32 / 6. - 0.5;
            let y = v * self.depth_m * sin + self.crown_m * (1. - 4. * v * v) * cos;
            top = top.max(y + self.thickness_m * 0.5 * cos);
            bottom = bottom.min(y - self.thickness_m * 0.5 * cos);
        }
        SlatLayout {
            count,
            pitch,
            packed,
            suspended: (count - 1) as f32 * coverage,
            top,
            bottom,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SlatLayout {
    pub count: usize,
    pitch: f32,
    packed: f32,
    suspended: f32,
    pub top: f32,
    pub bottom: f32,
}

impl SlatLayout {
    pub fn drop_at(self, i: usize) -> f32 {
        let n = i as f32;
        n.min(self.suspended) * (self.pitch - self.packed) + n * self.packed
    }

    pub fn blocked_height(self) -> f32 {
        let silhouette = self.top - self.bottom;
        let full = self.suspended.floor();
        let fraction = self.suspended - full;
        let gaps = (self.count - 1) as f32;
        let transition = if full < gaps { 1. } else { 0. };
        silhouette
            + full * self.pitch.min(silhouette)
            + transition * (self.packed + fraction * (self.pitch - self.packed)).min(silhouette)
            + (gaps - full - transition) * self.packed.min(silhouette)
    }

    /// Project the hanging blades and the nested stack through a span of
    /// glass. Coordinates are measured down from the top of the first blade.
    fn covered(self, lo: f32, hi: f32) -> f32 {
        let width = self.top - self.bottom;
        let hanging = self.suspended.floor() as usize + 1;
        let stack = self.count - hanging;
        if stack == 0 {
            return covered_span(0., hanging, self.pitch, width, lo, hi);
        }
        let first = self.drop_at(hanging);
        // Split between silhouettes so a touching blade is counted only once.
        let split = (self.drop_at(hanging - 1) + first + width) * 0.5;
        covered_span(0., hanging, self.pitch, width, lo, hi.min(split))
            + covered_span(first, stack, self.packed, width, lo.max(split), hi)
    }
}

/// Length of a clipped union of equally spaced intervals, in constant time.
pub(super) fn covered_span(
    start: f32,
    count: usize,
    pitch: f32,
    width: f32,
    lo: f32,
    hi: f32,
) -> f32 {
    if count == 0 || lo >= hi {
        return 0.;
    }
    let extent = (count - 1) as f32 * pitch + width;
    let prefix = |x: f32| {
        let t = (x - start).clamp(0., extent);
        if width >= pitch {
            return t;
        }
        let k = (t / pitch).floor().min((count - 1) as f32);
        k * width + (t - k * pitch).min(width)
    };
    prefix(hi) - prefix(lo)
}

pub(crate) fn visible_area(f: &Facade, o: &WindowOpening, draw: f32) -> Option<f32> {
    let p = f
        .treatment
        .as_ref()
        .filter(|p| f.shade == Shade::Venetian && p.tilt_spread_rad.is_some())?;
    let l = p.slats?.layout(
        o.max.y - o.min.y - 0.123,
        p.slat_pitch,
        draw,
        f.shade_tilt_at(o),
    );
    let top = o.max.y - 0.014 - super::mesh::RAIL_DROP - 0.002;
    let rail_top = top - l.drop_at(l.count - 1) - (l.top - l.bottom) - 0.0005;
    Some(super::super::pane::visible_pane_area_with(
        f,
        o,
        |lo, hi| {
            let overlap = |start: f32, end: f32| (hi.y.min(end) - lo.y.max(start)).max(0.);
            let width =
                |inset: f32| (hi.x.min(o.max.x - inset) - lo.x.max(o.min.x + inset)).max(0.);
            width(0.033) * (l.covered(top - hi.y, top - lo.y) + overlap(rail_top - 0.014, rail_top))
                + width(0.014) * overlap(o.max.y - 0.061, o.max.y - 0.019)
        },
    ))
}

/// Full-aperture approximation used by archived horizontal blinds.
pub(crate) fn clear_fraction(f: &Facade, span: Vec2, coverage: f32) -> Option<f32> {
    let p = f.treatment.as_ref()?;
    let stock = p.slats?;
    if f.shade != Shade::Venetian {
        return None;
    }
    let tilt = f.shade_tilt.clamp(-1.2, 1.2) * coverage.sqrt();
    let layout = stock.layout(span.y - 0.028 - 0.095, p.slat_pitch, coverage, tilt);
    // Header and rail have disjoint silhouettes. The two thin lift ladders
    // have negligible area in this room-average frontal daylight estimate.
    let blocked = (span.x - 0.066) * (layout.blocked_height() + 0.014) + (span.x - 0.028) * 0.042;
    Some((1. - blocked / span.element_product()).clamp(0., 1.))
}
