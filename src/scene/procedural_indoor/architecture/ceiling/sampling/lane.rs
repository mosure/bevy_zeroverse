use super::*;
use crate::scene::procedural_indoor::envelope::polygon;

/// A strip across one occupied bay. Project obstacles onto the run axis so a
/// single light, column or notch shortens the duct at the obstacle itself.
pub(super) struct Lane {
    pub axis: usize,
    pub at: f32,
    pub width: f32,
    pub span: Vec2,
}

impl Lane {
    pub fn clear_span(
        &self,
        scene: &IndoorManifest,
        reserved: &Reservations,
        frame: &[(Vec3, Vec3)],
        clearance_height: f32,
        installed: impl Iterator<Item = (Vec3, Vec3)>,
        cuts: &mut Vec<Vec2>,
    ) -> Vec2 {
        let axis = self.axis;
        let across = 1 - axis;
        cuts.clear();
        let mut exclude = |lo: Vec2, hi: Vec2, pad: f32| {
            if lo[across] <= self.at + self.width * 0.5 + pad
                && hi[across] >= self.at - self.width * 0.5 - pad
            {
                cuts.push(Vec2::new(lo[axis] - pad, hi[axis] + pad));
            }
        };
        for (lo, hi) in reserved
            .fixtures
            .iter()
            .chain(&reserved.structure)
            .chain(&reserved.partitions)
            .copied()
            .chain(installed)
        {
            if hi.y >= MIN_HEADROOM_M {
                exclude(lo.xz(), hi.xz(), 0.045);
            }
        }
        // Deeper crossing members can be passed underneath in a tall room.
        // In a low room route beside them to preserve the occupied headroom.
        for &(lo, hi) in frame {
            if lo.y < clearance_height {
                exclude(lo.xz(), hi.xz(), 0.015);
            }
        }
        if let Some(mezz) = scene.envelope.as_ref().and_then(|e| e.mezzanine.as_ref()) {
            exclude(mezz.deck.min, mezz.deck.max, 0.025);
        }
        let Some(e) = &scene.envelope else {
            cuts.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
            return polygon::widest_clear_span(self.span, cuts);
        };
        // Clip sloping and re-entrant wall edges against the full width of the
        // strip. The centerline alone can fit while a duct corner cuts a wall.
        let reach = self.width * 0.5 + 0.25;
        for (a, b) in polygon::edges(&e.footprint) {
            if a[across].min(b[across]) > self.at + reach
                || a[across].max(b[across]) < self.at - reach
            {
                continue;
            }
            let delta = b - a;
            let (p, q) = if delta[across].abs() > 1e-6 {
                let k = |edge: f32| {
                    a[axis] + delta[axis] * ((edge - a[across]) / delta[across]).clamp(0., 1.)
                };
                (k(self.at - reach), k(self.at + reach))
            } else {
                (a[axis], b[axis])
            };
            cuts.push(Vec2::new(p.min(q) - 0.25, p.max(q) + 0.25));
        }
        cuts.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        polygon::line_intervals(&e.footprint, across, self.at)
            .into_iter()
            .filter_map(|(a, b)| {
                let span = Vec2::new(a.max(self.span.x), b.min(self.span.y));
                (span.x < span.y).then(|| polygon::widest_clear_span(span, cuts))
            })
            .max_by(|a, b| (a.y - a.x).total_cmp(&(b.y - b.x)))
            .unwrap_or(Vec2::splat(self.span.x))
    }
}
