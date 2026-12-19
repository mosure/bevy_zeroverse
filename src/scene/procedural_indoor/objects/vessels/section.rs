//! Fitted cross sections for open vessels. The floor, outer wall and painting
//! share the same sampled heights. The finish never changes the silhouette.
use super::*;

pub(super) const MAX_RINGS: usize = 2 + 4 * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Form {
    Bottle,
    Column,
    Bud,
    DoubleGourd,
    Ovoid,
    Trumpet,
    Coupe,
    Flared,
    Incurved,
    Carinated,
    Ramekin,
    Footed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Outline {
    Round,
    Oval,
    SoftSquare,
    Faceted,
    Fluted,
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Section {
    pub form: Form,
    pub outline: Outline,
    pub axes: Vec2,
    pub sides: u32,
    pub exponent: f32,
    pub wall_m: f32,
    pub floor_m: f32,
    pub lip_m: f32,
    pub radius_m: f32,
    /// Height and radius fractions relative to the wall below the rolled lip.
    knots: [(f32, f32); 6],
}

impl Section {
    pub(crate) fn sample(o: &IndoorObject, p: &VesselProgram) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"KilnForm"));
        let bowl = o.kind == ObjectKind::Bowl;
        let radius_m = o.size.x.min(o.size.z) * 0.47;
        let h = o.size.y;
        let wall_m = (p.wall_fraction * radius_m)
            .clamp(0.0021, 0.0068)
            .min(h * 0.115);
        let lip_m = (wall_m * p.lip_rounding).min(0.048 * h);
        let floor_m = (p.foot_recess_m + wall_m * 0.94).min(0.20 * (h - lip_m));
        let floor = floor_m / (h - lip_m);
        let outline = if p.relief > 0. {
            Outline::Fluted
        } else {
            match r.random_range(0..100) {
                0..=41 => Outline::Round,
                42..=65 => Outline::Oval,
                66..=83 => Outline::SoftSquare,
                _ => Outline::Faceted,
            }
        };
        let elongated = match outline {
            Outline::Oval => true,
            Outline::Round => false,
            _ => r.random_bool(if bowl { 0.36 } else { 0.21 }),
        };
        let mut axes = Vec2::ONE;
        if elongated {
            let minor = r.random_range(if bowl { 0.62..0.91 } else { 0.71..0.93 });
            axes[usize::from(r.random_bool(0.5))] = minor;
        }
        let exponent = if outline == Outline::SoftSquare {
            r.random_range(2.8..4.8)
        } else {
            2.
        };
        let sides = match outline {
            Outline::Faceted => 2 * r.random_range(4..=8),
            Outline::Fluted => ((48 + p.flutes / 2) / p.flutes).max(4) * p.flutes,
            _ => 32,
        };
        let (form, knots) = if bowl {
            bowl_profile(p, floor)
        } else {
            vase_profile(p, floor, radius_m, h - lip_m, &mut r)
        };
        Self {
            form,
            outline,
            axes,
            sides,
            exponent,
            wall_m,
            floor_m,
            lip_m,
            radius_m,
            knots,
        }
    }

    pub(super) fn ring(&self, p: &VesselProgram) -> RevolvedOutline {
        match self.outline {
            Outline::Faceted => RevolvedOutline::polygon(self.sides).scaled(self.axes),
            Outline::SoftSquare => {
                let section = RevolvedOutline::superellipse(self.sides, self.exponent, self.axes);
                // Rounded corners must still fit the admitted circular footprint.
                let reach = section
                    .meridians()
                    .map(|(q, _, _)| q.length_squared())
                    .fold(1., f32::max);
                section.scaled(Vec2::splat(reach.sqrt().recip()))
            }
            _ => {
                let ring = RevolvedOutline::round(self.sides, p.relief, p.flutes);
                if self.axes == Vec2::ONE {
                    ring
                } else {
                    ring.scaled(self.axes)
                }
            }
        }
    }

    /// Retain every control point. Straight walls need a single strip;
    /// add intermediate rings where the curve departs from the chord.
    pub(super) fn outside(&self, height: f32) -> Vec<(f32, f32)> {
        let wall_top = height - self.lip_m;
        let mut outer = Vec::with_capacity(MAX_RINGS);
        outer.push((self.radius_m * self.knots[0].1, 0.));
        outer.push((self.radius_m * self.knots[1].1, self.floor_m));
        let samples = if self.sides > 96 { 3 } else { 4 };
        for pair in self.knots[1..].windows(2) {
            let (a, r) = pair[0];
            let (b, s) = pair[1];
            let mut points = [(0., 0.); 3];
            let mut error = 0_f32;
            for (i, pt) in points[..samples - 1].iter_mut().enumerate() {
                let u = (i + 1) as f32 / samples as f32;
                let t = a + u * (b - a);
                let value = profile_radius(&self.knots, t);
                error = error.max((value - r - u * (s - r)).abs());
                *pt = (self.radius_m * value, wall_top * t);
            }
            if error > 0.003 {
                outer.extend_from_slice(&points[..samples - 1]);
            }
            outer.push((self.radius_m * s, wall_top * b));
        }
        outer
    }
}

fn vase_profile(
    p: &VesselProgram,
    floor: f32,
    radius: f32,
    height: f32,
    rng: &mut impl Rng,
) -> (Form, [(f32, f32); 6]) {
    let full = p.belly;
    let shoulder = p.shoulder_height;
    // Two spans join the widest point to the neck. Allow more height for
    // that turn on squat shelf vessels, without piling draws at the limit.
    let span = (0.34 * radius / height).clamp(0.12, 0.26);
    let belly = 0.24 + (p.belly_height - 0.24) * ((shoulder - span - 0.24) / 0.34).min(1.);
    let bore = (0.008 / radius).clamp(0.19, 0.29);
    let neck = bore + (p.neck - 0.19) * ((0.68 - bore) / 0.49);
    let mouth = (neck * p.mouth).clamp(0.23, 0.94);
    let mid = (belly + shoulder) * 0.5;
    let (form, foot, low, high, collar, lip) = match p.profile {
        0 => (Form::Bottle, p.foot, full, full, neck, mouth),
        1 => {
            // A broad foot can run almost straight up. A smaller one can
            // taper over more of the height before reaching the same width.
            let base = full * foot_between(p, 0.60, 0.94);
            let start = base * 1.04;
            (
                Form::Column,
                base,
                start + (full - start) * rng.random_range(0.34..0.96),
                full,
                full * (0.69 + 0.45 * neck),
                full * (0.46 + 0.41 * p.mouth),
            )
        }
        2 => (
            Form::Bud,
            foot_between(p, 0.32, 0.53),
            full * 0.84,
            full * 0.72,
            0.18 + 0.24 * neck,
            0.19 + 0.25 * mouth,
        ),
        3 => (
            Form::DoubleGourd,
            p.foot,
            full,
            0.31 + 0.41 * neck,
            full * 0.82,
            mouth.min(0.62),
        ),
        4 => {
            // Vary how early the lower wall fills out and how far the
            // shoulder rolls back in. Keep the belly widest on both sides.
            let base = full * foot_between(p, 0.40, 0.75);
            let start = base * 1.04;
            let rim = full * (0.29 + 0.61 * neck);
            (
                Form::Ovoid,
                base,
                start + (full - start) * rng.random_range(0.36..0.94),
                full,
                rim + (full - rim) * rng.random_range(0.34..0.91),
                rim,
            )
        }
        _ => (
            Form::Trumpet,
            p.foot,
            full * 0.86,
            0.30 + 0.34 * neck,
            0.36 + 0.38 * neck,
            p.bowl_mouth,
        ),
    };
    (
        form,
        [
            (0., foot),
            (floor, foot * 1.04),
            (belly, low),
            (mid, high),
            (shoulder, collar),
            (1., lip),
        ],
    )
}

// Remap the stock draw into each design's bearing range. Clipping it to
// the range gives many pieces exactly the same foot diameter.
fn foot_between(p: &VesselProgram, min: f32, max: f32) -> f32 {
    min + (max - min) * ((p.foot - 0.32) / 0.40)
}

fn bowl_profile(p: &VesselProgram, floor: f32) -> (Form, [(f32, f32); 6]) {
    let lip = p.bowl_mouth;
    let rise = (p.bowl_rise - 0.62) / 1.98;
    let low = 0.26 + 0.14 * rise;
    let mid = 0.46 + 0.14 * rise;
    let high = p.shoulder_height;
    let (form, foot, a, b, c, mouth) = match p.profile {
        0 => (
            Form::Coupe,
            foot_between(p, 0.32, 0.60),
            0.55,
            0.83,
            0.96,
            1.,
        ),
        1 => (
            Form::Flared,
            foot_between(p, 0.32, 0.63),
            0.27,
            0.53,
            0.82,
            1.,
        ),
        2 => (
            Form::Incurved,
            foot_between(p, 0.32, 0.56),
            0.61,
            0.91,
            1.,
            0.68 + 0.24 * rise,
        ),
        3 => (
            Form::Carinated,
            foot_between(p, 0.32, 0.55),
            0.32,
            0.84,
            0.86,
            1.,
        ),
        4 => (
            Form::Ramekin,
            lip * (0.67 + 0.16 * rise),
            0.67,
            0.80,
            0.92,
            1.,
        ),
        _ => (Form::Footed, p.foot * 0.78, 0.05, 0.64, 0.91, 1.),
    };
    let at = |u| foot + (lip - foot) * u;
    (
        form,
        [
            (0., foot),
            (floor, foot),
            (low, at(a)),
            (mid, at(b)),
            (high, at(c)),
            (1., at(mouth)),
        ],
    )
}

/// Painted profiles follow the installed vessel as seen from the easel.
/// This is evaluated only when an artist has a vessel as their subject.
pub(crate) struct Study {
    rows: Vec<(f32, f32)>,
    pub width: f32,
    pub depth_ratio: f32,
    pub opening: f32,
}

impl Study {
    pub(crate) fn new(o: &IndoorObject, p: &VesselProgram, eye: Vec3) -> Self {
        let cut = Section::sample(o, p);
        let ring = cut.ring(p);
        let ray = o.transform().rotation.inverse() * (eye - o.position);
        let forward = ray.xz().normalize_or(Vec2::Y);
        let span = |axis| {
            let (lo, hi) = ring.projected_range(axis);
            (hi - lo) * 0.5
        };
        let width = span(forward.perp());
        let profile = cut.shell(o.size.y, p, &ring).profile;
        let top = profile
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        let first = profile.iter().rposition(|v| v.1 == 0.).unwrap();
        let opening = profile[top + 2].0 / profile[top - 2].0;
        let rows = profile[first..=top]
            .iter()
            .map(|&(r, y)| (r / cut.radius_m, y / o.size.y))
            .collect();
        Self {
            rows,
            width,
            depth_ratio: span(forward) / width,
            opening,
        }
    }

    pub(crate) fn radius(&self, t: f32) -> f32 {
        let i = self
            .rows
            .partition_point(|&(_, y)| y < t)
            .clamp(1, self.rows.len() - 1);
        let (a, y) = self.rows[i - 1];
        let (b, z) = self.rows[i];
        a + (b - a) * ((t - y) / (z - y)).clamp(0., 1.)
    }
}
