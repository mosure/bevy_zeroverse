//! A soft, body-derived envelope for cloth. All distances are rest-body metres.
//! Cross-sections bridge small anatomical depressions without imposing a box on
//! the chest. Smooth interpolation and shoulder/hem fades avoid offset ledges.
use bevy::prelude::*;

const SECTIONS: usize = 12;

pub(crate) struct TorsoFit {
    bottom: f32,
    top: f32,
    // Half width, front, back and distance from the centreline to the front support.
    sections: [Vec4; SECTIONS],
    suspended_front: bool,
    suspension: f32,
    support_y: f32,
    front_fall: Option<f32>,
    roundness: f32,
    drape: f32,
    ease: f32,
    taper: f32,
}

impl TorsoFit {
    pub fn new(vertices: &[&Vec3], waist: f32, shoulder: f32) -> Self {
        let bottom = waist - 0.06;
        let top = shoulder + 0.05;
        let step = (top - bottom) / (SECTIONS - 1) as f32;
        let mut sections = [Vec4::new(0.04, f32::INFINITY, f32::NEG_INFINITY, 0.); SECTIONS];
        for &&p in vertices {
            let near = ((p.y - bottom) / step).floor() as i32;
            for i in (near - 1).max(0)..=(near + 2).min(SECTIONS as i32 - 1) {
                if (p.y - (bottom + i as f32 * step)).abs() >= step * 1.8 {
                    continue;
                }
                let s = &mut sections[i as usize];
                s.x = s.x.max(p.x.abs());
                if p.z < s.y {
                    s.y = p.z;
                    s.w = p.x.abs();
                }
                s.z = s.z.max(p.z);
            }
        }
        // End sections can be above/below the torso rig's ownership boundary.
        for i in 0..SECTIONS {
            if !sections[i].is_finite() {
                sections[i] = (0..SECTIONS)
                    .filter(|&j| sections[j].is_finite())
                    .min_by_key(|&j| i.abs_diff(j))
                    .map(|j| sections[j])
                    .unwrap_or(Vec4::new(0.15, -0.08, 0.08, 0.04));
            }
        }
        // Locate the high point on the shaped upper torso before propagating
        // the support down the shirt. A lower abdominal profile is a different support.
        let support_index = (SECTIONS / 2..SECTIONS - 1)
            .min_by(|&a, &b| sections[a].y.total_cmp(&sections[b].y))
            .unwrap();
        let support_y = bottom + support_index as f32 * step;
        // Below the bust cloth hangs from its support instead of shrinking
        // into each rib/abdomen contour. A little taper retains a tailored hem.
        for i in (0..SECTIONS - 1).rev() {
            let hanging = sections[i + 1].y + step * 0.035;
            if hanging < sections[i].y {
                sections[i].y = hanging;
                sections[i].w = sections[i + 1].w;
            }
            sections[i].z = sections[i].z.max(sections[i + 1].z - step * 0.04);
        }
        for _ in 0..3 {
            let previous = sections;
            for i in 1..SECTIONS - 1 {
                sections[i] = previous[i - 1] * 0.25 + previous[i] * 0.5 + previous[i + 1] * 0.25;
            }
        }
        Self {
            bottom,
            top,
            sections,
            suspended_front: false,
            suspension: 0.,
            support_y,
            front_fall: None,
            roundness: 2.05,
            drape: 0.55,
            ease: 0.008,
            taper: 0.94,
        }
    }

    pub(in crate::scene::procedural_indoor::humans) fn front_half_width(&self, y: f32) -> f32 {
        let t =
            ((y - self.bottom) / (self.top - self.bottom)).clamp(0., 1.) * (SECTIONS - 1) as f32;
        let i = (t as usize).min(SECTIONS - 2);
        self.sections[i]
            .x
            .lerp(self.sections[i + 1].x, t - i as f32)
            * 0.85
    }

    pub fn with_program(mut self, program: &super::GarmentProgram, suspended_front: bool) -> Self {
        self.roundness = program.section_roundness;
        self.drape = program.drape;
        self.ease = program.torso_ease_m;
        self.taper = program.waist_taper;
        self.suspended_front = suspended_front;
        self.suspension = program.front_suspension.unwrap_or(0.);
        self.front_fall = program.front_fall;
        self
    }

    pub fn delta(&self, p: Vec3, waist: f32, shoulder: f32, neck: f32) -> Vec3 {
        let t = ((p.y - self.bottom) / (self.top - self.bottom)).clamp(0.0, 1.0)
            * (SECTIONS - 1) as f32;
        let i = (t.floor() as usize).min(SECTIONS - 2);
        // Catmull-Rom keeps both value and slope continuous between sections.
        let [a, b, c, d] =
            [i.saturating_sub(1), i, i + 1, (i + 2).min(SECTIONS - 1)].map(|j| self.sections[j]);
        let f = t - i as f32;
        let section = 0.5
            * (2.0 * b
                + (-a + c) * f
                + (2.0 * a - 5.0 * b + 4.0 * c - d) * f * f
                + (-a + 3.0 * b - 3.0 * c + d) * f * f * f);
        let center = (section.y + section.z) * 0.5;
        let height = smooth(waist, shoulder, p.y);
        let taper = self.taper.lerp(1., height);
        let radii = (Vec2::new(section.x * taper, (section.z - section.y) * 0.5)
            + Vec2::splat(self.ease * (1. - height * 0.5)))
        .max(Vec2::splat(0.025));
        let q = Vec2::new(p.x, p.z - center);
        let normalized = (q / (radii * 1.015)).abs();
        let radius = (normalized.x.powf(self.roundness) + normalized.y.powf(self.roundness))
            .powf(1.0 / self.roundness);
        let correction = if (0.1..1.).contains(&radius) {
            q * (radius.recip() - 1.)
        } else {
            Vec2::ZERO
        };
        // Saturate gradually instead of a hard 5 cm clamp. At the hem and
        // shoulder the fitted envelope fades into the original body's shell.
        let length = correction.length();
        let mut correction = correction * (0.09 / (0.09 + length));
        // A radial expansion alone retains the cleavage groove and makes a
        // shirt look painted onto the body. Bridge its supported front panel
        // in depth while keeping the side and shoulder fades smooth.
        let x = (p.x.abs() / radii.x).min(1.0);
        // A sewn front panel has continuous curvature across the chest. The
        // previous broad flat bridge created a box-like highlight plateau.
        let (front, compliance) = if self.suspended_front {
            // The fabric spans the two anterior supports. A shallow, curved sag
            // between them preserves the chest outline without tracing each breast.
            let support = (section.w / radii.x).clamp(0.10, 0.62);
            let flank = ((x - support) / (1. - support)).max(0.);
            let sag =
                (0.002 + 0.008 * (1. - self.drape)) * (1. - (x / support).min(1.).powi(2)).powi(2);
            (
                center - radii.y * (1. - (flank * 0.96).powi(2)).max(0.).sqrt() + sag,
                0.18,
            )
        } else {
            (
                center - radii.y * (1. - (x * 0.96).powi(2)).max(0.).sqrt(),
                0.075,
            )
        };
        let bridge = -(p.z - front).max(0.0);
        let front_mask = 1. - smooth(center - 0.025, center + 0.025, p.z);
        let stretch = compliance / (compliance - bridge);
        // Loose woven panels hang from the forward support well below the
        // chest. Retain some curvature in jersey and ease back into the
        // anatomical surface at the side, shoulder and hem. Both mappings
        // are monotone in depth, including the underside of the support.
        let follow = if self.suspension > 0. {
            stretch.lerp(0.85 / (0.85 - bridge), self.suspension)
        } else {
            stretch
        };
        correction.y = correction.y.min(bridge * follow * front_mask);
        let mask = smooth(waist, waist + 0.08, p.y)
            * (1.0 - smooth(shoulder - 0.045, neck - 0.005, p.y))
            * (1.0 - smooth(radii.x * 0.84, radii.x * 1.16, p.x.abs()));
        let mut delta =
            Vec3::new(correction.x, 0., correction.y) * mask * (0.70 + self.drape * 0.30);
        if let Some(fall) = self.front_fall {
            // Unfold the underside onto a hanging piece of fabric. Depth
            // correction alone compresses the skin's returning fold into a
            // narrow, downward-facing crease even under a loose shirt.
            // Spread the return to the waistband across the lower torso.
            // Ending the extra projection with the short hem fade alone
            // transfers the crease from the underbust to the stomach.
            let span = shoulder - waist;
            let waist_release = smooth(waist + span * 0.24, waist + span * 0.64, p.y);
            // The side seam and armhole anchor the fabric when an arm passes
            // the ribs. Only the unsupported panel between them can hang.
            let panel = front_mask * (1. - smooth(0.36, 0.82, x));
            let hang = mask
                * panel
                * waist_release
                * (1. - smooth(self.support_y, self.support_y + 0.065, p.y));
            let gap = -bridge;
            delta.y -= hang * fall * gap / (1. + gap / 0.062);
            let following = 0.92 + 0.075 * self.suspension;
            // Cloth can unfold vertically without adding an equal volume to
            // the chest. Limit the extra horizontal stand-off by this cut's ease.
            let extra = (delta.z - bridge * following).max(0.);
            delta.z -= hang * extra * self.ease / (self.ease + extra).max(1e-6);
        }
        delta
    }
}

pub(in crate::scene::procedural_indoor::humans) fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suspended_front_spans_anatomical_recesses_without_lifting_bare_shoulders() {
        let mut pts = Vec::new();
        for row in 0..35 {
            for col in -18..=18 {
                let x = col as f32 * 0.01;
                let y = 0.88 + row as f32 * 0.018;
                let depth = -0.088 - 0.057 * (-((x.abs() - 0.075) / 0.032).powi(2)).exp();
                pts.extend([Vec3::new(x, y, depth), Vec3::new(x, y, 0.11)]);
            }
        }
        let refs: Vec<_> = pts.iter().collect();
        let program = super::super::GarmentProgram::default();
        let control = TorsoFit::new(&refs, 1., 1.4).with_program(&program, false);
        let panel = TorsoFit::new(&refs, 1., 1.4).with_program(&program, true);
        let p = Vec3::new(0., 1.21, -0.088);
        let old = control.delta(p, 1., 1.4, 1.50);
        let new = panel.delta(p, 1., 1.4, 1.50);
        assert!(
            new.z < old.z - 0.003 && new.z > -0.075,
            "old {old:?}, new {new:?}"
        );
        let mut loose = program.clone();
        loose.front_suspension = Some(0.94);
        let loose_fit = TorsoFit::new(&refs, 1., 1.4).with_program(&loose, true);
        let relaxed = loose_fit.delta(p, 1., 1.4, 1.50);
        assert!(
            relaxed.z < new.z - 0.005 && relaxed.z > -0.075,
            "{new:?} {relaxed:?}"
        );
        let support = Vec3::new(0.075, p.y, -0.145);
        assert!(
            (loose_fit.delta(support, 1., 1.4, 1.50) - panel.delta(support, 1., 1.4, 1.50))
                .length()
                < 0.002
        );
        assert_eq!(panel.delta(p.with_y(1.51), 1., 1.4, 1.50), Vec3::ZERO);
        let side = p.with_x(0.30);
        assert_eq!(panel.delta(side, 1., 1.4, 1.50), Vec3::ZERO);
    }

    #[test]
    fn fitted_cloth_has_no_chest_or_hem_ledge() {
        let points: Vec<_> = (0..30)
            .flat_map(|y| {
                (0..32).map(move |a| {
                    let angle = a as f32 * std::f32::consts::TAU / 32.0;
                    Vec3::new(
                        angle.cos() * 0.22,
                        0.9 + y as f32 * 0.02,
                        angle.sin() * 0.12,
                    )
                })
            })
            .collect();
        let fit = TorsoFit::new(&points.iter().collect::<Vec<_>>(), 1.0, 1.4);
        let mut last = Vec3::ZERO;
        let mut max_delta: f32 = 0.0;
        for i in 0..800 {
            let p = Vec3::new(0.05, 0.8 + i as f32 * 0.001, -0.085);
            let d = fit.delta(p, 1.0, 1.4, 1.5);
            assert!(d.is_finite() && d.length() < 0.09);
            assert!((d - last).length() < 0.0015, "cloth discontinuity at {p:?}");
            max_delta = max_delta.max(d.length());
            last = d;
        }
        assert!(
            max_delta > 0.009,
            "fit must still bridge anatomical grooves"
        );
        let program = super::super::GarmentProgram {
            front_suspension: Some(0.88),
            front_fall: Some(1.4),
            ..Default::default()
        };
        let fit = fit.with_program(&program, true);
        let mut last = Vec3::ZERO;
        let mut drop = 0.0_f32;
        for i in 0..800 {
            let p = Vec3::new(0.05, 0.8 + i as f32 * 0.001, -0.085);
            let d = fit.delta(p, 1., 1.4, 1.5);
            assert!(d.is_finite() && d.length() < 0.09);
            assert!(
                (d - last).length() < 0.0015,
                "suspended discontinuity at {p:?}"
            );
            assert_eq!(fit.delta(p.with_z(0.085), 1., 1.4, 1.5).y, 0.);
            drop = drop.min(d.y);
            last = d;
        }
        assert!(drop < -0.015 && drop > -0.055, "front fall {drop} m");
        let snug = fit.with_program(
            &super::super::GarmentProgram {
                torso_ease_m: 0.,
                ..program
            },
            true,
        );
        assert!(snug
            .delta(Vec3::new(0., 1.18, -0.16), 1., 1.4, 1.5)
            .is_finite());
    }
}
