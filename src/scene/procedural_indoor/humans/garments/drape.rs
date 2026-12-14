//! Bounded local crease fields around sewn hems and bending joints. This is a
//! rest garment approximation, not a cloth simulation; playback skins it once.
use super::super::{stream, IndoorHuman};
use bevy::prelude::*;
use rand::Rng;

// Cloth pools just above the lap or tucked hem. Fit broad curved ridges
// to the span of the panel. The pose is read once at bind, so moving
// arms do not resample the pattern or slide the weave across the chest.
struct Gather {
    waist: f32,
    chest: f32,
    center_z: f32,
    apex: f32,
    drift: f32,
    curve: f32,
    side: f32,
    width: f32,
    relief: f32,
    spacing: f32,
    companion: f32,
}

impl Gather {
    fn fit(h: &IndoorHuman, waist: f32, chest: f32, center_z: f32) -> Option<Self> {
        let cut = &h.appearance.as_ref()?.garment;
        let room = cut.waist_slack_m?;
        let posture = h.pose_program.as_ref()?;
        let mut r = stream(h.seed, u64::from_le_bytes(*b"FoldLine"));
        let rise = cut.tuck.map_or(0., |t| t.rise_m);
        let base = waist + rise;
        let span = chest - base;
        if span < 0.12 {
            return None;
        }
        let lift = (posture.arm_elevation[1] - posture.arm_elevation[0]).clamp(-1.5, 1.5);
        let bias = 0.063 * lift + 0.15 * posture.torso_twist - posture.lean.x;
        let compressed = if h.pose.seated() { 0.82 } else { 0.43 };
        let width = r.random_range(0.028..0.043_f32).min(span * 0.23);
        Some(Self {
            waist: base,
            chest,
            center_z,
            apex: base + span * r.random_range(0.21..0.49),
            drift: bias + r.random_range(-0.15..0.15),
            curve: r.random_range(0.16..1.64),
            side: r.random_range(-0.092..0.092),
            width,
            relief: room * (compressed - 1.1 * posture.lean.y).clamp(0.18, 1.),
            spacing: r.random_range(1.65..2.37) * width,
            companion: if r.random_bool(0.65) {
                r.random_range(0.36..0.84)
            } else {
                0.
            },
        })
    }

    fn offset(&self, p: Vec3) -> f32 {
        if p.y <= self.waist || p.y >= self.chest || p.z >= self.center_z || p.x.abs() >= 0.20 {
            return 0.;
        }
        let fade = |t: f32| {
            let v = t.clamp(0., 1.);
            v * v * (3. - 2. * v)
        };
        let d = p.y - self.apex - p.x * (self.drift + self.curve * p.x);
        let band = |t: f32| {
            let x2 = (t * 0.55).powi(2);
            (1. - x2).max(0.).powi(3) * (1. - 6. * x2)
        };
        let envelope = fade((self.center_z - p.z) / 0.07)
            * fade((0.20 - p.x.abs()) / 0.09)
            * fade((p.y - self.waist) / 0.036)
            * fade((self.chest - p.y) / 0.055);
        let side = ((p.x - self.side) / 0.235).powi(2);
        let high = band((d - self.spacing + self.side * p.x) / self.width);
        let low = band(d / self.width);
        (low + self.companion * high) * (1. - side).max(0.) * envelope * self.relief
    }
}

struct Crease {
    centre: Vec3,
    along: Vec3,
    across: Vec3,
    length: f32,
    width: f32,
    amplitude: f32,
}
pub(in crate::scene::procedural_indoor::humans) struct Drape {
    folds: Vec<Crease>,
    gather: Option<Gather>,
}
impl Drape {
    pub fn new(
        h: &IndoorHuman,
        waist: f32,
        chest: f32,
        depth: [f32; 2],
        joints: [Vec3; 4],
    ) -> Self {
        let mut rng = stream(h.seed, 0x435245415345);
        let amplitude = h.appearance.as_ref().map_or(0.0015, |a| a.fold_amplitude);
        let scale = h
            .appearance
            .as_ref()
            .map_or(1.0, |a| (45.0 / a.fold_frequency).clamp(0.65, 1.6));
        let mut folds = Vec::with_capacity(20);
        for i in 0..20 {
            let (centre, along, across) = if i < 8 {
                let front = i % 2;
                let centre = Vec3::new(
                    rng.random_range(-0.14..0.14),
                    waist + (chest - waist) * rng.random_range(0.02..0.55),
                    depth[front],
                );
                let angle: f32 = rng.random_range(-0.8..0.8);
                (
                    centre,
                    Vec3::new(angle.sin(), angle.cos(), 0.0),
                    Vec3::new(angle.cos(), -angle.sin(), 0.0),
                )
            } else {
                let joint = joints[(i - 8) / 3];
                let angle: f32 = rng.random_range(0.0..std::f32::consts::TAU);
                let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
                (
                    joint
                        + radial * rng.random_range(0.035..0.065)
                        + Vec3::Y * rng.random_range(-0.05..0.05),
                    radial.cross(Vec3::Y),
                    Vec3::Y,
                )
            };
            folds.push(Crease {
                centre,
                along,
                across,
                length: rng.random_range(0.035..0.11) * scale.sqrt(),
                width: rng.random_range(0.006..0.016) * scale,
                amplitude: amplitude * rng.random_range(0.35..1.1),
            });
        }
        Self {
            folds,
            gather: Gather::fit(h, waist, chest, (depth[0] + depth[1]) * 0.5),
        }
    }
    pub fn offset(&self, p: Vec3) -> f32 {
        let mut sum = 0.0;
        for fold in &self.folds {
            let d = p - fold.centre;
            if d.length_squared() > 0.035 {
                continue;
            }
            let a = d.dot(fold.along) / fold.length;
            let b = d.dot(fold.across) / fold.width;
            let n = d.dot(fold.along.cross(fold.across)) / 0.035;
            let radius = a * a + b * b + n * n;
            if radius < 12.0 {
                sum += fold.amplitude * (-radius).exp() * (1.0 - 2.0 * b * b);
            }
        }
        if let Some(gather) = &self.gather {
            sum += gather.offset(p);
        }
        sum.clamp(-0.005, 0.006)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_creases_are_bounded_and_do_not_deform_uncovered_hands() {
        let h = super::super::super::sample_person(
            6,
            0,
            Vec3::ZERO,
            0.0,
            super::super::super::HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let fold = Drape::new(&h, 0.9, 1.3, [-0.12, 0.12], [Vec3::new(0.5, 1.1, 0.0); 4]);
        for i in 0..500 {
            let p = Vec3::new(i as f32 * 0.001 - 0.25, 0.98, -0.12);
            assert!((-0.005..=0.006).contains(&fold.offset(p)));
            assert!((fold.offset(p + Vec3::X * 0.0001) - fold.offset(p)).abs() < 0.00015);
        }
        assert_eq!(fold.offset(Vec3::new(0.8, 0.5, 0.0)), 0.0);
    }

    #[test]
    fn shaped_folds_respond_to_sitting_and_tuck_without_rippling_the_hem() {
        use super::super::super::{sample_person, HumanPoseKind};
        let mut strong = 0;
        let mut quiet = 0;
        let mut tucked = 0;
        for seed in 0..64 {
            let person = |pose: HumanPoseKind| {
                sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    pose,
                    pose.seated().then_some(0),
                    false,
                )
            };
            let mut h = person(HumanPoseKind::SeatedWorking);
            let gather = |h: &IndoorHuman| Gather::fit(h, 1., 1.38, 0.).unwrap();
            let seated = gather(&h);
            let standing = gather(&person(HumanPoseKind::StandingRelaxed));
            assert!(standing.relief < seated.relief);
            let mut peak = 0_f32;
            for i in -8..=8 {
                let x = i as f32 * 0.025;
                assert_eq!(seated.offset(Vec3::new(x, seated.waist, -0.12)), 0.);
                assert_eq!(seated.offset(Vec3::new(x, 1.11, 0.1)), 0.);
                let mut previous = 0.;
                for j in 0..85 {
                    let p = Vec3::new(x, 1. + j as f32 * 0.005, -0.105);
                    let d = seated.offset(p);
                    assert!(d.is_finite() && (d - previous).abs() < 0.003);
                    previous = d;
                    peak = peak.max(d);
                }
            }
            strong += usize::from(peak > 0.003);
            quiet += usize::from(peak < 0.002);
            tucked += usize::from(seated.waist > 1.);
            let g = &mut h.appearance.as_mut().unwrap().garment;
            g.waist_slack_m = None;
            let value = serde_json::to_value(&*g).unwrap();
            assert!(value.get("waist_slack_m").is_none());
            assert!(Gather::fit(&h, 1., 1.38, 0.).is_none());
        }
        eprintln!(
            "64 seated adults, folds below 2 mm {quiet}, above 3 mm {strong}, tucked {tucked}"
        );
        assert!(quiet > 4 && strong > 4 && tucked > 4);
    }
}
