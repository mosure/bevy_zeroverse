//! Seeded adult Anny shape controls, resolved without loading the body model.
//! Stature is metric; the remaining axes are interpolation anchors, not BMI,
//! physical ages or demographic labels.
use super::{stream, IndoorHuman};
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Segment lengths are specified in metres at 1.75 m stature. Both sides of
/// the body share the same proportions across gestures and contact solves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LimbProportions {
    pub upper_arm_offset: f32,
    pub thigh_offset: f32,
    /// Shoulder-to-wrist length offset at 1.75 m stature, shared across poses.
    #[serde(default, skip_serializing_if = "zero_offset")]
    pub arm_length_offset_m: f32,
    /// Hip-to-ankle chain length offset at 1.75 m stature. The trunk compensates.
    #[serde(default, skip_serializing_if = "zero_offset")]
    pub leg_length_offset_m: f32,
}
fn zero_offset(offset: &f32) -> bool {
    *offset == 0.
}
impl LimbProportions {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, 0x4c494d42464f524d);
        // Central mass with independently reachable longer forearms or shins.
        let mut offset = |span: f32| (r.random::<f32>() + r.random::<f32>() - 1.) * span;
        Self {
            upper_arm_offset: offset(0.021),
            thigh_offset: offset(0.033),
            arm_length_offset_m: offset(0.037),
            leg_length_offset_m: offset(0.036),
        }
    }
    pub(super) fn valid(self) -> bool {
        self.upper_arm_offset.abs() <= 0.023
            && self.thigh_offset.abs() <= 0.035
            && self.arm_length_offset_m.abs() <= 0.037
            && self.leg_length_offset_m.abs() <= 0.036
    }
    pub(super) fn reference_arm_length_m(self) -> f32 {
        0.55 + self.arm_length_offset_m
    }
    pub fn arm_lengths(self, scale: f32) -> [f32; 2] {
        let scale = scale * (1. + self.arm_length_offset_m / 0.55);
        [
            (0.29 + self.upper_arm_offset) * scale,
            (0.26 - self.upper_arm_offset) * scale,
        ]
    }
    pub fn leg_lengths(self, scale: f32) -> [f32; 2] {
        let scale = scale * (1. + self.leg_length_offset_m / 0.86);
        [
            (0.43 + self.thigh_offset) * scale,
            (0.43 - self.thigh_offset) * scale,
        ]
    }
    pub(super) fn reference_leg_length_m(self) -> f32 {
        0.86 + self.leg_length_offset_m
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyProgram {
    /// Anny male-to-female shape interpolation, independent of pigmentation.
    pub gender: f64,
    /// Young-to-old adult anchors. Anny's young anchor is 2/3, not 1/2.
    pub age: f64,
    pub muscle: f64,
    pub proportions: f64,
}

impl BodyProgram {
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x424f445953484150);
        Self {
            gender: rng.random_range(0.0..1.0),
            age: rng.random_range(0.67..1.0),
            muscle: rng.random_range(0.12..0.88),
            proportions: rng.random_range(0.02..0.90),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value, lo, hi) in [
            ("gender", self.gender, 0., 1.),
            ("adult age", self.age, 0.67, 1.),
            ("muscle", self.muscle, 0., 1.),
            ("proportions", self.proportions, 0., 1.),
        ] {
            if !value.is_finite() || !(lo..=hi).contains(&value) {
                return Err(format!("invalid Anny {name} anchor"));
            }
        }
        Ok(())
    }
}

/// Exact controls shared by static meshes, motion rest bodies and diagnostics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Phenotype {
    pub gender: f64,
    pub age: f64,
    pub muscle: f64,
    pub weight: f64,
    pub height: f64,
    pub proportions: f64,
}

impl Phenotype {
    pub fn value(self, name: &str) -> f64 {
        match name {
            "gender" => self.gender,
            "age" => self.age,
            "muscle" => self.muscle,
            "weight" => self.weight,
            "height" => self.height,
            "proportions" => self.proportions,
            _ => 0.5,
        }
    }
}

pub fn phenotype(h: &IndoorHuman) -> Phenotype {
    // Keep old serialized people replayable when no explicit program exists.
    // Consume the same stream even when the legacy gender override is present.
    let mut rng = stream(h.seed, 43);
    let gender = rng.random_range(0.0..1.0);
    let age = rng.random_range(0.60..0.95);
    let muscle = rng.random_range(0.25..0.70);
    let proportions = rng.random_range(0.30..0.70);
    let a = h.appearance.as_ref();
    let p = a.and_then(|a| a.body_program.as_ref());
    let build = ((h.build as f64 - 0.82) / 0.40).clamp(0., 1.);
    Phenotype {
        gender: a
            .and_then(|a| a.body_gender)
            .unwrap_or_else(|| p.map_or(gender, |p| p.gender)),
        age: p.map_or(age, |p| p.age),
        muscle: p.map_or(muscle, |p| p.muscle),
        weight: if p.is_some() {
            build.mul_add(0.68, 0.16)
        } else {
            build.mul_add(0.42, 0.30)
        },
        // Anny's full height anchors span roughly 1.2–2.4 m in the reference,
        // and alter proportions. They are not the endpoints of our adult
        // 1.50–1.95 m prior. Keep proportion changes near the adult centre and
        // let the uniform mesh scale establish the requested metric stature.
        height: {
            let t = ((h.stature as f64 - 1.50) / 0.45).clamp(0., 1.);
            if p.is_some() {
                t.mul_add(0.30, 0.35)
            } else {
                t
            }
        },
        proportions: p.map_or(proportions, |p| p.proportions),
    }
}

/// Dimensions of the unclothed, uniformly scaled Anny rest body. Torso extents
/// exclude arms/hair/clothing; posed mesh bounds are reported separately.
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub struct BodyMeasurements {
    pub rest_stature_metres: f32,
    pub rest_shoulder_bone_span_metres: f32,
    pub rest_torso_width_metres: f32,
    pub rest_torso_depth_metres: f32,
    /// Static retargeting displacement between the torso-attached Anny shoulder
    /// joints and the requested arm roots; large values pull the chest apart.
    #[serde(default)]
    pub shoulder_attachment_offset_metres: f32,
}

/// Shoulder-joint span, rather than the outer clothed shoulder width. Keeping
/// this proportional to stature avoids pulling a short Anny torso apart.
pub fn shoulder_span(stature: f32, build: f32, span_at_175_cm: f32) -> f32 {
    span_at_175_cm * (stature / 1.75) * build.powf(0.15)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{humans, layout::*};
    use bevy::prelude::*;

    #[test]
    fn adult_shape_program_is_continuous_replayable_and_rejects_bad_anchors() {
        let mut unique = std::collections::HashSet::new();
        for seed in 0..1024 {
            let p = BodyProgram::sample(seed);
            assert_eq!(p, BodyProgram::sample(seed));
            p.validate().unwrap();
            assert!(p.age > 0.6666666865348816);
            unique.insert(p.muscle.to_bits());
        }
        assert_eq!(unique.len(), 1024);
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1, 0.6] {
            let mut p = BodyProgram::sample(0);
            p.age = value;
            assert!(p.validate().is_err());
        }
    }

    #[test]
    fn static_arm_reach_varies_at_fixed_stature_and_saved_people_keep_their_lengths() {
        let mut lengths = Vec::new();
        for seed in 0..2048 {
            let body = LimbProportions::sample(seed);
            assert!(body.valid());
            let [upper, fore] = body.arm_lengths(1.);
            assert!((upper + fore - body.reference_arm_length_m()).abs() < 1e-6);
            lengths.push(upper + fore);
        }
        lengths.sort_unstable_by(f32::total_cmp);
        assert!(lengths[0] >= 0.513 && lengths[2047] <= 0.587);
        assert!(lengths[102] < 0.535 && lengths[1945] > 0.565);
        assert!((lengths[1024] - 0.55).abs() < 0.002);
        let old: LimbProportions =
            serde_json::from_str(r#"{"upper_arm_offset":0.016,"thigh_offset":-0.012}"#).unwrap();
        assert_eq!(old.arm_lengths(1.), [0.29 + 0.016, 0.26 - 0.016]);
        assert!(serde_json::to_value(old)
            .unwrap()
            .get("arm_length_offset_m")
            .is_none());
        assert!(!LimbProportions {
            arm_length_offset_m: f32::NAN,
            ..old
        }
        .valid());
        let scene =
            IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 1.).unwrap();
        let mut h = scene.humans[0].clone();
        h.pose_program.as_mut().unwrap().limb_proportions = old;
        let walking = humans::standing_at(&h, h.position, h.yaw, h.neighbor);
        assert_eq!(walking.arm_lengths(), old.arm_lengths(h.stature / 1.75));
        for root in [5, 9] {
            let [a, b] = walking.arm_lengths();
            assert!((walking.joints[root].distance(walking.joints[root + 1]) - a).abs() < 1e-5);
            assert!((walking.joints[root + 1].distance(walking.joints[root + 2]) - b).abs() < 1e-5);
        }
        h.pose_program = None;
        let archived = humans::standing_at(&h, h.position, h.yaw, h.neighbor);
        let mut expected = LimbProportions::sample(h.seed);
        expected.arm_length_offset_m = 0.;
        expected.leg_length_offset_m = 0.;
        assert_eq!(
            archived.pose_program.as_ref().unwrap().limb_proportions,
            expected
        );
        assert_eq!(
            archived.arm_lengths(),
            expected.arm_lengths(h.stature / 1.75)
        );
    }

    #[test]
    fn leg_and_trunk_lengths_trade_off_at_fixed_stature_and_replay_old_poses() {
        let mut lengths = Vec::new();
        for seed in 0..1024 {
            let program = super::super::poses::PoseProgram::sample(
                seed,
                super::super::HumanPoseKind::StandingRelaxed,
            );
            let mut old = serde_json::to_value(&program).unwrap();
            old["limb_proportions"]
                .as_object_mut()
                .unwrap()
                .remove("leg_length_offset_m");
            let old: super::super::poses::PoseProgram = serde_json::from_value(old).unwrap();
            let reference = old.solve(1.75, 1., 0.37, false);
            let joints = program.solve(1.75, 1., 0.37, false);
            let leg = |p: &[bevy::prelude::Vec3]| p[13].distance(p[14]) + p[14].distance(p[15]);
            let length = leg(&joints);
            assert!((0.824..0.896).contains(&length));
            assert!((leg(&reference) - 0.86).abs() < 1e-5);
            assert!((length + joints[0].distance(joints[3]) - 1.41).abs() < 1e-5);
            assert!((reference[4].y - joints[4].y).abs() < 0.004);
            assert!((joints[15].y - 0.105).abs() < 1e-5);
            lengths.push(length);
        }
        lengths.sort_unstable_by(f32::total_cmp);
        assert!(lengths[51] < 0.842 && lengths[972] > 0.878);
        assert!((lengths[512] - 0.86).abs() < 0.003);
        assert!(!LimbProportions {
            leg_length_offset_m: f32::NAN,
            ..Default::default()
        }
        .valid());
    }

    #[test]
    fn stature_and_shape_reach_anny_and_dressed_extremes_fit_placement_bounds() {
        let scene =
            IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 1.).unwrap();
        let mut h = scene.humans[0].clone();
        // This fixture changes anatomy and pose without a supporting table.
        h.worktop_contact = None;
        let mut widths = Vec::new();
        let mut depths = Vec::new();
        for case in 0..64 {
            h.stature = if case & 1 == 0 { 1.5 } else { 1.95 };
            h.build = if case & 2 == 0 { 0.82 } else { 1.22 };
            h.shoulder_width = shoulder_span(h.stature, h.build, 0.37);
            let a = h.appearance.as_mut().unwrap();
            a.body_program = Some(BodyProgram {
                gender: if case & 4 == 0 { 0.05 } else { 0.95 },
                age: if case & 8 == 0 { 0.67 } else { 1. },
                muscle: if case & 16 == 0 { 0.12 } else { 0.88 },
                proportions: if case & 32 == 0 { 0.02 } else { 0.90 },
            });
            h.outfit = [
                humans::HumanOutfit::Shirt,
                humans::HumanOutfit::Knitwear,
                humans::HumanOutfit::Blazer,
                humans::HumanOutfit::Tee,
                humans::HumanOutfit::Polo,
                humans::HumanOutfit::Cardigan,
            ][case % 6];
            h.hairstyle = (case % humans::hair::HairStyle::ALL.len()) as u8;
            h.pose = if case % 3 == 0 {
                humans::HumanPoseKind::SeatedWorking
            } else {
                humans::HumanPoseKind::StandingRelaxed
            };
            let pose = humans::poses::PoseProgram::sample(h.seed, h.pose);
            h.joints = pose.solve(h.stature, h.build, h.shoulder_width, h.pose.seated());
            h.pose_program = Some(pose);
            humans::update_bounds(&mut h);
            let mesh = humans::build_human(&h);
            let (lo, hi) = mesh.bounds();
            assert!(
                lo.cmpge(h.bounds_min - Vec3::splat(0.001)).all()
                    && hi.cmple(h.bounds_max + Vec3::splat(0.001)).all(),
                "case {case}: actual {lo:?}..{hi:?}, reserved {:?}..{:?}",
                h.bounds_min,
                h.bounds_max
            );
            assert!(lo.y.abs() < 0.003, "case {case}: shoes float {lo:?}");
            let m = mesh.body_measurements;
            assert!(
                m.shoulder_attachment_offset_metres < 0.045,
                "case {case}: detached shoulder anchors {m:?}"
            );
            assert!((m.rest_stature_metres - h.stature).abs() < 1e-5);
            widths.push(m.rest_torso_width_metres / h.stature);
            depths.push(m.rest_torso_depth_metres / h.stature);
        }
        let spread = |xs: Vec<f32>| {
            xs.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                - xs.iter().copied().fold(f32::INFINITY, f32::min)
        };
        assert!(
            spread(widths) > 0.02,
            "shape did not change Anny torso width"
        );
        assert!(
            spread(depths) > 0.02,
            "shape did not change Anny torso depth"
        );
    }

    #[test]
    fn legacy_body_stream_and_gender_override_remain_replayable() {
        let scene =
            IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 1.).unwrap();
        let mut h = scene.humans[0].clone();
        // This fixture changes anatomy and pose without a supporting table.
        h.worktop_contact = None;
        h.appearance.as_mut().unwrap().body_program = None;
        let mut rng = stream(h.seed, 43);
        let expected = [
            rng.random_range(0.0..1.0),
            rng.random_range(0.60..0.95),
            rng.random_range(0.25..0.70),
            ((h.build as f64 - 0.82) / 0.40).mul_add(0.42, 0.30),
            ((h.stature as f64 - 1.50) / 0.45).clamp(0., 1.),
            rng.random_range(0.30..0.70),
        ];
        let labels = ["gender", "age", "muscle", "weight", "height", "proportions"];
        assert_eq!(labels.map(|label| phenotype(&h).value(label)), expected);
        h.appearance.as_mut().unwrap().body_gender = Some(0.95);
        assert_eq!(phenotype(&h).gender, 0.95);
        assert_eq!(phenotype(&h).muscle, expected[2]);
        h.appearance.as_mut().unwrap().body_program = Some(BodyProgram::sample(h.seed));
        assert_eq!(phenotype(&h).gender, 0.95);
    }
}
