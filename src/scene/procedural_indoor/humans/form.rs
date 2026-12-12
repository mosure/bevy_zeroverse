//! Local soft-tissue variation on the fitted Anny surface, before clothing or skinning.
use super::{anatomy, stream};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

mod orbits;
mod profile;
pub use orbits::OrbitForm;
pub use profile::HeadProfile;

/// Signed offsets in metres at reference adult scale. Positive values widen the
/// jaw/waist, project the cheek/nose/abdomen forward, or raise the mouth corners.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceForm {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbits: Option<OrbitForm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<HeadProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lips: Option<LipForm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower_face: Option<LowerFace>,
    /// Rotations in radians towards closure for upper and lower lids.
    pub lid_angles: [f32; 2],
    pub jaw_width: f32,
    pub cheek_projection: f32,
    pub nose_projection: f32,
    pub mouth_corner_lift: f32,
    pub waist_width: f32,
    pub abdomen_projection: f32,
}

/// Additional half-width or anterior displacement in reference adult metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowerFace {
    pub nose_half_width_m: f32,
    pub mouth_half_width_m: f32,
    pub chin_projection_m: f32,
}

/// Central vermilion height relative to the shaped reference, and eversion in
/// reference adult metres. The mouth corners and the line of closure stay together.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LipForm {
    pub upper_scale: f32,
    pub lower_scale: f32,
    pub projection_m: f32,
}

impl LipForm {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"LipShape"));
        let mut centered = || r.random::<f32>() - r.random::<f32>();
        Self {
            upper_scale: 1. + 0.53 * centered(),
            lower_scale: 1. + 0.44 * centered(),
            projection_m: 0.0038 * centered(),
        }
    }
    fn valid(self) -> bool {
        (0.47..=1.53).contains(&self.upper_scale)
            && (0.56..=1.44).contains(&self.lower_scale)
            && self.projection_m.abs() <= 0.0038
    }
}

impl SurfaceForm {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x46414345464f524d);
        // Centre most identities between the limits without tying face, build,
        // skin pigmentation, or grooming to one another.
        let mut centered = || rng.random::<f32>() + rng.random::<f32>() - 1.;
        let mut lids = stream(seed, 0x4c49444150455254);
        let mut lower = stream(seed, u64::from_le_bytes(*b"FaceSpan"));
        let mut offset = |m| (lower.random::<f32>() - lower.random::<f32>()) * m;
        Self {
            orbits: Some(OrbitForm::sample(seed)),
            profile: Some(HeadProfile::sample(seed)),
            lips: Some(LipForm::sample(seed)),
            lower_face: Some(LowerFace {
                nose_half_width_m: offset(0.0045),
                mouth_half_width_m: offset(0.0065),
                chin_projection_m: offset(0.010),
            }),
            lid_angles: [
                lids.random_range(-0.02..0.16),
                lids.random_range(0.0..0.055),
            ],
            jaw_width: centered() * 0.010,
            cheek_projection: centered() * 0.007,
            nose_projection: centered() * 0.007,
            mouth_corner_lift: centered() * 0.005,
            waist_width: centered() * 0.022,
            abdomen_projection: centered() * 0.025,
        }
    }
    pub(super) fn valid(self) -> bool {
        self.lower_face.is_none_or(|f| {
            f.nose_half_width_m.abs() <= 0.0045
                && f.mouth_half_width_m.abs() <= 0.0065
                && f.chin_projection_m.abs() <= 0.010
        }) && self.lips.is_none_or(LipForm::valid)
            && self.orbits.is_none_or(OrbitForm::valid)
            && self.profile.is_none_or(HeadProfile::valid)
            && (-0.02..=0.16).contains(&self.lid_angles[0])
            && (0.0..=0.055).contains(&self.lid_angles[1])
            && [
                (self.jaw_width, 0.010),
                (self.cheek_projection, 0.007),
                (self.nose_projection, 0.007),
                (self.mouth_corner_lift, 0.005),
                (self.waist_width, 0.022),
                (self.abdomen_projection, 0.025),
            ]
            .into_iter()
            .all(|(v, limit)| v.abs() <= limit)
    }

    pub(super) fn fit(
        self,
        points: &mut [Vec3],
        faces: &[i64],
        eyes: [Vec3; 2],
        pelvis: Vec3,
        shoulders: Vec3,
        expression: super::expression::Expression,
    ) {
        let eye = (eyes[0] + eyes[1]) * 0.5;
        let scale = (eyes[0].distance(eyes[1]) / 0.064).clamp(0.65, 1.55);
        let (lo, hi) = anatomy::lip_bounds(points, faces);
        let mouth = ((lo + hi) * 0.5 - eye) / scale;
        let corner_x = (hi.x - lo.x) * 0.5 / scale;
        let lip_half_height = (hi.y - lo.y) * 0.5 / scale;
        let trunk = shoulders.y - pelvis.y;
        for p in points {
            // All masks fade to zero at their edges. Upper and lower lip loops
            // share the same field, as do duplicated UV seam vertices.
            if p.y > eye.y - 0.150 * scale && p.y < eye.y - 0.021 * scale {
                let q = (*p - eye) / scale;
                let x = q.x.abs();
                let front = smooth((0.045 - q.z) / 0.060);
                let jaw = lobe(q.y, mouth.y - 0.019, 0.043) * lobe(x, 0.056, 0.052);
                let cheek = lobe(q.y, mouth.y * 0.55, 0.029) * lobe(x, 0.043, 0.033);
                let nose = lobe(q.y, mouth.y * 0.60, 0.024) * lobe(x, 0., 0.022);
                let smile = lobe(q.y, mouth.y, 0.023) * lobe(x, corner_x, 0.022);
                let side = q.x.signum();
                let lateral = (q.x / corner_x.max(0.012)).clamp(-1., 1.);
                let lift = (expression.smile + lateral * expression.asymmetry).clamp(-0.50, 1.);
                let cheek_raise = expression.smile.max(0.) * cheek;
                // The action recruits the cheek and both lip loops over a
                // broader region than the identity's resting corner crease.
                // Leave less excursion when that corner is already lifted.
                let action = lobe(q.y, mouth.y, 0.040) * lobe(x, corner_x, 0.033);
                let available = 0.0074 - 0.5 * (self.mouth_corner_lift * lift.signum()).max(0.);
                let lip = lobe(q.y, mouth.y, 0.021) * lobe(x, 0., corner_x.max(0.012));
                let below_eye = smooth((-q.y - 0.021) / 0.012);
                if let Some(lips) = self.lips {
                    let dy = q.y - mouth.y;
                    // Use one smooth deformation on both lip loops and their
                    // adjoining skin. It fades before the nose, chin and corners.
                    let area = lobe(x, 0., corner_x.max(0.012))
                        * lobe(dy, 0., lip_half_height + 0.018)
                        * front
                        * below_eye;
                    let fullness = lips.lower_scale.lerp(
                        lips.upper_scale,
                        smooth(0.5 + dy / (lip_half_height * 0.55).max(0.003)),
                    );
                    p.y += scale * area * dy * (fullness - 1.);
                    p.z -= scale * area * lips.projection_m;
                }
                if let Some(f) = self.lower_face {
                    // Both vermilion loops receive the same continuous lateral stretch.
                    // The nasal wings move independently of bridge projection and the
                    // chin tapers back into the underside of the jaw and neck.
                    let ala = (q.x / 0.015).clamp(-1., 1.)
                        * lobe(x, 0.012, 0.019)
                        * lobe(q.y, mouth.y * 0.61, 0.022);
                    let lips =
                        lateral * lobe(q.y, mouth.y, 0.025) * (1. - smooth((x - corner_x) / 0.025));
                    let chin = lobe(q.y, mouth.y - 0.035, 0.030) * lobe(x, 0., 0.046);
                    *p += Vec3::new(
                        f.nose_half_width_m * ala + f.mouth_half_width_m * lips,
                        0.,
                        -f.chin_projection_m * chin,
                    ) * (scale * front * below_eye);
                }
                *p += Vec3::new(
                    side * self.jaw_width * jaw + lateral * 0.0030 * lift * action,
                    self.mouth_corner_lift * smile
                        + available * lift * action
                        + 0.0024 * cheek_raise
                        - (q.y - mouth.y) * 0.15 * lip * expression.lip_press,
                    -self.cheek_projection * cheek
                        - self.nose_projection * nose
                        - 0.0018 * cheek_raise,
                ) * (scale * front * below_eye);
            } else if p.y > pelvis.y && p.y < pelvis.y + 0.72 * trunk {
                let t = (p.y - pelvis.y) / trunk;
                let x = p.x - pelvis.x;
                let width = x / trunk;
                // Compact support in the rest torso excludes the abducted arms.
                let side = smooth((0.56 - width.abs()) / 0.13);
                let anterior = smooth((pelvis.z - p.z) / (0.17 * trunk));
                p.x +=
                    self.waist_width * (width / 0.30).clamp(-1., 1.) * lobe(t, 0.39, 0.33) * side;
                p.z -= self.abdomen_projection
                    * anterior
                    * side
                    * lobe(t, 0.26, 0.26)
                    * lobe(width, 0., 0.44);
            }
        }
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn lobe(value: f32, center: f32, radius: f32) -> f32 {
    let d = (value - center) / radius;
    (1. - d * d).max(0.).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facial_profile_controls_replay_and_vary_independently() {
        const N: usize = 2048;
        let mut axes: [Vec<f64>; 8] = Default::default();
        for seed in 0..N as u64 {
            let form = SurfaceForm::sample(seed);
            let p = form.profile.unwrap();
            assert_eq!(Some(p), SurfaceForm::sample(seed).profile);
            assert!(form.valid());
            for (axis, value) in axes.iter_mut().zip([
                p.bridge_relief_m,
                p.tip_lift_m,
                p.nostril_depth_m,
                p.ear_flare_m,
                p.earlobe_drop_m,
                p.ear_asymmetry_m,
                form.nose_projection,
                form.cheek_projection,
            ]) {
                axis.push(value.into());
            }
        }
        let mut largest = 0.0_f64;
        for (i, a) in axes.iter().enumerate() {
            let mean = |v: &[f64]| v.iter().sum::<f64>() / N as f64;
            let ma = mean(a);
            let va = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>();
            assert!((va / N as f64).sqrt() > 0.0005);
            for b in &axes[..i] {
                let mb = mean(b);
                let vb = b.iter().map(|x| (x - mb).powi(2)).sum::<f64>();
                let cov = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - ma) * (y - mb))
                    .sum::<f64>();
                largest = largest.max((cov / (va * vb).sqrt()).abs());
            }
        }
        assert!(largest < 0.10, "{largest}");
        let mut p = SurfaceForm::sample(7);
        p.profile.as_mut().unwrap().nostril_depth_m = f32::NAN;
        assert!(!p.valid());
        p.profile = None;
        let old = serde_json::to_value(p).unwrap();
        assert!(old.get("profile").is_none());
        assert_eq!(serde_json::from_value::<SurfaceForm>(old).unwrap(), p);
        println!("{N} identities, maximum absolute correlation across profile controls and existing nose/cheek projection {largest:.4}");
    }

    #[test]
    fn lower_face_dimensions_vary_independently_and_old_shapes_decode() {
        let mut sums = [0_f64; 4];
        let mut products = [[0_f64; 4]; 4];
        const N: usize = 2048;
        for seed in 0..N as u64 {
            let form = SurfaceForm::sample(seed);
            let lower = form.lower_face.unwrap();
            assert!(form.valid());
            let v = [
                lower.nose_half_width_m,
                lower.mouth_half_width_m,
                lower.chin_projection_m,
                form.jaw_width,
            ]
            .map(f64::from);
            for i in 0..4 {
                sums[i] += v[i];
                for j in 0..4 {
                    products[i][j] += v[i] * v[j];
                }
            }
        }
        let covariance = |i: usize, j: usize| products[i][j] - sums[i] * sums[j] / N as f64;
        let mut largest = 0_f64;
        for i in 0..4 {
            assert!((covariance(i, i) / N as f64).sqrt() > 0.0016);
            for j in 0..i {
                let r = covariance(i, j) / (covariance(i, i) * covariance(j, j)).sqrt();
                largest = largest.max(r.abs());
            }
        }
        assert!(largest < 0.10, "{largest}");
        let mut record = serde_json::to_value(SurfaceForm::sample(4)).unwrap();
        record.as_object_mut().unwrap().remove("lower_face");
        let legacy: SurfaceForm = serde_json::from_value(record).unwrap();
        assert!(legacy.lower_face.is_none() && legacy.valid());
        println!("maximum absolute correlation between sampled nose width, mouth width, chin projection and jaw width {largest:.4}, {N} actors");
    }
}
