//! Spiral growth puts older, spreading fronds below the upright emerging leaves.
use super::{frond::Frond, *};

pub(in crate::scene::procedural_indoor::plants) const VERSION: u32 = 443;

#[derive(serde::Serialize)]
pub(crate) struct FanPalm {
    pub(super) fronds: usize,
    pub(super) taper_from_notch: bool,
    lower_pitch_degrees: f32,
    upper_pitch_degrees: f32,
    trunk_height_fraction: f32,
    pub(super) mature_half_span_radians: f32,
    pub(super) mature_finger_count: usize,
    /// Young leaves can emerge paler together during a growth flush.
    pub(super) pale_from_youth: Option<f32>,
}

impl FanPalm {
    pub(crate) fn sample(seed: u64, growth: &Growth, generator_version: u32) -> Self {
        let mut rng = stream(seed, 83921);
        Self {
            taper_from_notch: generator_version >= 447,
            fronds: growth.count(rng.random_range(7..=10)),
            lower_pitch_degrees: rng.random_range(10.0..34.0),
            upper_pitch_degrees: rng.random_range(58.0..78.0),
            trunk_height_fraction: rng.random_range(0.22..0.39),
            mature_half_span_radians: rng.random_range(1.15..1.53),
            mature_finger_count: rng.random_range(9..=15),
            pale_from_youth: rng.random_bool(0.56).then(|| rng.random_range(0.64..0.92)),
        }
    }

    pub(in crate::scene::procedural_indoor::plants) fn build(
        &self,
        a: &mut Assembly,
        o: &IndoorObject,
        growth: &Growth,
        base: Vec3,
        spread: f32,
        rim: f32,
    ) {
        let mut rng = stream(o.seed, 83922);
        let height = o.size.y - base.y;
        let lean = radial(growth.shoot_phase) * spread * growth.crown_skew * 0.55;
        let crown = base + lean + Vec3::Y * (height * self.trunk_height_fraction);
        stem(a, &[base, crown], o.size.y * 0.014);
        for i in 0..self.fronds {
            let youth = growth.node(i, self.fronds - 1);
            let dir = radial(growth.angle(i) + rng.random_range(-0.12..0.12));
            let node = base.lerp(crown, 0.70 + 0.30 * youth);
            let reach = spread * (rng.random_range(0.32..0.43) - 0.19 * youth);
            let rise = height * (rng.random_range(0.11..0.20) + 0.20 * youth);
            let joint = node + dir * reach + Vec3::Y * rise;
            let elbow = node + dir * (reach * 0.38) + Vec3::Y * (rise * 0.64);
            stem(a, &[node, elbow, joint], o.size.y * 0.0035);

            let pitch = self
                .lower_pitch_degrees
                .lerp(self.upper_pitch_degrees, youth)
                + rng.random_range(-3.0..3.0);
            let frond = Frond::sample(self, youth, &mut rng);
            // Reserve for roll, pleats and tip sag bounds the whole blade in a single
            // scale operation. Broad, low planters retain curved silhouettes.
            let radius = (spread * rng.random_range(0.78..0.97) * (1. - 0.18 * youth))
                .min((o.size.x.min(o.size.z) * 0.5 - joint.xz().length()) / 1.12)
                .min((o.size.y - joint.y) / 1.12)
                .min((joint.y - rim) / 0.55);
            frond.build(a, joint, dir, pitch.to_radians(), radius);
        }
    }
}
