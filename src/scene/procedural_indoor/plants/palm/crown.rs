//! Spiral growth puts older, spreading fronds below the upright emerging leaves.
use super::{frond::Frond, *};

pub(in crate::scene::procedural_indoor::plants) const VERSION: u32 = 443;

#[derive(serde::Serialize)]
pub(crate) struct FanPalm {
    pub(in crate::scene::procedural_indoor::plants) fronds: usize,
    pub(super) taper_from_notch: bool,
    lower_pitch_degrees: f32,
    upper_pitch_degrees: f32,
    trunk_height_fraction: f32,
    pub(super) mature_half_span_radians: f32,
    pub(super) mature_finger_count: usize,
    /// Young leaves can emerge paler together during a growth flush.
    pub(super) pale_from_youth: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offshoot: Option<Offshoot>,
}

#[derive(serde::Serialize)]
struct Offshoot {
    fronds: usize,
    height_fraction: f32,
    azimuth: f32,
}

impl FanPalm {
    pub(crate) fn sample(seed: u64, growth: &Growth, generator_version: u32) -> Self {
        let mut rng = stream(seed, 83921);
        let mut crown = Self {
            taper_from_notch: generator_version >= 447,
            fronds: growth.count(rng.random_range(7..=10)),
            lower_pitch_degrees: rng.random_range(10.0..34.0),
            upper_pitch_degrees: rng.random_range(58.0..78.0),
            trunk_height_fraction: rng.random_range(0.22..0.39),
            mature_half_span_radians: rng.random_range(1.15..1.53),
            mature_finger_count: rng.random_range(9..=15),
            pale_from_youth: rng.random_bool(0.56).then(|| rng.random_range(0.64..0.92)),
            offshoot: None,
        };
        if generator_version >= fitted::VERSION {
            let mut habit = stream(seed, u64::from_le_bytes(*b"PalmBase"));
            if habit.random::<f32>() < growth.branching * 0.58 {
                let fronds = habit.random_range(3..=4);
                crown.fronds += fronds - 1;
                crown.offshoot = Some(Offshoot {
                    fronds,
                    height_fraction: habit.random_range(0.34..0.57),
                    azimuth: habit.random_range(0.0..TAU),
                });
            } else if habit.random_bool(0.58) {
                crown.fronds += habit.random_range(1..=2);
            }
        }
        crown
    }

    pub(in crate::scene::procedural_indoor::plants) fn fitted(
        &self,
        a: &mut Assembly,
        seed: u64,
        growth: &Growth,
        space: Canopy,
    ) {
        let mut rng = stream(seed, 83922);
        let offset = self
            .offshoot
            .as_ref()
            .map_or(Vec3::ZERO, |s| radial(s.azimuth));
        let main = self.fronds - self.offshoot.as_ref().map_or(0, |s| s.fronds);
        let mut ordinal = 0;
        let mut emit = |count: usize, root: Vec3, tilt: Vec3, size: f32, phase: f32| {
            let height = size * space.clearance();
            let width = space.radius * (0.22 + 0.78 * size);
            let start = space.base + root;
            let crown =
                root + tilt * width + Vec3::Y * (space.rim + height * self.trunk_height_fraction);
            let trunk = [
                start,
                start.lerp(crown, 0.55) - tilt * (0.18 * width),
                crown,
            ];
            let girth = (height * 0.022).min(width * 0.087).min(space.roots * 0.24);
            let bark = a.part(Surface::Bark, "other_prop");
            bark.tapered_tube(&trunk, girth, girth * 0.68, 9);
            // In a clump the first fronds of the main crown have to clear
            // the second shoot. Leave the offshoot's own stalks low.
            let lift = if size == 1. && self.offshoot.is_some() {
                0.11
            } else {
                0.
            };
            for index in 0..count {
                let youth = growth.node(index, count - 1);
                let dir = radial(
                    phase
                        + growth.broad_leaf_angle(index, 2.32, 0.65, 0.72)
                        + rng.random_range(-0.105..0.105),
                );
                let node = along(&trunk, 0.57 + 0.43 * youth);
                let reach = width * (rng.random_range(0.34..0.46) - 0.031 * youth);
                // Leave vertical room for a whole emerging blade. Slender
                // palms have longer upper stalks, broad ones a lower crown.
                let high =
                    height * rng.random_range(0.93..0.99) - (height * 0.34).min(width * 0.88);
                let low = (node.y - space.rim) + (rng.random_range(0.10..0.135) + lift) * height;
                let level = low.lerp(high, youth) + space.rim;
                let joint = crown.with_y(level) + dir * reach;
                let elbow = node.lerp(joint, 0.51) + Vec3::Y * ((level - node.y) * 0.14);
                let stalk = girth * rng.random_range(0.15..0.23);
                a.part(Surface::Bark, "other_prop").tapered_tube(
                    &[node, elbow, joint],
                    stalk,
                    stalk * 0.61,
                    6,
                );
                let pitch = self
                    .lower_pitch_degrees
                    .lerp(self.upper_pitch_degrees, youth)
                    + rng.random_range(-3.0..3.0);
                // Folds open more fully on older fronds. A young secondary
                // shoot cannot fan out as far under the mature canopy.
                let mut frond = Frond::sample(self, youth, &mut rng);
                frond.span *= 1. - (0.16 * youth + (1. - size) * 0.23);
                let span = (width * rng.random_range(0.85..1.07))
                    .min(height * rng.random_range(0.37..0.46));
                let mesh = a.part(frond.surface, "other_prop");
                let veins = growth.veins.frond(ordinal, youth);
                ordinal += 1;
                space.blade(mesh, joint, |g| {
                    frond.append(g, Vec3::ZERO, dir, pitch.to_radians(), span, veins)
                });
            }
        };
        emit(
            main,
            -offset * (space.roots * 0.16),
            radial(growth.shoot_phase) * growth.crown_skew * 0.55,
            1.,
            0.,
        );
        if let Some(shoot) = &self.offshoot {
            emit(
                shoot.fronds,
                offset * (space.roots * 0.53),
                offset * 0.32,
                shoot.height_fraction,
                shoot.azimuth - growth.shoot_phase + 1.49,
            );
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
