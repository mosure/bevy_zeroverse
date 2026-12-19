//! Binocular fixation in Anny rest space. Both eyeballs retain their original
//! vertices, normals and skinning. Only their optical texture coordinates change.
use super::{garments::GarmentVertex, stream, HumanPoseKind, IndoorHuman};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyeOptics {
    /// Nominal projected iris radius, in metres in the selected frame.
    pub iris_radius_m: f32,
    /// Current adults use physical metres. Earlier charts used Anny rest metres.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub metric_iris: bool,
    /// Pupil radius as a fraction of iris radius around 200 lux.
    pub pupil_fraction: f32,
    pub tear_roughness: f32,
}

impl EyeOptics {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"EyeMedia"));
        Self {
            iris_radius_m: super::super::domain::metric_quantiles(
                &mut rng,
                [0.0052, 0.00548, 0.0059, 0.00632, 0.00655],
            ),
            metric_iris: true,
            pupil_fraction: rng.random_range(0.29..0.44),
            tear_roughness: rng.random_range(0.13..0.22),
        }
    }

    /// Room-level adaptation from incident illuminance. Camera exposure and
    /// camera motion do not change the underlying actor.
    pub(crate) fn adapted_pupil(self, lux: f32) -> f32 {
        (self.pupil_fraction - 0.042 * (lux.max(1.) / 200.).ln()).clamp(0.20, 0.62)
    }
}

/// Continuous mixtures of cool stromal colors, amber and brown pigment in sRGB.
pub(super) fn pigment(density: f32, stroma: f32, value: f32) -> [f32; 3] {
    let mineral = Vec3::new(0.27, 0.37, 0.46).lerp(Vec3::new(0.38, 0.42, 0.30), stroma);
    let amber = Vec3::new(0.49, 0.345, 0.195);
    let brown = Vec3::new(0.18, 0.103, 0.062);
    let color = mineral
        .lerp(amber, smoothstep(0.17, 0.56, density))
        .lerp(brown, smoothstep(0.40, 1.0, density));
    (color * (0.78 + 0.37 * value)).to_array()
}

pub(crate) fn smoothstep(lo: f32, hi: f32, v: f32) -> f32 {
    let t = ((v - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Half the square texture width in iris radii. The outer area is sclera.
pub(crate) const CHART_EXTENT: f32 = 1.65;

/// A shared metric fixation point relative to the midpoint of the two eyes.
pub(super) fn fixation(seed: u64, pose: HumanPoseKind) -> Vec3 {
    let mut rng = stream(seed, u64::from_le_bytes(*b"Fixation"));
    let near = matches!(
        pose,
        HumanPoseKind::StandingReading
            | HumanPoseKind::StandingPreparing
            | HumanPoseKind::SeatedWorking
    );
    let yaw: f32 = (rng.random::<f32>() - rng.random::<f32>()) * if near { 0.18 } else { 0.32 };
    let pitch: f32 = if near {
        rng.random_range(-0.23..0.03)
    } else {
        (rng.random::<f32>() - rng.random::<f32>()) * 0.19
    };
    let distance = if near {
        rng.random_range(0.40..0.94)
    } else {
        rng.random_range(1.1..5.5)
    };
    Vec3::new(yaw.tan(), pitch.tan(), -1.).normalize() * distance
}

/// Where between the two hands an actor is attending. Stored on the pose so
/// wardrobe, identity and camera changes do not choose a new subject of interest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandFixation {
    pub right_hand_weight: f32,
    pub engagement: f32,
}

impl HandFixation {
    pub(super) fn sample(seed: u64, pose: HumanPoseKind) -> Option<Self> {
        let probability = match pose {
            HumanPoseKind::StandingReading => 0.84,
            HumanPoseKind::StandingPreparing => 0.77,
            HumanPoseKind::SeatedWorking => 0.44,
            _ => return None,
        };
        let mut rng = stream(seed, u64::from_le_bytes(*b"TaskEyes"));
        rng.random_bool(probability).then(|| Self {
            right_hand_weight: rng.random_range(0.18..0.82),
            engagement: rng.random_range(0.68..0.97),
        })
    }

    pub(super) fn valid(self) -> bool {
        (0.0..=1.).contains(&self.right_hand_weight) && (0.0..=1.).contains(&self.engagement)
    }
}

/// Share a near fixation between the neck and the eyes. Work in the
/// shoulder frame after both hands have settled, independent of cameras.
/// The orientation is saved with the pose. A seek never integrates another
/// correction or changes hand placement.
pub(super) fn attend_to_hands(h: &mut IndoorHuman) {
    if !matches!(
        h.pose,
        HumanPoseKind::StandingReading
            | HumanPoseKind::StandingPreparing
            | HumanPoseKind::SeatedWorking
    ) || h.exercise_support().is_some()
        || h.portrait().is_none()
    {
        return;
    }
    let Some(pose) = h.pose_program.as_mut() else {
        return;
    };
    let Some(focus) = pose.hand_fixation else {
        return;
    };
    let hands = h.joints[8].lerp(h.joints[12], focus.right_hand_weight);
    let frame = super::rig::cranial_rotation(&h.joints, 0.);
    let near = frame.inverse() * (hands - h.joints[4]);
    if near.z > -0.07 {
        return;
    }
    let yaw = (-near.x).atan2(-near.z);
    let pitch = near.y.atan2(near.xz().length());
    // Keep a little independent neck variation. Preserve room to look
    // further down with the eyes, especially at a desk or a low phone.
    h.head_yaw = h
        .head_yaw
        .lerp(0.72 * yaw.clamp(-0.70, 0.70), focus.engagement);
    pose.head_pitch = pose
        .head_pitch
        .lerp((0.66 * pitch).clamp(-0.455, 0.10), focus.engagement);
}

/// Leave room for small eye movements. A pose edit must not pull an iris
/// under a lid or behind the eye socket.
pub(super) fn study_direction(aim: super::poses::StudyTarget, target: Vec3) -> Option<(Vec3, f32)> {
    let pitch = target.y.atan2(target.xz().length());
    let page = matches!(aim, super::poses::StudyTarget::Page(_));
    let high = if page { 0. } else { 0.21 };
    (target.z < -0.20 && (-0.46..=high).contains(&pitch) && target.x.atan2(-target.z).abs() <= 0.38)
        .then_some((target, if page { -0.25 * pitch } else { 0. }))
}

/// Head-local target and the upper eyelid follow angle in radians.
pub(super) fn posed_fixation(h: &IndoorHuman, eye_from_pivot: Vec3, scale: f32) -> (Vec3, f32) {
    let usual = fixation(h.seed, h.pose);
    if let Some(distance) = h.pose_program.as_ref().and_then(|p| p.seated_focus_m) {
        return (usual.normalize() * distance, 0.);
    }
    if let Some(aim) = h.pose_program.as_ref().and_then(|p| p.study_target_m) {
        let pivot = h.joints[4] - Vec3::Y * (0.055 * scale);
        let target = super::rig::head_rotation(&h.joints, h).inverse() * (aim.point() - pivot)
            - eye_from_pivot * scale;
        return study_direction(aim, target).unwrap_or((usual, 0.));
    }
    let Some(focus) = h.pose_program.as_ref().and_then(|p| p.hand_fixation) else {
        return (usual, 0.);
    };
    // Use the saved activity pose even when building a neutral bind mesh.
    // The same optics then follow the head through either animation backend.
    let rotation = super::rig::head_rotation(&h.joints, h);
    let midpoint = h.joints[4] - Vec3::Y * (0.055 * scale) + rotation * (eye_from_pivot * scale);
    let hands = h.joints[8].lerp(h.joints[12], focus.right_hand_weight);
    let target = rotation.inverse() * (hands - midpoint);
    if target.z > -0.07
        || !matches!(
            h.pose,
            HumanPoseKind::StandingReading
                | HumanPoseKind::StandingPreparing
                | HumanPoseKind::SeatedWorking
        )
    {
        return (usual, 0.);
    }
    let direction = usual.normalize().lerp(target.normalize(), focus.engagement);
    // Eye rotation supplements head pitch. Looking down at a desk must not turn
    // the iris into the back of the orbit or require extreme near convergence.
    let yaw = direction.x.atan2(-direction.z).clamp(-0.38, 0.38);
    let pitch = direction.y.atan2(direction.xz().length()).min(0.24);
    let (pitch, follow) = if h.portrait().is_some() {
        // A common hard stop put almost every reader at exactly -0.52 rad.
        // Ease into the lower limit while preserving the ordering of targets.
        let extra = (-pitch - 0.23).max(0.);
        (pitch.max(-0.23) - extra / (1. + extra / 0.19), 0.25)
    } else {
        (pitch.max(-0.52), 0.20)
    };
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    (
        Vec3::new(sy * cp, sp, -cy * cp)
            * usual
                .length()
                .lerp(target.length().clamp(0.33, 1.10), focus.engagement),
        follow * (-pitch).max(0.),
    )
}

pub(super) struct EyeCharts {
    bones: [usize; 2],
    charts: [EyeChart; 2],
}

pub(super) struct EyeChart {
    origin: Vec3,
    forward: Vec3,
    u: Vec3,
    v: Vec3,
}

/// Unit axes shared by bind and animated charts. Mirror the second iris
/// without changing its pupil size or the two eyes' common fixation.
pub(super) fn basis(forward: Vec3, eye: usize) -> [Vec3; 2] {
    let right = forward.cross(Vec3::Y).normalize();
    [if eye == 0 { right } else { -right }, -right.cross(forward)]
}

impl EyeCharts {
    pub(super) fn new(
        optics: EyeOptics,
        fixation: Vec3,
        bones: [usize; 2],
        origins: [Vec3; 2],
        scale: f32,
    ) -> Self {
        // The rig's rest coordinates predate the per-person stature scale.
        let target = (origins[0] + origins[1]) * 0.5 + fixation / scale;
        let units = (2. * CHART_EXTENT * optics.iris_radius_m.clamp(0.004, 0.007)).recip()
            * if optics.metric_iris { scale } else { 1. };
        let charts = std::array::from_fn(|i| {
            let forward = (target - origins[i]).normalize();
            let [u, v] = basis(forward, i);
            EyeChart {
                origin: origins[i],
                forward,
                u: u * units,
                v: v * units,
            }
        });
        Self { bones, charts }
    }

    pub(super) fn for_bone(&self, bone: usize) -> Option<&EyeChart> {
        if bone == self.bones[0] {
            Some(&self.charts[0])
        } else if bone == self.bones[1] {
            Some(&self.charts[1])
        } else {
            None
        }
    }
}

impl EyeChart {
    pub(super) fn map_face(&self, corners: &mut [GarmentVertex; 4]) {
        let center = corners.iter().map(|p| p.rest).sum::<Vec3>() * 0.25;
        let anterior = (center - self.origin).dot(self.forward) > 0.;
        for corner in corners {
            let p = corner.rest - self.origin;
            corner.uv = if anterior {
                // The image clamps at its outer sclera. Keep UVs affine across
                // front triangles to avoid bending the iris on coarse eyeballs.
                Vec2::splat(0.5) + Vec2::new(p.dot(self.u), p.dot(self.v))
            } else {
                Vec2::ZERO
            };
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
