use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;
use rand::seq::IteratorRandom;

/// A sitter turns to a tablemate or glances down at the work surface, holds
/// their attention, then returns. Angles are relative to the fitted pose.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableAttention {
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub hold_until: f32,
    pub torso_share: f32,
}

impl TableAttention {
    pub(in super::super) fn sample(scene: &IndoorManifest, h: &IndoorHuman) -> Option<Self> {
        let surface = h.meeting_table(scene)?;
        let mut r = stream(h.seed, u64::from_le_bytes(*b"MeetLook"));
        if !r.random_bool(0.87) {
            return None;
        }
        let inv = Quat::from_rotation_y(-h.yaw);
        let bearing = |target: Vec3| {
            let d = inv * (target - h.position);
            (-d.x).atan2(-d.z)
        };
        let peer = scene
            .humans
            .iter()
            .filter(|p| p.id != h.id && p.meeting_table(scene).is_some_and(|s| s.id == surface.id))
            .map(|p| bearing(p.position))
            .filter(|angle| angle.abs() < 1.26)
            .choose(&mut r);
        let glance_down = r.random_bool(if h.pose == HumanPoseKind::SeatedWorking {
            0.64
        } else {
            0.22
        });
        let heading = if glance_down {
            bearing(surface.position).clamp(-0.52, 0.52)
        } else {
            peer.unwrap_or_else(|| bearing(surface.position)) + r.random_range(-0.18..0.18)
        };
        Some(Self {
            yaw_rad: (heading.clamp(-0.80, 0.80) - h.head_yaw).clamp(-0.84, 0.84),
            pitch_rad: if glance_down {
                r.random_range(-0.30..-0.12)
            } else {
                r.random_range(-0.09..0.13)
            },
            hold_until: r.random_range(0.43..0.71),
            torso_share: if h.worktop_contact.is_none() {
                r.random_range(0.24..0.51)
            } else {
                0.
            },
        })
    }

    pub(in super::super) fn valid(self) -> bool {
        (-0.84..=0.84).contains(&self.yaw_rad)
            && (-0.30..=0.13).contains(&self.pitch_rad)
            && (0.43..=0.71).contains(&self.hold_until)
            && (0.0..=0.51).contains(&self.torso_share)
    }

    /// A waist turn can press a folded sleeve into the shirt. The neck can
    /// still follow the same tablemate without moving the clothed chest.
    pub(crate) fn fit(mut self, body: &HumanAssembly) -> Self {
        if self.torso_share > 0. && body.tucked_forearms().contains(&true) {
            self.torso_share = 0.;
        }
        self
    }

    pub(in super::super) fn apply(self, clip: &mut Clip, h: &IndoorHuman, body: &HumanAssembly) {
        let joints = &body.local_joints;
        let lap = [0, 1].map(|i| poses::lap::palm_down(h, joints, i));
        let chest = cranial_rotation(joints, 0.);
        let rotation = |yaw, pitch, roll| {
            chest * Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll) * chest.inverse()
        };
        let ease = |t: f32| {
            let x = t.clamp(0., 1.);
            x * x * (3. - 2. * x)
        };
        let end = clip.0.len() - 1;
        for (i, f) in clip.0[1..end].iter_mut().enumerate() {
            let t = (i + 1) as f32 / end as f32;
            let excursion = |delay: f32| {
                ease((t - delay) / 0.26) * ease((0.94 + delay - t) / (0.94 - self.hold_until))
            };
            let look = excursion(0.);
            // The head leads the torso. Seat, pelvis, legs and feet retain the
            // authored fit. A planted palm always uses the neck-only path.
            let follow = self.torso_share * excursion(0.05);
            if follow > 0. {
                let turn = rotation(
                    self.yaw_rad * follow,
                    -(0.12 + self.pitch_rad.abs() * 0.40) * follow,
                    0.12 * self.yaw_rad * follow,
                );
                let m = pose::around(turn, joints[1], joints[1]);
                for bone in &mut f.bones[1..13] {
                    *bone = m * *bone;
                }
                for p in &mut f.joints[2..13] {
                    *p = m.transform_point3(*p);
                }
                for hand in f.fingers.iter_mut().flatten() {
                    for bone in hand.iter_mut() {
                        *bone = m * *bone;
                    }
                }
                for (side, &on_lap) in lap.iter().enumerate() {
                    if on_lap {
                        lift_from_lap(f, joints, 5 + 4 * side, h.stature / 1.75);
                    }
                }
                f.head = turn * f.head;
            }
            let head = rotation(self.yaw_rad * (look - follow), self.pitch_rad * look, 0.);
            let neck = f.joints[3];
            let m = pose::around(head, neck, neck);
            f.bones[4] = m * f.bones[4];
            f.joints[4] = m.transform_point3(f.joints[4]);
            f.head = head * f.head;
        }
    }
}
