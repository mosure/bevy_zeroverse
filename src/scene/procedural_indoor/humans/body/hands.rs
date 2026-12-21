//! Digit chains on the fitted Anny hand. All rotations act about the mapped
//! parent knuckle. The palm plane is measured on each hand independently.
use super::super::{rig, IndoorHuman};
use bevy::prelude::*;

pub(super) struct HandBones {
    wrist: usize,
    digits: [[usize; 3]; 5],
}

/// Shape the fingers relative to this person's fitted wrist, before
/// the seated gesture palette moves them. The shoulder solver and the
/// skinning pass must agree on whether this hand is still over the lap.
#[derive(Clone, Copy)]
struct Rest {
    spread: f32,
    bend: f32,
    cascade: f32,
}

impl Rest {
    fn at(h: &IndoorHuman, joints: &[Vec3], arm: usize, supported: bool) -> Option<Self> {
        let pose = h.pose_program.as_ref()?;
        let spread = pose.resting_spread?[arm];
        if pose.exercise.is_some()
            || (!supported && !super::super::poses::lap::palm_down(h, joints, arm))
        {
            return None;
        }
        let release = ((0.33 - pose.finger_curl[arm]) / 0.25).clamp(0., 1.);
        Some(Self {
            spread,
            bend: 0.125 + 0.22 * (1. - release),
            cascade: pose.finger_cascade.map_or(0.2, |v| v[arm]),
        })
    }

    fn finger(self, finger: usize, wrist: Mat4, forward: Vec3, ulnar: Vec3) -> (Vec3, f32) {
        let across = [-0.67, -0.08, 0.19, 0.52][finger - 1];
        let fan = forward + ulnar * (across * (0.02 + self.spread * 0.20));
        let curve = self.cascade * (finger - 1) as f32 / 3.;
        (
            wrist.transform_vector3(fan).normalize_or_zero(),
            self.bend + 0.53 * curve,
        )
    }
}

impl HandBones {
    pub(super) fn new(index: impl Fn(&str) -> usize, side: &str) -> Self {
        Self {
            wrist: index(&format!("wrist.{side}")),
            digits: std::array::from_fn(|f| {
                std::array::from_fn(|j| index(&format!("finger{}-{}.{side}", f + 1, j + 1)))
            }),
        }
    }

    pub(super) fn fit_gesture(
        &self,
        side: usize,
        heads: &[Vec3],
        pose: &[Mat4],
        floor: f32,
    ) -> super::super::activity::digits::FittedHand {
        let wrist = pose[self.wrist];
        let forward = heads[self.digits[2][0]] - heads[self.wrist];
        let across = heads[self.digits[4][0]] - heads[self.digits[1][0]];
        let dorsal = forward.cross(across) * if side == 0 { 1. } else { -1. };
        let axis = |v| wrist.transform_vector3(v).normalize_or_zero();
        let points = self
            .digits
            .map(|digit| digit.map(|i| pose[i].transform_point3(heads[i]) - floor * Vec3::Y));
        let neutral = self
            .digits
            .map(|digit| axis(heads[digit[1]] - heads[digit[0]]));
        super::super::activity::digits::FittedHand::new(points, neutral, axis(dorsal), axis(across))
    }

    pub(super) fn pose(
        &self,
        arm: usize,
        h: &IndoorHuman,
        joints: &[Vec3],
        heads: &[Vec3],
        parents: &[i64],
        transforms: &mut [Mat4],
    ) {
        let supported = h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]);
        let forward = heads[self.digits[2][0]] - heads[self.wrist];
        let across = heads[self.digits[4][0]] - heads[self.digits[1][0]];
        let dorsal =
            (forward.cross(across) * if arm == 0 { 1. } else { -1. }).normalize_or(Vec3::Y);
        let wrist = transforms[self.wrist];
        let opening = super::super::poses::PalmPose::free(h, joints, arm).map_or(0., |palm| {
            let pointing = h.pose_program.as_ref().unwrap().index_extension[arm];
            palm.opening * (1. - pointing)
        });
        let posture = h.pose_program.as_ref().and_then(|p| {
            p.free_hands
                .filter(|_| p.exercise.is_none())
                .map(|v| v[arm])
        });
        let fwd = forward.normalize_or(Vec3::NEG_Z);
        let ulnar = across.reject_from_normalized(fwd).normalize_or(Vec3::X);
        let palm_axis = joints[8 + arm * 4] - joints[7 + arm * 4];
        let rest = Rest::at(h, joints, arm, supported);
        let grip = h.pose_program.as_ref().and_then(|p| p.handle(arm));
        let normal = wrist.transform_vector3(dorsal).normalize_or_zero();
        for (f, digit) in self.digits.iter().enumerate() {
            // The shaped rest mesh is already fanned and flexed. Guide
            // each non-thumb digit about its own knuckles in the palm
            // frame. Leave opposition on its own anatomical axis.
            let resting = rest
                .filter(|_| f != 0)
                .map(|r| (r, r.finger(f, wrist, fwd, ulnar)));
            for (j, &i) in digit.iter().enumerate() {
                let parent = transforms[parents[i] as usize];
                let a = heads[i];
                let direction = if j < 2 {
                    heads[digit[j + 1]] - a
                } else {
                    a - heads[digit[1]]
                };
                if let Some(grip) = grip {
                    let (aim, weight) = grip.direction(f, j, parent.transform_point3(a));
                    transforms[i] = rig::point_finger(parent, a, direction, aim, weight);
                    continue;
                }
                if supported {
                    let end = a + direction * if j == 2 { 0.65 } else { 1. };
                    let fan = resting.map(|(r, (aim, _))| (aim, 0.94 - 0.44 * r.spread));
                    transforms[i] =
                        rig::supported_finger(wrist, a, end, parent.transform_point3(a), fan);
                    continue;
                }
                let Some(p) = &h.pose_program else { continue };
                if let Some((_, (aim, bend))) = resting {
                    // A relaxed little finger wraps farther around the
                    // leg than the index. Curl accumulates along the
                    // chain without the full bend of a grasp.
                    let target = aim - normal * (bend * [1., 1.78, 2.31][j]);
                    transforms[i] = rig::point_finger(parent, a, direction, target, 0.88);
                    continue;
                }
                if f == 0 {
                    if let Some(r) = rest {
                        // Open the thumb beside the index. The unsupported
                        // opposing thumb otherwise props up the whole palm.
                        let closure = posture.map_or(0.5, |p| p.opposition);
                        let angle = [1.08, 0.46, 0.18][j] * (0.76 + 0.47 * r.spread)
                            - [0.38, 0.86, 0.72][j] * closure;
                        let aim = fwd - angle * ulnar - (0.15 + 0.055 * j as f32) * dorsal;
                        transforms[i] = rig::point_finger(
                            parent,
                            a,
                            direction,
                            wrist.transform_vector3(aim),
                            [0.55, 0.62, 0.58][j],
                        );
                    } else if let Some(hand) = posture {
                        // Aim the thumb pad below the proximal index. The goal is
                        // expressed on this shaped palm, beyond the thumb's reach.
                        let knuckle = heads[self.digits[1][0]].lerp(heads[self.digits[1][1]], 0.84);
                        let pad_goal = knuckle + forward.length() * (0.075 * ulnar - 0.27 * dorsal);
                        let target = wrist.transform_point3(pad_goal) - parent.transform_point3(a);
                        let weight = [0.79, 0.64, 0.42][j];
                        transforms[i] = rig::point_finger(
                            parent,
                            a,
                            direction,
                            target,
                            hand.opposition * weight,
                        );
                    }
                    continue;
                }
                let mut basis = parent;
                if let Some(hand) = posture.filter(|_| j == 0) {
                    let angle = hand.spread_rad * [-0.82, -0.10, 0.37, 1.][f - 1];
                    let from = parent
                        .transform_vector3(direction)
                        .normalize_or(Vec3::NEG_Z);
                    let side = wrist
                        .transform_vector3(ulnar)
                        .reject_from_normalized(from)
                        .normalize_or_zero();
                    let (s, c) = angle.sin_cos();
                    basis = rig::point_finger(parent, a, direction, c * from + s * side, 1.);
                }
                let extension = if f == 1 { p.index_extension[arm] } else { 0. };
                if posture.is_some() || extension == 0. {
                    basis = rig::curl_finger(
                        basis,
                        a,
                        direction,
                        dorsal,
                        p.digit_flexion(arm, f + 1, j + 1),
                    );
                }
                if opening > 0. && j == 0 && extension == 0. {
                    // The shaped mesh has substantial resting flexion even
                    // at zero procedural curl. Release it in the palm plane
                    // without closing the sampled fan or moving a knuckle.
                    let bent = basis.transform_vector3(direction);
                    let flat = bent.reject_from_normalized(normal);
                    basis = rig::point_finger(basis, a, direction, flat, opening);
                }
                transforms[i] = if extension > 0. {
                    rig::point_finger(basis, a, direction, palm_axis, extension)
                } else {
                    basis
                };
            }
        }
    }
}
