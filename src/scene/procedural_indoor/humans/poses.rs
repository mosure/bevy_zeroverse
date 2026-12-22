//! Continuous end-effector programs, solved with fixed-length two-bone IK.
//! Activity labels describe the support context; they are not pose lookup tables.
use super::*;
#[cfg(test)]
pub(super) mod contact_tests;
pub(super) mod lap;
mod palm;
mod pan;
mod step;
pub use palm::PalmPose;
pub(super) use step::RestLane;

/// Resting contact on the writing side of a chair, in metres in
/// the occupant's frame. The other arm can gesture independently.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TabletArm {
    pub left_handed: bool,
    pub height_m: f32,
    pub lower_xz: Vec2,
    pub upper_xz: Vec2,
}

impl TabletArm {
    pub(super) fn index(self) -> usize {
        usize::from(!self.left_handed)
    }

    pub(super) fn matches_seat(self, scene: &IndoorManifest, h: &IndoorHuman) -> bool {
        use crate::scene::procedural_indoor::objects::chairs::TeachingSeat;
        if !h.pose.seated() || h.worktop_contact.is_some() {
            return false;
        }
        let Some(support) = h
            .chair
            .and_then(|id| scene.objects.get(id))
            .and_then(|chair| TeachingSeat::writing_support(chair, scene.generator_version))
        else {
            return false;
        };
        let elbow = 6 + 4 * self.index();
        let Some([elbow, wrist]) = h.joints.get(elbow..elbow + 2) else {
            return false;
        };
        // The elbow stays near the surface. A speaking occupant can
        // raise the wrist, within the length of their own forearm.
        support.left == self.left_handed
            && support.height() == self.height_m
            && support.bounds() == (self.lower_xz, self.upper_xz)
            && (0.015..0.15).contains(&(elbow.y - self.height_m))
            && (0.015..0.39).contains(&(wrist.y - self.height_m))
            && wrist.y - elbow.y <= h.arm_lengths()[1] * 0.85
    }
}

pub use pan::PanPosture;
pub(in crate::scene::procedural_indoor) use pan::VERSION as PAN_VERSION;
pub(super) mod table;
/// A zero-based place on a shared seat, including banks, booths and sofas. The height is measured
/// from its supporting floor to the top of the seat, in metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaitingSeat {
    pub bay: usize,
    pub seat_height_m: f32,
}

pub(super) const SEAT_FIT_TRAVEL_M: f32 = 0.045;
pub(super) const LAP_FIT_TRAVEL_M: f32 = 0.036;
pub(super) const SADDLE_FIT_TRAVEL_M: f32 = 0.065;
pub(super) const SADDLE_JOINT_SWEEP_M: f32 = 0.095;

impl WaitingSeat {
    /// Initial skeletal estimate. Skinning fits the actual seated body while
    /// both ankles remain planted on the floor.
    pub(super) fn pelvis_height(self, stature: f32) -> f32 {
        self.seat_height_m + 0.12 * (stature / 1.75)
    }
}

/// Fixation in the initial study space. All points are in the
/// actor's local frame, in metres, independent of any camera or scene IDs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyTarget {
    Page(Vec3),
    /// A writing board, display panel or print, including a standing viewer.
    Board(Vec3),
    Presenter(Vec3),
}

impl StudyTarget {
    pub fn point(self) -> Vec3 {
        match self {
            Self::Page(p) | Self::Board(p) | Self::Presenter(p) => p,
        }
    }

    pub(super) fn fits(self, pose: HumanPoseKind, head: Vec3) -> bool {
        let distance = self.point().distance(head);
        match self {
            Self::Page(_) => {
                matches!(
                    pose,
                    HumanPoseKind::SeatedListening | HumanPoseKind::SeatedWorking
                ) && (0.20..=1.6).contains(&distance)
            }
            Self::Board(_) if pose == HumanPoseKind::StandingReading => {
                (0.85..=8.2).contains(&distance)
            }
            Self::Board(_) | Self::Presenter(_) => {
                pose == HumanPoseKind::SeatedListening && (0.85..=24.2).contains(&distance)
            }
        }
    }
}

impl PoseProgram {
    pub fn page_target_m(&self) -> Option<Vec3> {
        match self.study_target_m? {
            StudyTarget::Page(point) => Some(point),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseProgram {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_fixation: Option<super::eyes::HandFixation>,
    /// Distance in metres from the eyes to the selected display or tablemate.
    /// Head orientation already encodes the direction. No scene IDs are needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seated_focus_m: Option<f32>,
    /// A visible point on a page, writing surface or presenter. Like
    /// head yaw and pitch, this describes the initial pose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study_target_m: Option<StudyTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<super::expression::Expression>,
    #[serde(default)]
    pub limb_proportions: morphology::LimbProportions,
    /// Fitted chair pan above the local floor. Older poses retain their original datum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chair_seat_height_m: Option<f32>,
    /// A deep seat or high front edge can call for a forward perch or heel lift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pan_posture: Option<PanPosture>,
    /// Reference the exposed top when refitting the shoulder and pelvis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tablet_arm: Option<TabletArm>,
    /// Distance drawn back from the usual floor-supported ankle position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seated_ankle_setback_m: Option<f32>,
    /// Installed stool and its front footrest, in actor-local metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stool_support: Option<super::super::objects::chairs::stool::SeatedSupport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting_seat: Option<WaitingSeat>,
    /// Installed equipment contacts expressed in person-local metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exercise: Option<exercise::ExerciseSupport>,
    /// Lower the standing pelvis for a knee-bent athletic ready stance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_drop_m: Option<f32>,
    /// Rear heel lift during double support for the still walking pose.
    /// The leading shoe remains flat. Programmed travel refits both feet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push_off_rad: Option<f32>,
    pub lean: Vec2,
    pub torso_twist: f32,
    pub weight_shift: f32,
    pub stance: f32,
    pub stride: f32,
    pub phase: f32,
    pub arm_reach: [f32; 2],
    pub arm_elevation: [f32; 2],
    pub arm_sweep: [f32; 2],
    pub elbow_pole: [f32; 2],
    pub foot_splay: [f32; 2],
    /// Neck rotation relative to the torso; radians. Positive pitch looks up.
    #[serde(default)]
    pub head_pitch: f32,
    #[serde(default)]
    pub head_roll: f32,
    /// Flexion per finger joint (radians), overridden for supported palms.
    #[serde(default)]
    pub finger_curl: [f32; 2],
    /// Additional flexion from index to little finger on each free hand, radians.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finger_cascade: Option<[f32; 2]>,
    /// Continuous index extension: zero follows the fingers, one points straight.
    #[serde(default)]
    pub index_extension: [f32; 2],
    /// Thumb opposition and knuckle spread of each unsupported hand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_hands: Option<[HandPosture; 2]>,
    /// Elbow-relative presentation of an unoccupied hand. On a cycle, a
    /// supported palm records the grip roll and opening. Omitted on older poses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palm_pose: Option<[PalmPose; 2]>,
    /// Finger spacing over a thigh or work surface, from close to relaxed.
    /// Separate from the fan of a gesturing hand. Older poses omit this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resting_spread: Option<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandPosture {
    /// Zero retains the open thumb. One brings its pad around the palm.
    pub opposition: f32,
    /// Signed change to the natural finger fan at the outer knuckles, radians.
    pub spread_rad: f32,
}

impl HandPosture {
    fn sample(seed: u64, pose: HumanPoseKind, pointing: [f32; 2]) -> [Self; 2] {
        let mut rng = stream(seed, u64::from_le_bytes(*b"PalmPose"));
        std::array::from_fn(|i| {
            let closure = match pose {
                HumanPoseKind::SeatedWorking | HumanPoseKind::StandingPreparing => {
                    rng.random_range(0.24..0.88)
                }
                HumanPoseKind::StandingPresenting
                | HumanPoseKind::SeatedTalking
                | HumanPoseKind::StandingConversation => rng.random_range(0.0..0.94),
                _ => rng.random_range(0.10..0.63),
            };
            let opposition = closure + (0.84 - closure) * pointing[i];
            Self {
                opposition,
                spread_rad: rng.random_range(-0.06..0.15) - 0.14 * opposition,
            }
        })
    }

    pub(super) fn valid(self) -> bool {
        (0.0..=1.0).contains(&self.opposition) && (-0.22..=0.16).contains(&self.spread_rad)
    }
}
impl PoseProgram {
    pub fn sample(seed: u64, pose: HumanPoseKind) -> Self {
        let mut rng = stream(seed, 44);
        let seated = pose.seated();
        let desk = pose == HumanPoseKind::SeatedWorking;
        let reading = matches!(
            pose,
            HumanPoseKind::StandingReading | HumanPoseKind::StandingPreparing
        );
        let presenting = pose == HumanPoseKind::StandingPresenting;
        let talking = matches!(
            pose,
            HumanPoseKind::SeatedTalking | HumanPoseKind::StandingConversation
        );
        // Contexts bias a continuous gesture program. Handedness, participation
        // of the second arm, reach and sweep are sampled independently; there
        // is no fixed "presentation arm" or catalogue of stored skeletons.
        let dominant = rng.random_range(0..2);
        let participation: f32 = rng.random();
        let expressiveness: f32 = rng.random();
        let active: [f32; 2] = std::array::from_fn(|i| {
            if desk || reading {
                return 1.;
            }
            let base = if presenting || talking {
                0.38 + 0.62 * expressiveness
            } else {
                expressiveness.powi(3) * 0.85
            };
            base * if i == dominant {
                1.
            } else {
                participation.powi(2)
            }
        });
        let pointing: [f32; 2] = std::array::from_fn(|i| {
            if (presenting || talking) && i == dominant && rng.random_bool(0.40) {
                rng.random_range(0.75..1.)
            } else {
                0.
            }
        });
        let arm_elevation = std::array::from_fn(|i| {
            if desk {
                rng.random_range(-0.79..-0.55)
            } else if reading {
                rng.random_range(-0.95..-0.55)
            } else {
                let rest = rng.random_range(-1.50..-1.18);
                let gesture = if presenting {
                    rng.random_range(-0.22..0.88)
                } else {
                    rng.random_range(-0.55..0.55)
                };
                rest + (gesture - rest) * active[i].sqrt().max(pointing[i])
            }
        });
        let mut program = Self {
            limb_proportions: morphology::LimbProportions::sample(seed),
            chair_seat_height_m: None,
            pan_posture: None,
            tablet_arm: None,
            seated_ankle_setback_m: None,
            stool_support: None,
            waiting_seat: None,
            exercise: None,
            push_off_rad: None,
            ready_drop_m: (pose == HumanPoseKind::CourtPractice)
                .then(|| rng.random_range(0.06..0.14)),
            lean: Vec2::new(
                rng.random_range(-0.065..0.065),
                rng.random_range(-0.14..0.045),
            ),
            torso_twist: rng.random_range(-1_f32..1.)
                * if desk || pose == HumanPoseKind::StandingPreparing {
                    0.22
                } else if seated {
                    0.42
                } else {
                    0.62
                },
            weight_shift: rng.random_range(-0.035..0.035),
            stance: rng.random_range(0.19..0.36),
            stride: rng.random_range(0.0..if seated { 0.12 } else { 0.28 }),
            phase: rng.random_range(0.0..TAU),
            arm_reach: std::array::from_fn(|i| {
                if desk || reading {
                    rng.random_range(0.45..0.88)
                } else {
                    let rest = rng.random_range(0.92..0.99);
                    let gesture = rng.random_range(0.48..0.86) + pointing[i] * 0.10;
                    rest + (gesture - rest) * active[i]
                }
            }),
            arm_elevation,
            arm_sweep: std::array::from_fn(|i| {
                if desk || reading {
                    rng.random_range(-0.25..0.10)
                } else {
                    rng.random_range(0.02..0.22) + active[i] * rng.random_range(-0.18..1.15)
                }
            }),
            elbow_pole: std::array::from_fn(|_| rng.random_range(0.10..0.8)),
            foot_splay: std::array::from_fn(|_| rng.random_range(0.01..0.22)),
            head_pitch: if reading || desk {
                rng.random_range(-0.32..0.04)
            } else {
                rng.random_range(-0.22..0.26)
            },
            expression: Some(super::expression::Expression::sample(seed, pose)),
            hand_fixation: super::eyes::HandFixation::sample(seed, pose),
            seated_focus_m: None,
            study_target_m: None,
            head_roll: rng.random_range(-0.10..0.10),
            finger_curl: std::array::from_fn(|i| {
                let open = rng.random_range(0.08..0.32);
                let relaxed = open * (1. - 0.56 * active[i]);
                relaxed + (0.76 - relaxed) * pointing[i]
            }),
            finger_cascade: {
                let mut hands = stream(seed, 0x48414e44504f5345);
                Some(std::array::from_fn(|_| hands.random_range(0.08..0.32)))
            },
            index_extension: pointing,
            free_hands: Some(HandPosture::sample(seed, pose, pointing)),
            palm_pose: PalmPose::sample(seed, pose),
            resting_spread: (seated && pose != HumanPoseKind::Cycling).then(|| {
                let mut hands = stream(seed, u64::from_le_bytes(*b"LapHands"));
                let common = hands.random_range(0.0..1.);
                std::array::from_fn(|_| 0.38 * common + 0.62 * hands.random_range(0.0..1.))
            }),
        };
        program.fit_free_arms(seed, pose);
        program
    }

    /// Ordinary walking counter-swings the arm opposite the advancing foot.
    /// The neutral arm hangs beside the hip with a slightly flexed elbow.
    /// Expressive and supported arms keep their own purpose-specific targets.
    fn fit_free_arms(&mut self, seed: u64, pose: HumanPoseKind) {
        let walking = pose == HumanPoseKind::StandingWalking;
        if !walking && pose != HumanPoseKind::StandingRelaxed {
            return;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"FreeArms"));
        if !walking && !r.random_bool(0.76) {
            return;
        }
        let one_gesture = r.random_bool(if walking { 0.14 } else { 0.28 });
        let gesture_side = r.random_range(0..2);
        let swing = r.random_range(0.50..0.86) * self.phase.sin() * self.stride;
        let lead = if walking {
            r.random_range(0.012..0.055)
        } else {
            r.random_range(-0.018..0.072)
        };
        let arm = self.limb_proportions.reference_arm_length_m();
        for (i, side) in [-1., 1.].into_iter().enumerate() {
            if one_gesture && i == gesture_side {
                continue;
            }
            let forward =
                lead + r.random_range(-0.012..0.012) + if walking { side * swing } else { 0. };
            let outward: f32 = r.random_range(0.016..0.057);
            let reach = arm * r.random_range(0.88..0.97);
            let drop = (reach * reach - forward * forward - outward * outward)
                .max(0.)
                .sqrt();
            self.aim_wrist(i, Vec3::new(side * outward, -drop, -forward), 1.75);
        }
    }
    pub(super) fn digit_flexion(&self, arm: usize, finger: usize, joint: usize) -> f32 {
        let curl = self.finger_curl[arm];
        if let Some(cascade) = self.finger_cascade.filter(|_| self.exercise.is_none()) {
            let across = (finger - 2) as f32 / 3.;
            // Interphalangeal joints couple, with less rotation at the fingertip.
            ((curl + across * cascade[arm]) * [0.85, 1.0, 0.54][joint - 1]).min(1.05)
        } else {
            curl
        }
    }
    pub(super) fn torso_rotation(&self) -> Quat {
        Quat::from_rotation_y(self.torso_twist)
            * Quat::from_rotation_x(self.lean.y)
            * Quat::from_rotation_z(-self.lean.x)
    }

    /// Set a wrist target in torso space, respecting the arm lengths used by the pose solver.
    pub(super) fn aim_wrist(&mut self, arm: usize, delta: Vec3, stature: f32) {
        let side = if arm == 0 { -1. } else { 1. };
        self.arm_elevation[arm] = delta.y.atan2(delta.xz().length());
        self.arm_sweep[arm] = (side * delta.x).atan2(-delta.z);
        let arm_length = self.limb_proportions.reference_arm_length_m() * stature / 1.75;
        self.arm_reach[arm] = (delta.length() / arm_length).clamp(0.25, 0.98);
    }
    pub fn solve(&self, stature: f32, build: f32, shoulder_width: f32, seated: bool) -> Vec<Vec3> {
        let s = stature / 1.75;
        let cycle = self.exercise.as_ref().and_then(|v| v.cycle());
        let hip_half_span = 0.092 * build.sqrt() * s;
        let support = self.stool_support.filter(|_| seated);
        let foot = Vec3::new(0., -0.06, -0.17 * s);
        let (forward, lift, toe_offset) = self
            .pan_posture
            .filter(|_| seated)
            .map_or((0., 0., foot), |posture| posture.pivot(foot));
        let mut pelvis = Vec3::new(
            self.weight_shift,
            if let Some(place) = self.waiting_seat.filter(|_| seated) {
                place.pelvis_height(stature)
            } else if let Some(pan) = self.chair_seat_height_m.filter(|_| seated) {
                // Initial floor-to-hip estimate for an upright, weight-bearing
                // pose. The skin fit refines it with the person's own anatomy.
                pan + 0.10 * s
            } else {
                support.map_or(0.585, |p| p.seat_height_m + 0.115)
            },
            0.015 - forward,
        );
        if !seated {
            let horizontal = [-1.0, 1.0]
                .into_iter()
                .map(|side| {
                    let hip = Vec2::new(self.weight_shift + side * hip_half_span, 0.015);
                    let ankle = Vec2::new(
                        side * self.stance * 0.5,
                        side * self.stride * self.phase.sin(),
                    );
                    hip.distance_squared(ankle)
                })
                .fold(0.0, f32::max);
            let extension = self.limb_proportions.reference_leg_length_m() * s * 0.987;
            pelvis.y = 0.105 + (extension.powi(2) - horizontal).max(0.1).sqrt();
            pelvis.y -= self.ready_drop_m.unwrap_or(0.);
            if matches!(
                self.exercise,
                Some(exercise::ExerciseSupport::Treadmill { .. })
            ) {
                pelvis.y -= 0.04 * s;
            }
        }
        if let Some(mount) = cycle {
            let forward = (0.043 + (self.lean.y.abs() - 0.60) * 0.05) * s;
            let shift = if self.palm_pose.is_some() {
                exercise::PELVIS_SETBACK_M
            } else {
                0.
            };
            pelvis = mount.saddle + Vec3::new(self.weight_shift, 0.14 * s, shift - forward);
        } else if let Some(support) = &self.exercise {
            pelvis.y += support.sole_heights()[0];
        }
        let torso = self.torso_rotation();
        // Trade leg length against the three trunk segments at fixed stature.
        // The head and the independently measured arm lengths keep their scale.
        let trunk_scale = s * (1. - self.limb_proportions.leg_length_offset_m / 0.55);
        let waist = pelvis + torso * Vec3::Y * 0.15 * trunk_scale;
        let chest = pelvis + torso * Vec3::Y * 0.43 * trunk_scale;
        let neck = pelvis + torso * Vec3::Y * 0.55 * trunk_scale;
        let head = neck + torso * Vec3::new(0.0, 0.13, -0.006) * s;
        let mut joints = vec![pelvis, waist, chest, neck, head];
        let [upper, forearm] = self.limb_proportions.arm_lengths(s);
        let [thigh, shin] = self.limb_proportions.leg_lengths(s);
        for (i, side) in [-1.0, 1.0].into_iter().enumerate() {
            let shoulder = chest + torso * Vec3::new(side * shoulder_width * 0.5, -0.005, 0.0);
            let elevation = self.arm_elevation[i];
            let sweep = self.arm_sweep[i];
            let direction = Vec3::new(
                side * sweep.sin() * elevation.cos(),
                elevation.sin(),
                -sweep.cos() * elevation.cos(),
            );
            let goal = shoulder
                + torso
                    * direction
                    * (self.limb_proportions.reference_arm_length_m() * s * self.arm_reach[i]);
            let grip = self.handle(i);
            let (goal, lateral) = match (cycle, grip) {
                (Some(m), Some(g)) => (g.wrist(s), g.elbow_pole(self.lean.y, m.saddle.y, s)),
                (Some(m), None) => (m.wrist(i, s), 0.25),
                (None, _) => (goal, 0.25),
            };
            let (elbow, wrist) = two_bone(
                shoulder,
                goal,
                // A mostly downward pole keeps resting elbows near the torso.
                torso * Vec3::new(side * lateral, -1., self.elbow_pole[i] * 0.25),
                upper,
                forearm,
            );
            let hand_dir = if let Some(grip) = grip {
                grip.knuckle() - wrist
            } else {
                cycle.map_or(wrist - elbow, |m| m.grips[i] + Vec3::Y * 0.014 - wrist)
            };
            let hand = wrist + hand_dir.normalize_or(Vec3::NEG_Y) * 0.075 * s;
            joints.extend([shoulder, elbow, wrist, hand]);
        }
        for (i, side) in [-1.0, 1.0].into_iter().enumerate() {
            let hip = pelvis + Vec3::new(side * hip_half_span, 0.0, 0.0);
            let stride = side * self.stride * self.phase.sin();
            let (lift, toe_offset) =
                if let Some(pitch) = self.push_off_rad.filter(|_| stride > 0. && !seated) {
                    let rolled = Quat::from_rotation_x(-pitch) * foot;
                    (foot.y - rolled.y, rolled)
                } else {
                    (lift, toe_offset)
                };
            let goal = Vec3::new(
                side * self.stance * 0.5,
                0.105 + lift,
                if seated {
                    let z =
                        -0.34 * s + stride + self.seated_ankle_setback_m.unwrap_or(0.) - forward;
                    self.pan_posture
                        .map_or(z, |pan| pan.ankle_z(i, z, s, build))
                } else {
                    stride
                },
            );
            let goal = support.map_or(goal, |p| p.foot_goal(goal, stature));
            let goal = match (&self.exercise, cycle) {
                (_, Some(mount)) => mount.ankle(i, s),
                (Some(support), None) => goal + Vec3::Y * support.sole_heights()[i],
                _ => goal,
            };
            let pole = if cycle.is_some() && self.palm_pose.is_some() {
                pedal_pole(
                    (goal - hip).normalize_or(Vec3::NEG_Y),
                    side,
                    self.foot_splay[i],
                )
            } else {
                let lateral = if cycle.is_some() { 0.43 } else { 0.12 };
                Vec3::new(side * lateral, 0., -1.)
            };
            let (knee, ankle) = two_bone(hip, goal, pole, thigh, shin);
            let toe = ankle + Quat::from_rotation_y(-side * self.foot_splay[i]) * toe_offset;
            joints.extend([hip, knee, ankle, toe]);
        }
        if seated && self.free_hands.is_some() && self.exercise.is_none() {
            lap::fit(
                &mut joints,
                s,
                build,
                self.resting_spread.map(|_| torso * Vec3::X),
            );
        }
        joints
    }
}
/// Bend forwards in the bike's plane. A fixed pole in body space
/// splays both knees out towards the elbows as the cranks rise.
/// Measure the outward bend relative to each ankle axis instead.
pub(super) fn pedal_pole(axis: Vec3, side: f32, toe: f32) -> Vec3 {
    let forward = Vec3::X.cross(axis).normalize_or(Vec3::NEG_Z);
    let outward = axis.cross(forward);
    forward + outward * (side * (0.063 + toe))
}

/// Clamps unreachable goals to the limb's feasible annulus, retaining both bone
/// lengths. Pole projection controls swivel without discontinuous Euler angles.
pub(super) fn two_bone(
    root: Vec3,
    target: Vec3,
    pole: Vec3,
    upper: f32,
    lower: f32,
) -> (Vec3, Vec3) {
    let delta = target - root;
    let direction = delta.normalize_or(Vec3::NEG_Y);
    let distance = delta
        .length()
        .clamp((upper - lower).abs() + 0.0001, upper + lower - 0.0001);
    let endpoint = root + direction * distance;
    let along = (upper * upper + distance * distance - lower * lower) / (2.0 * distance);
    let perpendicular =
        (pole - direction * pole.dot(direction)).normalize_or(direction.any_orthonormal_vector());
    let bend = (upper * upper - along * along).max(0.0).sqrt();
    (root + direction * along + perpendicular * bend, endpoint)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_arms_counter_swing_during_strides_and_can_hang_at_rest() {
        let mut strides = 0;
        let mut opposed = 0;
        let mut behind = [0; 2];
        let mut both_hanging = 0;
        let mut expressive = 0;
        for seed in 0..1024 {
            for walking in [false, true] {
                let pose = if walking {
                    HumanPoseKind::StandingWalking
                } else {
                    HumanPoseKind::StandingRelaxed
                };
                let p = PoseProgram::sample(seed, pose);
                let j = p.solve(1.75, 1., 0.39, false);
                let wrists =
                    [5, 9].map(|start| p.torso_rotation().inverse() * (j[start + 2] - j[start]));
                let lengths = p.limb_proportions.arm_lengths(1.);
                for (side, arm) in [5, 9].into_iter().enumerate() {
                    assert!((j[arm].distance(j[arm + 1]) - lengths[0]).abs() < 1e-5);
                    assert!((j[arm + 1].distance(j[arm + 2]) - lengths[1]).abs() < 1e-5);
                    if walking && wrists[side].z > 0.025 {
                        behind[side] += 1;
                    }
                }
                if walking {
                    let feet = j[15].z - j[19].z;
                    if feet.abs() > 0.10 {
                        strides += 1;
                        opposed += usize::from(feet * (wrists[0].z - wrists[1].z) < 0.);
                    }
                } else {
                    both_hanging +=
                        usize::from(wrists.iter().all(|w| w.y < -0.38 && w.xz().length() < 0.13));
                    expressive += usize::from(wrists.iter().any(|w| w.xz().length() > 0.20));
                }
            }
        }
        println!("opposed arm swing on {opposed}/{strides} walking poses with separated feet; wrists behind the shoulder {behind:?}/1024; relaxed standing with both arms low {both_hanging}/1024, with a forward or outward gesture {expressive}/1024");
        assert!(strides > 450 && opposed * 100 > strides * 88 && behind.iter().all(|&n| n > 120));
        assert!((430..850).contains(&both_hanging) && expressive > 95);
    }

    #[test]
    fn gesture_distribution_is_balanced_continuous_and_anatomical() {
        let mut high = [0; 2];
        let mut pointing = [0; 2];
        let mut both = 0;
        let mut twists = [0; 2];
        let mut endpoints = std::collections::HashSet::new();
        for seed in 0..2048 {
            let pose = PoseProgram::sample(seed, HumanPoseKind::StandingPresenting);
            assert_eq!(
                pose,
                PoseProgram::sample(seed, HumanPoseKind::StandingPresenting)
            );
            let s = 1.50 + (seed % 46) as f32 * 0.01;
            let p = pose.solve(s, 1.0, 0.37 * s / 1.75, false);
            let raised = [p[7].y > p[5].y, p[11].y > p[9].y];
            both += usize::from(raised.iter().all(|v| *v));
            for i in 0..2 {
                high[i] += usize::from(raised[i]);
                pointing[i] += usize::from(pose.index_extension[i] > 0.7);
                // Wrists remain on their own side, outside the torso's centre.
                let arm = 5 + i * 4;
                assert!(
                    (p[arm + 2] - p[2]).dot((p[9] - p[5]).normalize())
                        * if i == 0 { -1. } else { 1. }
                        > 0.07
                );
                assert!(
                    (p[arm].distance(p[arm + 1]) - pose.limb_proportions.arm_lengths(s / 1.75)[0])
                        .abs()
                        < 1e-5
                );
            }
            twists[usize::from(pose.torso_twist > 0.)] +=
                usize::from(pose.torso_twist.abs() > 0.35);
            endpoints.insert(p[7].to_array().map(f32::to_bits));
        }
        assert!(high.iter().all(|&n| n > 200), "raised arms {high:?}");
        assert!(pointing.iter().all(|&n| n > 300), "pointing {pointing:?}");
        assert!((high[0] as f32 / high[1] as f32 - 1.).abs() < 0.25);
        assert!(both > 50 && twists.iter().all(|&n| n > 350));
        assert_eq!(endpoints.len(), 2048);
    }

    #[test]
    fn study_targets_replay_in_person_space_and_require_a_plausible_distance() {
        use HumanPoseKind::{SeatedListening, SeatedWorking};
        let mut program = PoseProgram::sample(37, SeatedListening);
        let head = Vec3::Y * 1.27;
        let paper = head + Vec3::new(0.15, -0.5, -0.39);
        let stage = head + Vec3::new(-1., 0.31, -4.);
        for goal in [
            StudyTarget::Page(paper),
            StudyTarget::Board(stage),
            StudyTarget::Presenter(stage),
        ] {
            assert!(goal.fits(SeatedListening, head));
            program.study_target_m = Some(goal);
            let replay: PoseProgram =
                serde_json::from_slice(&serde_json::to_vec(&program).unwrap()).unwrap();
            assert_eq!(replay, program);
        }
        assert!(!StudyTarget::Board(paper).fits(SeatedListening, head));
        assert!(!StudyTarget::Page(stage).fits(SeatedListening, head));
        assert!(!StudyTarget::Presenter(stage).fits(SeatedWorking, head));
        assert!(!StudyTarget::Board(Vec3::NAN).fits(SeatedListening, head));
        assert!(!StudyTarget::Presenter(100. * stage).fits(SeatedListening, head));
    }

    #[test]
    fn legacy_program_defaults_keep_unrecorded_head_and_hand_motion_neutral() {
        let program = PoseProgram::sample(42, HumanPoseKind::StandingPresenting);
        let mut json = serde_json::to_value(program).unwrap();
        for key in [
            "head_pitch",
            "head_roll",
            "finger_curl",
            "finger_cascade",
            "free_hands",
            "expression",
            "palm_pose",
            "resting_spread",
            "hand_fixation",
            "seated_focus_m",
            "study_target_m",
            "index_extension",
            "limb_proportions",
        ] {
            json.as_object_mut().unwrap().remove(key);
        }
        let decoded: PoseProgram = serde_json::from_value(json).unwrap();
        assert!(decoded.palm_pose.is_none());
        assert!(decoded.resting_spread.is_none());
        assert!(decoded.hand_fixation.is_none());
        assert!(decoded.seated_focus_m.is_none());
        assert!(decoded.study_target_m.is_none());
        assert_eq!(decoded.head_pitch, 0.);
        assert_eq!(decoded.head_roll, 0.);
        assert_eq!(decoded.finger_curl, [0.; 2]);
        assert!(decoded.free_hands.is_none());
        assert_eq!(decoded.digit_flexion(1, 5, 2), 0.);
        assert_eq!(decoded.index_extension, [0.; 2]);
        assert_eq!(decoded.limb_proportions.arm_lengths(1.), [0.29, 0.26]);
    }
    #[test]
    fn continuous_program_preserves_limb_lengths_and_replays() {
        let mut endpoints = std::collections::HashSet::new();
        for seed in 0..1024 {
            for seated in [false, true] {
                let pose = if seated {
                    HumanPoseKind::SeatedWorking
                } else {
                    HumanPoseKind::StandingRelaxed
                };
                let program = PoseProgram::sample(seed, pose);
                let joints = program.solve(1.75, 1.0, 0.43, seated);
                assert_eq!(joints, program.solve(1.75, 1.0, 0.43, seated));
                let [upper, forearm] = program.limb_proportions.arm_lengths(1.);
                let [thigh, shin] = program.limb_proportions.leg_lengths(1.);
                assert!(
                    (upper + forearm - program.limb_proportions.reference_arm_length_m()).abs()
                        < 1e-6
                        && (thigh + shin - program.limb_proportions.reference_leg_length_m()).abs()
                            < 1e-6
                );
                for i in [5, 9] {
                    assert!((joints[i].distance(joints[i + 1]) - upper).abs() < 1e-5);
                    assert!((joints[i + 1].distance(joints[i + 2]) - forearm).abs() < 1e-5);
                }
                for i in [13, 17] {
                    assert!((joints[i].distance(joints[i + 1]) - thigh).abs() < 1e-5);
                    assert!((joints[i + 1].distance(joints[i + 2]) - shin).abs() < 1e-5);
                    assert!((joints[i + 2].y - 0.105).abs() < 1e-5);
                }
                endpoints.insert(joints[7].to_array().map(f32::to_bits));
            }
        }
        assert_eq!(endpoints.len(), 2048);
    }
}
