//! Contact poses fitted to installed exercise stations and exported with their support.
use super::*;
use crate::scene::procedural_indoor::{layout::IndoorObject, objects::public::cardio};
use rand::seq::SliceRandom;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CycleContacts {
    pub saddle: Vec3,
    pub pedals: [Vec3; 2],
    pub grips: [Vec3; 2],
}

impl CycleContacts {
    pub(super) fn ankle(&self, side: usize, scale: f32) -> Vec3 {
        self.pedals[side] + Vec3::new(0., 0.099, 0.082) * scale
    }
    pub(super) fn wrist(&self, side: usize, scale: f32) -> Vec3 {
        self.grips[side] + Vec3::new(0., 0.047, 0.061) * scale
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ExerciseSupport {
    Cycle {
        station: usize,
        contacts: CycleContacts,
    },
    Treadmill {
        station: usize,
        center_m: Vec3,
        pitch_radians: f32,
        usable_m: Vec2,
    },
    Mat {
        station: usize,
        top_m: f32,
    },
}

impl ExerciseSupport {
    pub fn station(&self) -> usize {
        match *self {
            Self::Cycle { station, .. }
            | Self::Mat { station, .. }
            | Self::Treadmill { station, .. } => station,
        }
    }
    pub(super) fn cycle(&self) -> Option<&CycleContacts> {
        match self {
            Self::Cycle { contacts, .. } => Some(contacts),
            _ => None,
        }
    }
    pub(super) fn sole_heights(&self) -> [f32; 2] {
        match *self {
            Self::Cycle { contacts, .. } => contacts.pedals.map(|p| p.y),
            Self::Mat { top_m, .. } => [top_m; 2],
            Self::Treadmill { .. } => [0.; 2],
        }
    }
    fn installed(o: &IndoorObject) -> Option<Self> {
        let station = o.id;
        match o.kind {
            ObjectKind::StationaryBike => {
                let cardio::Equipment::Cycle(fit) = cardio::parameters(o) else {
                    return None;
                };
                let (saddle, pedals, grips) = fit.contacts(o.size);
                // Equipment faces +Z, Anny faces -Z. Use an exact half turn.
                let local = |p: Vec3| Vec3::new(-p.x, p.y, -p.z);
                Some(Self::Cycle {
                    station,
                    contacts: CycleContacts {
                        saddle: local(saddle),
                        pedals: pedals.map(local),
                        grips: grips.map(local),
                    },
                })
            }
            ObjectKind::Treadmill => {
                let cardio::Equipment::Treadmill(fit) = cardio::parameters(o) else {
                    return None;
                };
                let (belt, usable_m) = fit.belt(o.size);
                let flip = Quat::from_xyzw(0., 1., 0., 0.);
                let deck = Transform::from_translation(flip * belt.translation)
                    .with_rotation(flip * belt.rotation * flip.inverse());
                Some(Self::Treadmill {
                    station,
                    center_m: deck.translation,
                    pitch_radians: deck.rotation.to_euler(EulerRot::XYZ).0,
                    usable_m,
                })
            }
            ObjectKind::ExerciseMat => Some(Self::Mat {
                station,
                top_m: o.size.y,
            }),
            _ => None,
        }
    }
}

fn contacts_fit(person: &IndoorHuman, o: &IndoorObject, support: &ExerciseSupport) -> bool {
    if person.joints.len() != HUMAN_BONE_NAMES.len() {
        return false;
    }
    let scale = person.stature / 1.75;
    match support {
        ExerciseSupport::Cycle { contacts, .. } => {
            person.pose == HumanPoseKind::Cycling
                && o.position.distance(person.position) < 0.001
                && (person.yaw - o.yaw).cos() < -0.99999
                && (0..2).all(|i| {
                    let leg = 13 + 4 * i;
                    let [hip, knee, ankle] = [leg, leg + 1, leg + 2].map(|j| person.joints[j]);
                    // The saddle nose has to pass between the proximal thighs.
                    // An almost vertical thigh or a locked knee may reach the
                    // pedal but cannot bear weight on this saddle setting.
                    hip.z - knee.z > hip.distance(knee) * 0.29
                        && hip.distance(knee) + knee.distance(ankle) - hip.distance(ankle)
                            > 0.020 * scale
                        && ankle.distance(contacts.ankle(i, scale)) < 0.009
                        && person.joints[7 + 4 * i].distance(contacts.wrist(i, scale)) < 0.009
                })
        }
        ExerciseSupport::Treadmill { usable_m, .. } => {
            person.pose == HumanPoseKind::TreadmillWalking
                && person.position.distance(o.position) < 0.001
                && (person.yaw - o.yaw).cos() < -0.99999
                && [15, 19].into_iter().all(|i| {
                    let ankle = person.joints[i];
                    ankle.x.abs() + 0.08 * scale < usable_m.x * 0.5
                        && ankle.z.abs() + 0.26 * scale < usable_m.y * 0.5
                        && (ankle.y - 0.105).abs() < 0.012
                })
        }
        ExerciseSupport::Mat { top_m, .. } => {
            let tf = o.transform().compute_affine().inverse() * person.transform().compute_affine();
            person.pose == HumanPoseKind::StandingStretching
                && (person.position.y - o.position.y).abs() < 0.001
                && (person.yaw - o.yaw).cos() < -0.96
                && [15, 19].into_iter().all(|i| {
                    let ankle = person.joints[i];
                    let forward = (person.joints[i + 1] - ankle)
                        .with_y(0.)
                        .normalize_or(Vec3::NEG_Z);
                    (ankle.y - top_m - 0.105).abs() < 0.008
                        && [-0.07, 0.22].into_iter().all(|reach| {
                            tf.transform_point3(ankle + forward * reach * scale)
                                .xz()
                                .abs()
                                .cmple(o.size.xz() * 0.5 - Vec2::splat(0.085 * scale))
                                .all()
                        })
                })
        }
    }
}

pub(super) fn valid(scene: &IndoorManifest, person: &IndoorHuman) -> bool {
    let Some(support) = person.exercise_support() else {
        return false;
    };
    let Some(o) = scene.objects.get(support.station()) else {
        return false;
    };
    !o.neighbor
        && !person.neighbor
        && person.chair.is_none()
        && person.workstation.is_none()
        && person.worktop_contact.is_none()
        && person.waiting_seat().is_none()
        && ExerciseSupport::installed(o).as_ref() == Some(support)
        && contacts_fit(person, o, support)
        && !scene.humans.iter().any(|other| {
            other.id != person.id
                && other
                    .exercise_support()
                    .is_some_and(|v| v.station() == o.id)
        })
}

fn exercise_wear(person: &mut IndoorHuman) {
    let Some(a) = &mut person.appearance else {
        return;
    };
    let mut r = stream(person.seed, u64::from_le_bytes(*b"SportKit"));
    a.garment.trouser_coverage = match r.random_range(0..5) {
        0 | 1 => r.random_range(0.02..0.20),
        2 => r.random_range(0.40..0.69),
        _ => r.random_range(0.81..0.95),
    };
    a.garment.trouser_ease = r.random_range(0.004..0.012);
    a.garment.leg_straightness = r.random_range(0.12..0.56);
    a.garment.hem_width = r.random_range(0.73..0.97);
    a.footwear.leather = r.random_range(0.04..0.36);
    a.footwear.collar_raise = r.random_range(0.001..0.018);
    a.footwear.laces = r.random_range(3..=6);
    a.footwear.dye_trainers(person.seed);
    a.garment.fit_top(person.seed, person.outfit);
    a.garment
        .fit_legwear(person.seed, person.outfit, Some(person.pose));
    a.garment_ease = r.random_range(0.004..0.019);
    if let Some(c) = &mut a.footwear.construction {
        c.apron = false;
    }
}

fn fit_person(
    person: &mut IndoorHuman,
    support: ExerciseSupport,
    family: usize,
    r: &mut rand_chacha::ChaCha8Rng,
) {
    person.outfit = if r.random_bool(0.85) {
        HumanOutfit::Tee
    } else {
        HumanOutfit::Polo
    };
    exercise_wear(person);
    let p = person.pose_program.as_mut().expect("sampled pose");
    p.exercise = Some(support);
    person.head_yaw = r.random_range(-0.26..0.26);
    p.torso_twist = r.random_range(-0.09..0.09);
    p.foot_splay = [0.04; 2];
    if support.cycle().is_some() {
        p.lean = Vec2::new(r.random_range(-0.035..0.035), -r.random_range(0.38..0.90));
        p.weight_shift *= 0.35;
        p.head_pitch = r.random_range(0.08..0.38);
        p.finger_curl = [r.random_range(0.46..0.75); 2];
    } else if matches!(support, ExerciseSupport::Treadmill { .. }) {
        p.stance = r.random_range(0.115..0.17);
        p.stride = r.random_range(0.11..0.17) * person.stature / 1.75;
        p.phase = std::f32::consts::FRAC_PI_2;
        p.ready_drop_m = None;
        p.lean = Vec2::new(0., -r.random_range(0.04..0.12));
        p.arm_elevation = [-1.15; 2];
        p.arm_sweep = [0.35; 2];
        p.arm_reach = [0.70; 2];
        // Knee flexion leaves room for the swing foot without stretching a leg.
        p.weight_shift *= 0.25;
    } else {
        let lead = if r.random_bool(0.5) { 1. } else { -1. };
        p.stance = r.random_range(0.18..0.28);
        p.stride = if family == 1 {
            r.random_range(0.25..0.37)
        } else {
            r.random_range(0.008..0.10)
        };
        p.phase = lead * PI * 0.5;
        p.lean = Vec2::new(
            if family == 2 { 0.20 * lead } else { 0. },
            r.random_range(-0.10..0.03),
        );
        p.arm_reach = [r.random_range(0.89..0.97); 2];
        for (i, side) in [-1., 1.].into_iter().enumerate() {
            (p.arm_elevation[i], p.arm_sweep[i]) = match family {
                0 => (r.random_range(1.08..1.43), r.random_range(0.2..0.8)),
                1 => (
                    r.random_range(-0.10..0.16),
                    if side == lead { 0.26 } else { 2.58 },
                ),
                _ if side == lead => (r.random_range(1.25..1.49), 0.38),
                _ => (r.random_range(-1.21..-0.93), 0.72),
            };
        }
    }
    person.joints = p.solve(
        person.stature,
        person.build,
        person.shoulder_width,
        person.pose.seated(),
    );
    update_bounds(person);
}

pub(super) fn populate(scene: &mut IndoorManifest, density: f32) {
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"RecUsers"));
    let mut stations: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| {
            !o.neighbor
                && (matches!(o.kind, ObjectKind::StationaryBike | ObjectKind::ExerciseMat)
                    || (scene.generator_version >= super::activity::VERSION
                        && o.kind == ObjectKind::Treadmill))
        })
        .map(|o| o.id)
        .collect();
    stations.shuffle(&mut r);
    let instructor = scene
        .functional_programs()
        .iter()
        .find_map(|p| p.class_instructor(&scene.objects))
        .map(|o| o.id);
    if let Some(i) = stations.iter().position(|&id| Some(id) == instructor) {
        stations.swap(0, i);
    }
    let turnout = r.random_range(0.58..1.0_f32);
    let class_stretch = r.random_range(0..3);
    let initial = scene.humans.len();
    for id in stations {
        if scene.humans.len() >= 16 || scene.humans.len() - initial >= 8 {
            break;
        }
        let chance = if Some(id) == instructor {
            density.sqrt()
        } else {
            turnout * density
        };
        if !r.random_bool(chance.into()) {
            continue;
        }
        let o = &scene.objects[id];
        let support = ExerciseSupport::installed(o).expect("exercise station");
        let riding = support.cycle().is_some();
        let pose = if riding {
            HumanPoseKind::Cycling
        } else if matches!(support, ExerciseSupport::Treadmill { .. }) {
            HumanPoseKind::TreadmillWalking
        } else {
            HumanPoseKind::StandingStretching
        };
        let mut position = o.position;
        let mut yaw = o.yaw + PI;
        if matches!(support, ExerciseSupport::Mat { .. }) {
            position = o.transform().transform_point(Vec3::new(
                r.random_range(-0.027..0.027),
                0.,
                r.random_range(-0.12..0.12),
            ));
            yaw += r.random_range(-0.115..0.115);
        }
        let family = if Some(id) == instructor || r.random_bool(0.58) {
            class_stretch
        } else {
            r.random_range(0..3)
        };
        // Fitting an installed bike uses only skeletons and has a fixed budget.
        for _ in 0..if riding { 4 } else { 1 } {
            let mut h = sample_person(
                r.random(),
                scene.objects.len() + scene.humans.len(),
                position,
                yaw,
                pose,
                None,
                false,
            );
            fit_person(&mut h, support, family, &mut r);
            if contacts_fit(&h, o, &support) && placement_clear(scene, &h) {
                if scene.generator_version >= footwear::MAT_KNITS_VERSION
                    && matches!(support, ExerciseSupport::Mat { .. })
                {
                    if let Some(appearance) = &mut h.appearance {
                        let shoe = &mut appearance.footwear;
                        shoe.for_mat(scene.seed, h.seed);
                        if shoe.is_grip_sock() {
                            if let Some(wear) = appearance.garment.legwear.as_mut() {
                                wear.socks = Some(super::garments::Socks {
                                    shin_fraction: 0.08 + 4. * shoe.collar_raise,
                                    dye: shoe
                                        .construction
                                        .as_ref()
                                        .map_or(shoe.upper_color, |c| c.fastening_color),
                                });
                            }
                        }
                    }
                }
                scene.humans.push(h);
                break;
            }
            scene.rejected_human_placements += 1;
        }
    }
}

pub(super) fn populate_court(scene: &mut IndoorManifest, density: f32) {
    let Some(court) = scene.program.as_ref().and_then(|p| p.volleyball) else {
        return;
    };
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"CourtGrp"));
    if !r.random_bool(f64::from(density.sqrt()) * 0.92) {
        return;
    }
    let side = if r.random_bool(0.5) { 1. } else { -1. };
    let goal = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::BasketballGoal && !o.neighbor);
    let focus = if !court.net_deployed && r.random_bool(0.62) {
        goal.map(|o| o.position.xz())
    } else {
        None
    };
    let players = 2 + r.random_range(0..=(4. * density).round() as usize);
    for i in 0..players {
        let half = if i % 2 == 0 { side } else { -side };
        for _ in 0..3 {
            let pos = court.world(Vec2::new(
                court.width * r.random_range(-0.41..0.41),
                half * court.length * r.random_range(0.095..0.44),
            ));
            let aim = focus.unwrap_or_else(|| {
                court.world(Vec2::new(
                    court.width * r.random_range(-0.23..0.23),
                    -half * court.length * 0.19,
                ))
            });
            let d = aim - pos;
            let yaw = (-d.x).atan2(-d.y) + r.random_range(-0.21..0.21);
            let position = Vec3::new(pos.x, scene.floor_height(pos), pos.y);
            let mut h = sample_person(
                r.random(),
                scene.objects.len() + scene.humans.len(),
                position,
                yaw,
                HumanPoseKind::CourtPractice,
                None,
                false,
            );
            h.outfit = if r.random_bool(0.88) {
                HumanOutfit::Tee
            } else {
                HumanOutfit::Polo
            };
            exercise_wear(&mut h);
            h.head_yaw = r.random_range(-0.34..0.34);
            let p = h.pose_program.as_mut().expect("sampled pose");
            p.stance = r.random_range(0.34..0.54);
            p.stride = r.random_range(0.04..0.23);
            p.lean.y = r.random_range(-0.32..-0.09);
            p.torso_twist *= 0.5;
            p.arm_reach = [r.random_range(0.60..0.93), r.random_range(0.60..0.93)];
            let ready = r.random_range(-0.68..0.36);
            p.arm_elevation = [
                ready + r.random_range(-0.15..0.23),
                ready + r.random_range(-0.15..0.23),
            ];
            p.arm_sweep = [r.random_range(-0.26..0.34), r.random_range(-0.26..0.34)];
            h.joints = p.solve(h.stature, h.build, h.shoulder_width, false);
            update_bounds(&mut h);
            if placement_clear(scene, &h) {
                scene.humans.push(h);
                break;
            }
            scene.rejected_human_placements += 1;
        }
    }
}
