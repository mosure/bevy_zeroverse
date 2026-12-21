//! Give reading and conversational gestures a subject. A visitor can
//! pause at a real display, look at a framed print, or simply wait.
use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorObject,
    objects::{presentation, public::furnishing::teaching_board::writing_faces},
};
use poses::{PoseProgram, RestLane, StudyTarget};

const SPEAKER_FOCUS_VERSION: u32 = 553;

fn surface(o: &IndoorObject) -> bool {
    matches!(
        o.kind,
        ObjectKind::WallArt
            | ObjectKind::Display
            | ObjectKind::Whiteboard
            | ObjectKind::TeachingBoard
    )
}

/// A point on the actual leaf, glass or printed face, and its outward normal.
/// Keep choices local to the object so unrelated panels don't reorder draws.
fn face(o: &IndoorObject, version: u32, visitor: u64) -> Option<(Vec3, Vec3)> {
    let mut rng = stream(visitor, o.seed ^ u64::from_le_bytes(*b"WallRead"));
    let uv = Vec2::new(rng.random_range(-0.24..0.24), rng.random_range(-0.16..0.20));
    let (tf, p) = match o.kind {
        ObjectKind::Display => return Some(super::super::screens::panel(o, version, uv)),
        ObjectKind::TeachingBoard => {
            let faces = writing_faces(o, version);
            let leaf = faces.into_iter().choose(&mut rng)?;
            (leaf.pose, (leaf.half_extent * uv * 2.).extend(0.))
        }
        ObjectKind::WallArt => (
            o.transform(),
            presentation::artwork::picture_point(o, rng.random(), uv)?,
        ),
        ObjectKind::Whiteboard => (
            o.transform(),
            Vec3::new(
                uv.x * o.size.x,
                (0.5 + uv.y) * o.size.y,
                presentation::parameters(o).face_z_m,
            ),
        ),
        _ => return None,
    };
    Some((tf.transform_point(p), tf.rotation * Vec3::Z))
}

struct Item {
    id: usize,
    point: Vec3,
    normal: Vec3,
    cost: f32,
    yaw: f32,
}

fn item(h: &IndoorHuman, o: &IndoorObject, version: u32) -> Option<Item> {
    let eye = sight::head(h);
    let coarse = eye - o.position;
    if coarse.xz().length_squared() > (8. + o.size.x).powi(2) {
        return None;
    }
    let (point, normal) = face(o, version, h.seed)?;
    let delta = point - eye;
    let d = delta.length();
    let reach = (o.size.xy().length() * 3.6).clamp(2.0, 7.8);
    if !(1.10..reach).contains(&d) || normal.dot(-delta) < 0.50 * d {
        return None;
    }
    let mut r = stream(h.seed, o.seed ^ u64::from_le_bytes(*b"WallStop"));
    let front = h.transform().rotation * Vec3::NEG_Z;
    let alignment = front.dot(delta / d);
    // Favour things already in front. Sometimes turn the whole body,
    // leaving the neck to take up the residual angle.
    let yaw = if alignment > 0.86 {
        h.yaw
    } else {
        (-delta.x).atan2(-delta.z) + r.random_range(-0.42..0.42)
    };
    let cost = 0.39 * d - 0.62 * alignment + r.random_range(0.0..0.95);
    Some(Item {
        id: o.id,
        point,
        normal,
        yaw,
        cost,
    })
}

fn posture(h: &IndoorHuman, kind: HumanPoseKind, yaw: f32, lane: RestLane) -> IndoorHuman {
    let mut candidate = h.clone();
    let mut p = PoseProgram::sample(h.seed, HumanPoseKind::StandingRelaxed);
    if let Some(original) = &h.pose_program {
        p.limb_proportions = original.limb_proportions;
        p.stance = original.stance;
        p.weight_shift = original.weight_shift;
        p.stride = original.stride;
        p.phase = original.phase;
        p.foot_splay = original.foot_splay;
        if matches!(lane, RestLane::FoldBoth) {
            // Keep the already-cleared trunk over the planted feet when
            // there is barely enough space between two obstacles.
            p.lean = original.lean;
            p.torso_twist = original.torso_twist;
        }
        if h.pose == HumanPoseKind::StandingConversation {
            // A quiet viewer should not keep a mid-sentence mouth.
            p.expression = Some(expression::Expression::sample(h.seed, kind));
        } else {
            p.expression = original.expression;
        }
    }
    candidate.pose = HumanPoseKind::StandingRelaxed;
    candidate.yaw = yaw;
    candidate.joints = p.free_joints(&candidate, lane);
    candidate.pose_program = Some(p);
    candidate.pose = kind;
    update_bounds(&mut candidate);
    candidate
}

fn look_at(
    h: &mut IndoorHuman,
    item: &Item,
    scene: &IndoorManifest,
    sight: &mut sight::Sightlines,
) -> Option<()> {
    let focus = Focus::new(h)?;
    let look = focus.lesson(h, item.point)?;
    let target = StudyTarget::Board(
        h.transform()
            .compute_affine()
            .inverse()
            .transform_point3(item.point),
    );
    if !target.fits(h.pose, h.joints[4]) {
        return None;
    }
    let right =
        focus.base * Quat::from_euler(EulerRot::YXZ, look.yaw, look.pitch, focus.roll) * Vec3::X;
    for eye in [look.eyes - right * 0.041, look.eyes + right * 0.041] {
        let delta = eye - item.point;
        if item.normal.dot(delta) < 0.45 * delta.length()
            || !sight.visible_object(scene, h, item.id, eye, item.point)
        {
            return None;
        }
    }
    h.head_yaw = look.yaw;
    let p = h.pose_program.as_mut()?;
    p.head_pitch = look.pitch;
    p.study_target_m = Some(target);
    update_bounds(h);
    Some(())
}

fn free(h: &IndoorHuman, version: u32) -> bool {
    (h.pose == HumanPoseKind::StandingReading
        || version >= SPEAKER_FOCUS_VERSION
            && h.pose == HumanPoseKind::StandingConversation
            && !h.neighbor)
        && h.chair.is_none()
        && h.workstation.is_none()
        && h.worktop_contact.is_none()
        && h.exercise_support().is_none()
        && h.pose_program
            .as_ref()
            .is_some_and(|p| p.study_target_m.is_none())
}

// Pairing and the original turn away from blank walls have already run.
// Allow for a listener beside the speaker, an inattentive partner or a
// small group. Chairs, dividers and people can obstruct these sightlines.
// The range and peripheral allowance vary independently of room type.
fn has_listener(scene: &IndoorManifest, h: &IndoorHuman, sight: &mut sight::Sightlines) -> bool {
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"Listener"));
    let reach = rng.random_range(3.65_f32..4.85);
    let cone = rng.random_range(0.24..0.52);
    let eye = sight::head(h);
    scene.humans.iter().any(|peer| {
        if peer.id == h.id || peer.neighbor || (peer.position.y - h.position.y).abs() > 0.55 {
            return false;
        }
        let head = sight::head(peer);
        head.distance_squared(eye) <= reach * reach
            && sight::facing(h, head) >= cone
            && sight.visible(scene, h, peer.id, eye, head)
    })
}

// In a tight spot the arms can clear the furniture in mid-gesture but
// hanging the hands by the hips may hit it. Try turning in place before
// falling back to that original gesture. The pose and bounds are local,
// so all the world bearings share a pose solve for each hand position.
fn turn_to_wait(h: &IndoorHuman, clear: impl Fn(&IndoorHuman) -> bool) -> Option<IndoorHuman> {
    if h.pose != HumanPoseKind::StandingConversation {
        return None;
    }
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"RestTurn"));
    let side = if rng.random_bool(0.5) { 1. } else { -1. };
    let small = side * rng.random_range(0.24..0.54);
    let large = side * rng.random_range(0.72..1.1);
    for lane in [RestLane::Beside, RestLane::FoldBoth] {
        let mut resting = posture(h, HumanPoseKind::StandingRelaxed, h.yaw, lane);
        if matches!(lane, RestLane::FoldBoth) && clear(&resting) {
            return Some(resting);
        }
        for angle in [small, -small, large, -large] {
            resting.yaw = h.yaw + angle;
            if clear(&resting) {
                return Some(resting);
            }
        }
    }
    None
}

pub(super) fn fit(
    scene: &mut IndoorManifest,
    columns: &PlacementStructure,
    sight: &mut sight::Sightlines,
) {
    if !scene
        .humans
        .iter()
        .any(|h| free(h, scene.generator_version))
    {
        return;
    }
    let objects: Vec<_> = scene.objects.iter().filter(|o| surface(o)).collect();
    let mut options = Vec::new();
    for index in 0..scene.humans.len() {
        let h = &scene.humans[index];
        if !free(h, scene.generator_version)
            || h.pose == HumanPoseKind::StandingConversation && has_listener(scene, h, sight)
        {
            continue;
        }
        options.clear();
        if h.portrait().is_some() {
            options.extend(
                objects
                    .iter()
                    .filter_map(|o| item(h, o, scene.generator_version)),
            );
        }
        options.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost).then_with(|| a.id.cmp(&b.id)));
        let clear = |candidate: &IndoorHuman| {
            super::super::circulation::room_for(
                scene,
                columns,
                candidate,
                scene.attendance.is_some(),
            )
        };
        let visiting = options.iter().take(4).find_map(|subject| {
            let mut candidate = posture(
                h,
                HumanPoseKind::StandingReading,
                subject.yaw,
                RestLane::Beside,
            );
            look_at(&mut candidate, subject, scene, sight)?;
            clear(&candidate).then_some(candidate)
        });
        // Keep existing access, outfit, location and foot spacing. A visitor
        // can rest with the hands further forward in a narrow passage.
        let candidate = visiting.or_else(|| {
            [RestLane::Beside, RestLane::Ahead, RestLane::Gather]
                .into_iter()
                .find_map(|lane| {
                    let relaxed = posture(h, HumanPoseKind::StandingRelaxed, h.yaw, lane);
                    clear(&relaxed).then_some(relaxed)
                })
                .or_else(|| turn_to_wait(h, clear))
        });
        if let Some(candidate) = candidate {
            scene.humans[index] = candidate;
            sight.refresh(scene, index);
        } else {
            // A tight queue may only fit the original tucked elbows. Keep
            // the admitted joints and footprint, release the near fixation
            // and let the person use the normal waiting motion.
            // A speaker can wave or gesture on their own in a confined
            // spot if no alternative stance cleared the fitted scene.
            if h.pose == HumanPoseKind::StandingConversation {
                continue;
            }
            let visitor = &mut scene.humans[index];
            visitor.pose = HumanPoseKind::StandingRelaxed;
            if let Some(p) = &mut visitor.pose_program {
                p.hand_fixation = None;
                p.head_pitch = PoseProgram::sample(visitor.seed, visitor.pose).head_pitch;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_gesture_needs_a_listener_or_an_alternative_with_clearance() {
        for (seed, layout, person) in [
            (7_200_006, IndoorLayout::Mixed, 14_434_587_409_986_538_989),
            (7_200_047, IndoorLayout::Mixed, 6_041_267_042_566_590_071),
            (7_200_088, IndoorLayout::Mixed, 16_506_867_042_277_743_709),
            (7_201_994, IndoorLayout::Mixed, 6_592_389_269_387_161_098),
            (7_202_817, IndoorLayout::Hallway, 8_201_602_103_797_385_770),
        ] {
            let make = |v| IndoorManifest::furnished_fixture(v, seed, layout, 0.65, 0.45).unwrap();
            let old = make(SPEAKER_FOCUS_VERSION - 1);
            let before = old.wearer(person);
            assert_eq!(before.pose, HumanPoseKind::StandingConversation);
            assert!(!has_listener(
                &old,
                before,
                &mut sight::Sightlines::default()
            ));
            let room = make(SPEAKER_FOCUS_VERSION);
            let after = room.wearer(person);
            assert_eq!(room.humans.len(), old.humans.len());
            assert_eq!(before.position, after.position);
            assert_eq!(before.stature, after.stature);
            assert_eq!(before.appearance, after.appearance);
            let p = after.pose_program.as_ref().unwrap();
            assert_eq!(
                p.expression,
                Some(expression::Expression::sample(person, after.pose))
            );
            match after.pose {
                HumanPoseKind::StandingRelaxed => assert!(p.study_target_m.is_none()),
                HumanPoseKind::StandingReading => {
                    assert!(matches!(p.study_target_m, Some(StudyTarget::Board(_))))
                }
                role => panic!("no listener for {role:?} in room {seed}"),
            }
        }
    }

    #[test]
    fn an_existing_pair_keeps_their_poses_and_a_partition_blocks_the_sightline() {
        let scene = |v| {
            IndoorManifest::furnished_fixture(v, 7_200_035, IndoorLayout::Mixed, 0.65, 0.45)
                .unwrap()
        };
        let mut room = scene(SPEAKER_FOCUS_VERSION);
        let old = scene(SPEAKER_FOCUS_VERSION - 1);
        let peers = [1_417_536_836_564_155_746, 1_312_213_963_238_489_251];
        for person in peers {
            let h = room.wearer(person);
            assert_eq!(h, old.wearer(person));
            assert_eq!(h.pose, HumanPoseKind::StandingConversation);
            assert!(has_listener(&room, h, &mut sight::Sightlines::default()));
        }
        let a = room.wearer(peers[0]).clone();
        let b = room.wearer(peers[1]).clone();
        assert_eq!(room.humans.len(), 2);
        let mut partition = room.objects[0].clone();
        partition.kind = ObjectKind::Cabinet;
        partition.id = room.objects.len();
        partition.position = sight::head(&a).midpoint(sight::head(&b)) - Vec3::Y;
        partition.solid = true;
        partition.size = Vec3::new(0.55, 2., 0.55);
        room.objects.push(partition);
        assert!(!has_listener(&room, &a, &mut sight::Sightlines::default()));
    }

    fn visitor(seed: u64) -> IndoorManifest {
        IndoorManifest::furnished_fixture(
            STANDING_VIEW_VERSION,
            seed,
            IndoorLayout::Mixed,
            0.65,
            0.45,
        )
        .unwrap()
    }
    #[test]
    fn visitors_face_the_installed_surface_with_two_clear_sightlines() {
        let mut found = 0;
        for seed in [7_200_034, 7_200_051, 7_200_082, 7_200_365] {
            let room = visitor(seed);
            let mut sight = sight::Sightlines::default();
            for h in &room.humans {
                if h.pose != HumanPoseKind::StandingReading || h.workstation.is_some() {
                    continue;
                }
                let p = h.pose_program.as_ref().unwrap();
                let Some(StudyTarget::Board(goal)) = p.study_target_m else {
                    continue;
                };
                found += 1;
                assert!(p.hand_fixation.is_none());
                let point = h.transform().transform_point(goal);
                let (o, normal) = room
                    .objects
                    .iter()
                    .filter(|o| surface(o))
                    .find_map(|o| {
                        let (target, normal) = face(o, room.generator_version, h.seed)?;
                        (target.distance(point) < 0.0001).then_some((o, normal))
                    })
                    .expect("focus must be on the installed panel");
                let head = Focus::new(h).unwrap();
                let look = head.lesson(h, point).unwrap();
                assert!(
                    (look.yaw - h.head_yaw).abs() < 1e-4
                        && (look.pitch - p.head_pitch).abs() < 1e-4
                );
                assert!(normal.dot((look.eyes - point).normalize()) > 0.45);
                let right = head.base
                    * Quat::from_euler(EulerRot::YXZ, h.head_yaw, p.head_pitch, p.head_roll)
                    * Vec3::X;
                for offset in [-0.036, 0.036] {
                    assert!(sight.visible_object(
                        &room,
                        h,
                        o.id,
                        look.eyes + right * offset,
                        point
                    ));
                }
                let mut blocked = room.clone();
                let mut barrier = o.clone();
                barrier.id = blocked.objects.len();
                barrier.kind = ObjectKind::Cabinet;
                barrier.position = look.eyes.midpoint(point) - Vec3::Y;
                barrier.size = Vec3::new(0.46, 2., 0.46);
                barrier.solid = true;
                blocked.objects.push(barrier);
                assert!(!sight::Sightlines::default()
                    .visible_object(&blocked, h, o.id, look.eyes, point));
            }
        }
        assert!(found >= 4);
    }
    #[test]
    fn resting_visitor_keeps_their_location_without_an_imaginary_book() {
        let seed = 7_200_011;
        let old = IndoorManifest::furnished_fixture(
            STANDING_VIEW_VERSION - 1,
            seed,
            IndoorLayout::Mixed,
            0.65,
            0.45,
        )
        .unwrap();
        let room = visitor(seed);
        let h = room.wearer(7_314_743_015_045_750_473);
        let prior = old.wearer(h.seed);
        assert!(free(prior, old.generator_version));
        assert_eq!(prior.position, h.position);
        assert_eq!(prior.yaw, h.yaw);
        assert_eq!(prior.appearance, h.appearance);
        assert_eq!(prior.stature, h.stature);
        assert_eq!(h.pose, HumanPoseKind::StandingRelaxed);
        assert!(h.pose_program.as_ref().unwrap().hand_fixation.is_none());
        assert!(h.pose_program.as_ref().unwrap().study_target_m.is_none());
        let with_camera =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 4, 0.45).unwrap();
        let without =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
        assert_eq!(with_camera.humans, without.humans);
    }
}
