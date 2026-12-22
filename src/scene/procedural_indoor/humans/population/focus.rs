//! Attention after the furniture and other participants are in place.
//! Solve a resting gaze in the actor's shoulder frame, before placing cameras.
//! Seated viewers retain their supports. Free visitors can turn in place
//! and relax their arms where the fully dressed pose still clears the room.
use super::*;

mod standing;
mod student;
mod teaching;

const VERSION: u32 = 492;

// The two eyes already have a common, off-axis fixation point. Solve for the
// neck rotation which brings it onto the target. The pose solver uses the
// shoulder frame and applies roll before pitch and yaw.
fn neck(aim: Vec3, target: Vec3) -> Option<(f32, f32)> {
    if target.z >= -0.20 {
        return None;
    }
    let pitch = (target.normalize().y / aim.yz().length())
        .clamp(-1., 1.)
        .asin()
        - aim.y.atan2(-aim.z);
    let tilted = Quat::from_rotation_x(pitch) * aim;
    let yaw = (-target.x).atan2(-target.z) - (-tilted.x).atan2(-tilted.z);
    (yaw.abs() < 0.82 && (-0.48..0.22).contains(&pitch)).then_some((yaw, pitch))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Look {
    pub(super) yaw: f32,
    pub(super) pitch: f32,
    pub(super) distance_m: f32,
    pub(super) eyes: Vec3,
}

pub(super) struct Focus {
    pivot: Vec3,
    roll: f32,
    scale: f32,
    base: Quat,
    aim: Vec3,
    pub(super) eye: Vec3,
}

impl Focus {
    pub(super) fn new(h: &IndoorHuman) -> Option<Self> {
        let pose = h.pose_program.as_ref()?;
        let base = h.transform().rotation * rig::cranial_rotation(&h.joints, 0.);
        // Fitted socket midpoint relative to the head joint. No Anny build
        // or skinning during layout. Neck pitch and yaw rotate in this frame.
        let eye = sight::head(h) + base * Vec3::new(0., -0.017, -0.086) * (h.stature / 1.75);
        let aim =
            Quat::from_rotation_z(pose.head_roll) * eyes::fixation(h.seed, h.pose).normalize();
        let scale = h.stature / 1.75;
        Some(Self {
            base,
            aim,
            eye,
            scale,
            roll: pose.head_roll,
            pivot: sight::head(h) - Vec3::Y * 0.055 * scale,
        })
    }

    pub(super) fn toward(&self, target: Vec3) -> Option<Look> {
        self.solve(target)
            .filter(|look| (0.30..=5.0).contains(&look.distance_m))
    }

    fn solve(&self, target: Vec3) -> Option<Look> {
        // A turn moves the eye sockets about the neck. A single correction
        // is enough to account for the lateral shift at a close table.
        let solve = |at: Vec3| neck(self.aim, self.base.inverse() * (target - at));
        let (yaw, pitch) = solve(self.eye)?;
        let turning = self.base * Quat::from_euler(EulerRot::YXZ, yaw, pitch, self.roll);
        let eyes = self.pivot + turning * (Vec3::new(0., 0.038, -0.086) * self.scale);
        let (yaw, pitch) = solve(eyes)?;
        let distance_m = target.distance(eyes);
        Some(Look {
            yaw,
            pitch,
            distance_m,
            eyes,
        })
    }
}

fn face(h: &IndoorHuman) -> (Vec3, Vec3) {
    let front = h.transform().rotation * rig::cranial_rotation(&h.joints, 0.) * Vec3::NEG_Z;
    let head = sight::head(h) + (front * 0.072 - Vec3::Y * 0.017) * (h.stature / 1.75);
    (head, front)
}

fn same_group(
    support: &crate::scene::procedural_indoor::layout::IndoorObject,
    scene: &IndoorManifest,
    peer: &IndoorHuman,
) -> bool {
    use crate::scene::procedural_indoor::objects::seating::places::has_table;
    peer.conversation_support(scene).is_some_and(|other| {
        support.id == other.id || has_table(support, other) || has_table(other, support)
    })
}

/// Recover the listener's recorded, sight-tested focus in a furnished room.
/// Only a face at the end of that fixation can supply conversation timing.
/// Do not run another visibility query or reselect the closest occupied seat.
pub(in super::super) fn focused_tablemate(
    scene: &IndoorManifest,
    h: &IndoorHuman,
) -> Option<usize> {
    if h.neighbor
        || !matches!(
            h.pose,
            HumanPoseKind::SeatedListening | HumanPoseKind::SeatedTalking
        )
    {
        return None;
    }
    let pose = h.pose_program.as_ref()?;
    let distance = pose.seated_focus_m?;
    let group = h.conversation_support(scene)?;
    let focus = Focus::new(h)?;
    let rotation = focus.base * Quat::from_euler(EulerRot::YXZ, h.head_yaw, pose.head_pitch, 0.);
    let eyes = focus.pivot
        + rotation
            * Quat::from_rotation_z(focus.roll)
            * (Vec3::new(0., 0.038, -0.086) * focus.scale);
    let target = eyes + rotation * focus.aim * distance;
    // Eye, cheek or mouth (up to 73 mm), plus a little room for the
    // single neck correction in Focus::toward. Ambiguity means no cue.
    let mut peers = scene.humans.iter().filter(|p| {
        p.id != h.id
            && !p.neighbor
            && same_group(group, scene, p)
            && face(p).0.distance_squared(target) < 0.095_f32.powi(2)
    });
    let id = peers.next()?.id;
    peers.next().is_none().then_some(id)
}

pub(super) fn conversation(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    sight: &mut sight::Sightlines,
) -> Option<(usize, Look)> {
    let group = h.conversation_support(scene)?;

    // Keep some people disengaged or taking in the rest of the room.
    let probability = match h.pose {
        HumanPoseKind::SeatedTalking => 0.62,
        HumanPoseKind::SeatedListening => 0.76,
        _ => return None,
    };
    if !stream(h.seed, u64::from_le_bytes(*b"SeatPeer")).random_bool(probability) {
        return None;
    }
    let focus = Focus::new(h)?;
    let mut best = None;
    let mut best_rank = (f32::INFINITY, usize::MAX);
    for peer in &scene.humans {
        if peer.id == h.id || peer.neighbor || !same_group(group, scene, peer) {
            continue;
        }
        let (head, front) = face(peer);
        let delta = head - focus.eye;
        let d = delta.length();
        if !(0.73..4.83).contains(&d) || (focus.base * Vec3::NEG_Z).dot(delta) < 0.57 * d {
            continue;
        }
        // A pair owns its own draw so early seats and occupant order
        // cannot steer the choice. Reject a back turned to the conversation.
        if front.dot(delta) > 0. {
            continue;
        }
        let mut rng = stream(
            h.seed,
            u64::from_le_bytes(*b"SeatPair") ^ peer.seed.rotate_left(11),
        );
        // Eyes, cheek or mouth, without a universal stare at one exact
        // landmark. Offset in metres so nearby faces admit a wider angle.
        let offset = Vec3::new(
            rng.random_range(-0.048..0.048),
            rng.random_range(-0.055..0.027),
            0.,
        );
        let target = head + focus.base * offset;
        let Some(look) = focus.toward(target) else {
            continue;
        };
        // A speaking neighbour draws attention but does not win every seat.
        let bias = if peer.pose == HumanPoseKind::SeatedTalking {
            -0.24
        } else {
            0.
        };
        let cost = rng.random::<f32>() + bias + 0.13 * d + 0.24 * look.yaw.abs();
        let rank = (cost, peer.id);
        if rank >= best_rank || !sight.clear_face(scene, h, peer.id, look.eyes, head) {
            continue;
        }
        best_rank = rank;
        best = Some((peer.id, look));
    }
    best
}

pub(super) fn attend(scene: &mut IndoorManifest, columns: &PlacementStructure) {
    let mut sight = sight::Sightlines::default();
    if scene.generator_version >= STANDING_VIEW_VERSION {
        standing::fit(scene, columns, &mut sight);
    }
    // Task eyes are a sampled intention. Wait until we know which hands
    // still have a task before bringing the head down toward them.
    for person in &mut scene.humans {
        eyes::attend_to_hands(person);
    }
    if scene.generator_version < VERSION {
        return;
    }
    let lessons = teaching::Lesson::rooms(scene);
    for i in 0..scene.humans.len() {
        let h = &scene.humans[i];
        if !h.pose.seated() || h.neighbor || h.portrait().is_none() {
            continue;
        }
        // Keep reading and work contacts first. A visible classmate or
        // laptop also takes precedence over a distant presentation.
        let study = student::choice(scene, h, &mut sight)
            .map(|(look, target)| (look, Some(poses::StudyTarget::Page(target))));
        let turn = study
            .or_else(|| {
                match h.pose {
                    HumanPoseKind::SeatedWorking => super::screens::choice(scene, h, &mut sight),
                    _ => conversation(scene, h, &mut sight).map(|(_, angles)| angles),
                }
                .map(|look| (look, None))
            })
            .or_else(|| {
                teaching::choose(&lessons, scene, h, &mut sight)
                    .map(|(look, target)| (look, Some(target)))
            });
        if let Some((look, target)) = turn {
            let h = &mut scene.humans[i];
            h.head_yaw = look.yaw;
            let pose = h.pose_program.as_mut().unwrap();
            pose.head_pitch = look.pitch;
            pose.study_target_m = target;
            pose.seated_focus_m = target.is_none().then_some(look.distance_m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neck_compensates_for_roll_and_a_preexisting_eye_direction() {
        for roll in [-0.12, 0., 0.08] {
            let aim = Quat::from_rotation_z(roll) * Vec3::new(0.15, -0.19, -1.).normalize();
            for dx in [-0.26, 0., 0.22] {
                let d = Vec3::new(dx, -0.21, -0.86);
                let (yaw, pitch) = neck(aim, d).unwrap();
                let turned = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * aim;
                assert!(turned.distance(d.normalize()) < 1e-5);
            }
            assert!(neck(aim, Vec3::Z).is_none());
            assert!(neck(aim, Vec3::new(0., -1., -0.27)).is_none());
        }
    }

    #[test]
    fn a_low_table_can_link_separate_seats_only_when_they_share_a_view() {
        use crate::scene::procedural_indoor::program::SOCIAL_SPACE_VERSION;
        let mut room = IndoorManifest::furnished_fixture(
            SOCIAL_SPACE_VERSION,
            7_531_680,
            IndoorLayout::Lounge,
            0.65,
            0.45,
        )
        .unwrap();
        let (person, peer) = room
            .humans
            .iter()
            .find_map(|h| {
                let seat = h.conversation_support(&room)?;
                if seat.kind != ObjectKind::Sofa {
                    return None;
                }
                let peer = focused_tablemate(&room, h)?;
                Some((
                    h.clone(),
                    room.humans.iter().find(|p| p.id == peer)?.clone(),
                ))
            })
            .expect("a seated pair at the low table");
        assert_eq!(focused_tablemate(&room, &peer), Some(person.id));
        let table = peer.conversation_support(&room).unwrap().id;
        assert_eq!(room.objects[table].kind, ObjectKind::CoffeeTable);
        assert!(person.meeting_table(&room).is_none() && peer.meeting_table(&room).is_none());
        let sees = |scene: &IndoorManifest| {
            conversation(scene, &person, &mut sight::Sightlines::default())
                .is_some_and(|(id, _)| id == peer.id)
        };
        assert!(sees(&room));
        // The same angular alignment on another floor is not a shared group.
        room.objects[table].position.y += 0.4;
        assert_eq!(focused_tablemate(&room, &person), None);
        room.objects[table].position.y -= 0.4;
        let mut screen = room.objects[table].clone();
        screen.id = room.objects.len();
        screen.size = Vec3::new(0.35, 2., 0.35);
        screen.position =
            ((sight::head(&person) + sight::head(&peer)) * 0.5).with_y(person.position.y);
        room.objects.push(screen);
        assert!(!sees(&room));
    }

    #[test]
    fn placement_order_does_not_choose_a_tablemate() {
        let mut room =
            IndoorManifest::generate_with_humans(93001, IndoorLayout::Conference, 0.65, 0, 0.85)
                .unwrap();
        let pick = |room: &IndoorManifest, person: &IndoorHuman| {
            conversation(room, person, &mut sight::Sightlines::default())
        };
        let (h, (peer, angles)) = room
            .humans
            .iter()
            .find_map(|h| pick(&room, h).map(|choice| (h.clone(), choice)))
            .unwrap();
        assert_eq!(
            (angles.yaw, angles.pitch),
            (h.head_yaw, h.pose_program.as_ref().unwrap().head_pitch)
        );
        assert_ne!(h.id, peer);
        assert_eq!(focused_tablemate(&room, &h), Some(peer));
        room.humans.reverse();
        assert_eq!(pick(&room, &h), Some((peer, angles)));
        assert_eq!(focused_tablemate(&room, &h), Some(peer));

        let mut alone = h.clone();
        alone.chair = None;
        assert_eq!(pick(&room, &alone), None);
        // A full partition between the two people blocks this specific
        // partner. Leave other directions available for a different choice.
        let target = room.humans.iter().find(|p| p.id == peer).unwrap();
        let mut divider = h.meeting_table(&room).unwrap().clone();
        divider.id = room.objects.len();
        divider.size = Vec3::new(0.48, 2.20, 0.48);
        divider.position = ((sight::head(&h) + sight::head(target)) * 0.5).with_y(h.position.y);
        room.objects.push(divider);
        assert!(pick(&room, &h).is_none_or(|(id, _)| id != peer));
    }
}
