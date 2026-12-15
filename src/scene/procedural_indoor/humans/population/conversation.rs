//! Turn existing people toward one another after the furniture and all
//! occupants have settled. No changes to demand, supports or foot positions.
use super::*;
use crate::scene::procedural_indoor::layout::segment_hits_box;

fn free(h: &IndoorHuman) -> bool {
    matches!(
        h.pose,
        HumanPoseKind::StandingConversation
            | HumanPoseKind::StandingRelaxed
            | HumanPoseKind::StandingWalking
    ) && !h.neighbor
        && h.chair.is_none()
        && h.workstation.is_none()
        && h.worktop_contact.is_none()
        && h.exercise_support().is_none()
}

pub(super) fn turn(h: &mut IndoorHuman, toward: Vec3, offset: f32, rng: &mut impl Rng) {
    // The shoulders can be twisted relative to the feet. Share the turn
    // between body and neck, allowing an open stance and a little inattention.
    let chest = rig::cranial_rotation(&h.joints, 0.);
    let front = chest * Vec3::NEG_Z;
    let d = toward - h.position;
    h.yaw = ((-d.x).atan2(-d.z) - (-front.x).atan2(-front.z) + offset + PI).rem_euclid(TAU) - PI;
    let local = (h.transform().rotation * chest).inverse() * (toward - sight::head(h));
    h.head_yaw = ((-local.x).atan2(-local.z) + rng.random_range(-0.15..0.15)).clamp(-0.78, 0.78);
    if let Some(pose) = &mut h.pose_program {
        pose.head_pitch = (local.y.atan2(local.xz().length()) * rng.random_range(0.54..0.93)
            + rng.random_range(-0.10..0.09))
        .clamp(-0.36, 0.32);
    }
    update_bounds(h);
}

#[derive(Default)]
struct Groups {
    columns: PlacementStructure,
    sight: sight::Sightlines,
    lines: Vec<(Vec3, Vec3)>,
}

impl Groups {
    fn fits(&self, room: &IndoorManifest, h: &IndoorHuman) -> bool {
        let (lo, hi) = h.bounds();
        !self
            .lines
            .iter()
            .any(|&(a, b)| segment_hits_box(a, b, lo, hi))
            && (room.attendance.is_none() || attendance::standing_access(room, lo, hi))
            && placement_clear_with_columns(room, h, &self.columns)
    }

    /// The camera shell deliberately treats glazing as opaque. Exempt
    /// openings here, and leave people viewing a nearer display or peer alone.
    fn at_blank_wall(&mut self, room: &IndoorManifest, h: &IndoorHuman) -> bool {
        let Some(shell) = &room.envelope else {
            return false;
        };
        let eye = sight::head(h);
        let forward = h.transform().rotation * rig::head_rotation(&h.joints, h) * Vec3::NEG_Z;
        let mut limit = 2.65;
        let mut partition = false;
        // Stop just before the nearest reserved partition face. Looking
        // through a doorway or a pane should not count as staring at plaster.
        if let Some(program) = &room.program {
            for wall in &program.partitions {
                let axis = wall.axis * 2;
                let speed = forward[axis];
                if speed.abs() < 1e-5 {
                    continue;
                }
                for (lo, hi) in wall.spans().into_iter().filter(|(lo, hi)| lo < hi) {
                    let (min, max) = wall.span_obstacle(lo, hi, room.room_size.y);
                    let near = if speed > 0. { min[axis] } else { max[axis] };
                    let t = (near - eye[axis]) / speed;
                    if t <= 0.02 || t >= limit {
                        continue;
                    }
                    let p = eye + t * forward;
                    let glass = wall.glazing_height(room.room_size.y);
                    if (lo..=hi).contains(&p[2 - axis])
                        && (0.0..room.room_size.y).contains(&p.y)
                        && !(glass > 0.01
                            && (wall.sill - 0.1..=wall.sill + glass + 0.1).contains(&p.y))
                    {
                        partition = true;
                        limit = t;
                    }
                }
            }
        }
        let door = [room.door_x, room.entry_width(), room.entry_height()];
        let distance = match shell.ray_hit_before(room.room_size, door, eye, forward, limit) {
            Some((t, "wall")) => t,
            None if partition => {
                return self
                    .sight
                    .visible(room, h, h.id, eye, eye + forward * (limit - 0.02));
            }
            _ => return false,
        };
        let end = eye + forward * distance;
        if shell.walls.iter().any(|wall| {
            if wall.facade.is_none() && wall.open_frontage.is_none() {
                return false;
            }
            let frame = shell.wall_transform(wall.edge);
            let hit = frame.rotation.inverse() * (end - frame.translation);
            hit.z.abs() < 0.025
                && wall.aperture_bounds().any(|(lo, hi)| {
                    let pad = Vec2::splat(0.26);
                    hit.xy().cmpge(lo - pad).all() && hit.xy().cmple(hi + pad).all()
                })
        }) {
            return false;
        }
        self.sight.visible(room, h, h.id, eye, end - forward * 0.02)
    }

    fn face_room(&mut self, room: &mut IndoorManifest, i: usize) {
        let h = &room.humans[i];
        if !self.at_blank_wall(room, h) {
            return;
        }
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"TurnFree"));
        let sign = if rng.random_bool(0.5) { 1. } else { -1. };
        let mut proposal = h.clone();
        for side in [sign, -sign, sign, -sign] {
            proposal.yaw = (h.yaw + side * rng.random_range(1.20..2.98) + PI).rem_euclid(TAU) - PI;
            if self.fits(room, &proposal) && !self.at_blank_wall(room, &proposal) {
                room.humans[i] = proposal;
                self.sight.refresh(room, i);
                return;
            }
        }
    }

    fn try_pair(
        &mut self,
        room: &mut IndoorManifest,
        i: usize,
        j: usize,
        rng: &mut impl Rng,
    ) -> bool {
        let mut speaker = room.humans[i].clone();
        let mut peer = room.humans[j].clone();
        let movable = free(&peer) && peer.pose != HumanPoseKind::StandingWalking;
        let offset = rng.random_range(-0.65..0.65);
        turn(&mut speaker, sight::head(&peer), offset, rng);
        let a = sight::head(&speaker);
        if movable {
            // Some pairs leave a common side open, others stand more directly
            // opposite. Keep their feet, torsos and faces independently varied.
            let side = if rng.random_bool(0.56) {
                -offset.signum() * rng.random_range(0.10..0.63)
            } else {
                rng.random_range(-0.38..0.38)
            };
            turn(&mut peer, a, side, rng);
        }
        let b = sight::head(&peer);
        let (lo, hi) = speaker.bounds();
        let (min, max) = peer.bounds();
        if (lo.cmplt(max).all() && hi.cmpgt(min).all())
            || sight::facing(&speaker, b) < 0.88
            || sight::facing(&peer, a) < 0.87
            || !self.sight.visible(room, &speaker, peer.id, a, b)
            || !self.fits(room, &speaker)
            || (movable && !self.fits(room, &peer))
        {
            return false;
        }
        room.humans[i] = speaker;
        self.sight.refresh(room, i);
        if movable {
            room.humans[j] = peer;
            self.sight.refresh(room, j);
        }
        self.lines.push((a, b));
        true
    }
}

pub(in crate::scene::procedural_indoor) fn orient_conversations(room: &mut IndoorManifest) {
    if room.generator_version < 458 || !room.humans.iter().any(free) {
        return;
    }
    let mut speakers: Vec<_> = room
        .humans
        .iter()
        .enumerate()
        .filter(|(_, h)| h.pose == HumanPoseKind::StandingConversation && free(h))
        .map(|(i, _)| i)
        .collect();
    let mut rng = stream(room.seed, u64::from_le_bytes(*b"TalkPair"));
    speakers.shuffle(&mut rng);
    let mut groups = Groups::default();
    let mut busy = vec![false; room.humans.len()];
    let mut candidates = Vec::new();
    // Leave more unpaired visitors interested in the exhibits or displays.
    let chance = if attendance::has_browsing_floor(room) {
        0.53
    } else {
        0.86
    };
    for i in speakers {
        if busy[i] || !rng.random_bool(chance) {
            continue;
        }
        let h = &room.humans[i];
        let eye = sight::head(h);
        candidates.clear();
        for (j, p) in room.humans.iter().enumerate() {
            if i == j || busy[j] || p.neighbor || (p.position.y - h.position.y).abs() > 0.15 {
                continue;
            }
            let d = p.position - h.position;
            let distance = d.xz().length_squared();
            if !(0.95 * 0.95..=3.25 * 3.25).contains(&distance) {
                continue;
            }
            let cost = if free(p) && p.pose != HumanPoseKind::StandingWalking {
                1.
            } else if matches!(
                p.pose,
                HumanPoseKind::SeatedListening | HumanPoseKind::SeatedTalking
            ) && sight::facing(p, eye) > 0.84
            {
                1.4
            } else {
                continue;
            };
            candidates.push((distance * cost * rng.random_range(0.6..1.5), j));
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, j) in candidates.iter().take(3) {
            if groups.try_pair(room, i, j, &mut rng) {
                busy[i] = true;
                busy[j] = true;
                break;
            }
        }
    }
    for (i, paired) in busy.into_iter().enumerate() {
        if !paired && free(&room.humans[i]) {
            groups.face_room(room, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> IndoorManifest {
        let mut room =
            IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        room.envelope = None;
        room.program = None;
        room.ceiling_installation = None;
        room.objects.clear();
        room.humans = vec![
            sample_person(
                111,
                0,
                Vec3::NEG_Z,
                0.,
                HumanPoseKind::StandingConversation,
                None,
                false,
            ),
            sample_person(
                222,
                1,
                Vec3::Z,
                PI,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            ),
        ];
        room
    }

    #[test]
    fn conversation_turns_are_seeded_varied_and_atomic() {
        let mut room = pair();
        let mut turns = std::collections::BTreeSet::new();
        let mut preserved = 0;
        for seed in 0..64 {
            room.seed = seed;
            let mut sample = room.clone();
            orient_conversations(&mut sample);
            let mut repeat = room.clone();
            orient_conversations(&mut repeat);
            assert_eq!(sample.humans, repeat.humans);
            if sample.humans == room.humans {
                preserved += 1;
                continue;
            }
            for (i, h) in sample.humans.iter().enumerate() {
                let other = &sample.humans[1 - i];
                assert!(sight::facing(h, sight::head(other)) > 0.86);
                assert_eq!(h.position, room.humans[i].position);
                assert_eq!(h.joints, room.humans[i].joints);
                assert_eq!(h.appearance, room.humans[i].appearance);
                assert!(placement_clear(&sample, h));
                turns.insert((h.head_yaw * 30.) as i32);
            }
        }
        assert!(turns.len() > 15 && (1..24).contains(&preserved));
        room.generator_version = 457;
        let before = room.humans.clone();
        orient_conversations(&mut room);
        assert_eq!(room.humans, before);
    }

    #[test]
    fn ignore_people_behind_a_screen_on_another_floor_or_using_a_support() {
        let mut room = pair();
        let mut screen = IndoorManifest::generate(93000, IndoorLayout::OpenOffice, 0.65, 0)
            .unwrap()
            .objects
            .remove(0);
        screen.position = Vec3::Y * 1.45;
        screen.size = Vec3::new(2., 1.4, 0.1);
        screen.yaw = 0.;
        room.objects.push(screen);
        let mut samples = vec![room.clone()];
        room.objects.clear();
        for mode in 0..4 {
            let mut other = room.clone();
            match mode {
                0 => other.humans[1].neighbor = true,
                1 => other.humans[1].workstation = Some(0),
                2 => other.humans[1].position.y = 0.8,
                _ => other.humans[1].pose = HumanPoseKind::StandingReading,
            }
            samples.push(other);
        }
        for mut sample in samples {
            let before = sample.humans.clone();
            for seed in 0..16 {
                sample.seed = seed;
                orient_conversations(&mut sample);
                assert_eq!(sample.humans, before);
            }
        }
    }

    #[test]
    fn keep_a_view_through_an_actual_window() {
        // Reuse the same gaze ray. Closing the opening isolates the wall
        // decision from actor height, furniture and incidental obstructions.
        let mut room =
            IndoorManifest::generate_with_humans(93000, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        room.program = None;
        room.objects.clear();
        let shell = room.envelope.as_ref().unwrap();
        let (wall, target) = shell
            .walls
            .iter()
            .enumerate()
            .find_map(|(i, wall)| {
                let (lo, hi) = wall.aperture_bounds().next()?;
                let mid = (lo + hi) * 0.5;
                Some((
                    i,
                    shell
                        .wall_transform(wall.edge)
                        .transform_point(mid.extend(0.)),
                ))
            })
            .expect("open office window");
        let inward = shell.wall_transform(shell.walls[wall].edge).rotation * Vec3::Z;
        let mut h = sample_person(
            111,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let head = rig::head_rotation(&h.joints, &h) * Vec3::NEG_Z;
        h.yaw = inward.x.atan2(inward.z) - (-head.x).atan2(-head.z);
        let forward = h.transform().rotation * head;
        h.position += target - forward * 1.2 - sight::head(&h);
        let mut groups = Groups::default();
        assert!(!groups.at_blank_wall(&room, &h));
        room.envelope.as_mut().unwrap().walls[wall].facade = None;
        assert!(groups.at_blank_wall(&room, &h));
    }

    #[test]
    fn turn_away_from_the_solid_office_divider_but_keep_the_glazed_view() {
        use crate::scene::procedural_indoor::program::{Partition, PartitionAccess};
        let mut room =
            IndoorManifest::generate_with_humans(93003, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        // Isolate the divider. Furnishing density and the occupant's place in
        // the population must not determine whether this ray hits plaster.
        room.objects.clear();
        room.floor_plan = default();
        room.attendance = None;
        let floor = room.envelope.as_mut().unwrap();
        floor.floor_patches.clear();
        floor.pillars.clear();
        floor.mezzanine = None;
        room.program.as_mut().unwrap().shared_aisles.clear();
        room.program.as_mut().unwrap().partitions = vec![Partition {
            access: PartitionAccess::Doorway,
            axis: 0,
            coordinate: 1.35,
            start: -3.,
            end: 3.,
            door_center: 2.,
            door_width: 1.,
            door_height: 2.2,
            arch_rise: 0.,
            door: None,
            thickness: 0.12,
            sill: 0.7,
            glazing_fraction: 0.,
            mullion_pitch: 1.25,
            transom_fraction: None,
            door_overlight: None,
        }];
        let mut toward = sample_person(
            22,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let front = rig::head_rotation(&toward.joints, &toward) * Vec3::NEG_Z;
        toward.yaw = -PI * 0.5 - (-front.x).atan2(-front.z);
        assert!(free(&toward));
        room.humans = vec![toward.clone()];
        let mut groups = Groups::default();
        assert!(groups.fits(&room, &toward));
        assert!(groups.at_blank_wall(&room, &toward));
        groups.face_room(&mut room, 0);
        assert_ne!(room.humans[0].yaw, toward.yaw);
        assert!(!groups.at_blank_wall(&room, &room.humans[0]));

        room.program.as_mut().unwrap().partitions[0].glazing_fraction = 0.9;
        room.humans[0] = toward.clone();
        assert!(!groups.at_blank_wall(&room, &toward));
        groups.face_room(&mut room, 0);
        assert_eq!(room.humans[0], toward);
    }

    #[test]
    fn free_stances_turn_away_from_nearby_bare_walls_without_moving_their_feet() {
        let mut found = 0;
        let mut fixed = 0;
        for layout in [
            IndoorLayout::OpenOffice,
            IndoorLayout::Cafeteria,
            IndoorLayout::Gallery,
        ] {
            for seed in 93000..93012 {
                let room =
                    IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.85).unwrap();
                let mut groups = Groups::default();
                for (index, h) in room.humans.iter().enumerate().filter(|(_, h)| free(h)) {
                    // Challenge the fitted site with a range of initial headings.
                    for k in 0..8 {
                        let mut trial = h.clone();
                        trial.yaw = TAU * k as f32 / 8.;
                        if !groups.at_blank_wall(&room, &trial) || !groups.fits(&room, &trial) {
                            continue;
                        }
                        found += 1;
                        let mut copy = room.clone();
                        copy.humans[index] = trial;
                        let mut fit = Groups::default();
                        fit.face_room(&mut copy, index);
                        let new = &copy.humans[index];
                        assert_eq!(h.position, new.position);
                        assert!(fit.fits(&copy, new));
                        fixed += usize::from(!fit.at_blank_wall(&copy, new));
                        break;
                    }
                }
            }
        }
        eprintln!("BLANK_WALL redirected={fixed} eligible={found}");
        assert!(found >= 8 && fixed * 2 > found);
    }
}
