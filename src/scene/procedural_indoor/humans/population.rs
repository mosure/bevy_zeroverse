//! Support-aware population placement. Activity context biases continuous
//! candidates; no person is anchored to a fixed normalized room coordinate.
use super::*;
use crate::scene::procedural_indoor::{layout::IndoorLayout, objects::public::furnishing::lectern};
use rand::seq::{IteratorRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;
pub(super) mod arms;
mod attendance;
pub(super) mod circulation;
pub(super) mod conversation;
pub(super) mod desk;
mod dining;
mod focus;
pub(super) use focus::focused_tablemate;
mod screens;
mod sofa;
pub use attendance::RoomAttendance;
pub(super) use attendance::VERSION as ATTENDANCE_VERSION;
pub(super) mod waiting;
pub(super) mod workstation;

fn seated_pose(
    surface: bool,
    computer: bool,
    engagement: f32,
    rng: &mut ChaCha8Rng,
) -> HumanPoseKind {
    // A continuous engagement prior changes the mixture; it does not switch
    // everyone in a room to the same pose, or force people toward the cameras.
    let working = if computer {
        0.28 + 0.42 * engagement
    } else if surface {
        0.12 + 0.22 * engagement
    } else {
        0.
    };
    let talking = if computer {
        0.12 + 0.16 * (1. - engagement)
    } else {
        0.22 + 0.24 * (1. - engagement)
    };
    let draw: f32 = rng.random();
    if draw < working {
        HumanPoseKind::SeatedWorking
    } else if draw < working + talking {
        HumanPoseKind::SeatedTalking
    } else {
        HumanPoseKind::SeatedListening
    }
}

#[derive(Default)]
struct RoomGeometry {
    columns: PlacementStructure,
    gaze_obstacles: std::cell::OnceCell<Vec<(Vec3, Vec3)>>,
}

fn contextual_gaze(
    scene: &IndoorManifest,
    h: &mut IndoorHuman,
    rng: &mut ChaCha8Rng,
    room: &RoomGeometry,
) {
    if !matches!(
        h.pose,
        HumanPoseKind::SeatedTalking
            | HumanPoseKind::SeatedListening
            | HumanPoseKind::StandingConversation
    ) || !rng.random_bool(0.65)
    {
        return;
    }
    let target = scene
        .humans
        .iter()
        .filter(|peer| peer.neighbor == h.neighbor)
        .filter_map(|peer| {
            let d = peer.position - h.position;
            let angle = ((-d.x).atan2(-d.z) - h.yaw + PI).rem_euclid(TAU) - PI;
            (d.xz().length_squared() < 16. && angle.abs() < 0.90).then_some((
                d.length_squared(),
                angle,
                peer,
            ))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((_, angle, peer)) = target {
        let eye = sight::head(h);
        let target = sight::head(peer);
        if room
            .gaze_obstacles
            .get_or_init(|| scene.camera_obstacles())
            .iter()
            .any(|&(lo, hi)| super::super::layout::segment_hits_box(eye, target, lo, hi))
        {
            return;
        }
        // Keep the population stream aligned even when a cupboard or
        // bystander makes this particular gaze proposal infeasible.
        let yaw = (angle + rng.random_range(-0.10..0.10)).clamp(-0.85, 0.85);
        if scene.generator_version >= 458
            && !sight::clear_during_placement(scene, h, peer.id, eye, target)
        {
            return;
        }
        h.head_yaw = yaw;
        update_bounds(h);
    }
}

fn standing_candidate(
    scene: &IndoorManifest,
    pose: HumanPoseKind,
    rng: &mut ChaCha8Rng,
) -> (Vec3, f32) {
    if pose == HumanPoseKind::StandingPresenting
        && matches!(
            scene.layout,
            IndoorLayout::Classroom | IndoorLayout::LectureHall | IndoorLayout::PublicSuite
        )
    {
        if let Some(desk) = scene
            .objects
            .iter()
            .find(|o| !o.neighbor && lectern::installed(o))
        {
            if rng.random_bool(0.58) {
                let width = desk.size.x.min(0.70);
                let depth = lectern::standing_depth(desk);
                let local = Vec3::new(
                    width * rng.random_range(-0.16..0.16),
                    0.,
                    desk.size.z * 0.5 + depth * rng.random_range(0.43..0.70),
                );
                let position = desk.transform().transform_point(local);
                return (
                    position.with_y(scene.floor_height(position.xz())),
                    desk.yaw + rng.random_range(-0.24..0.24),
                );
            }
        }
    }
    if pose == HumanPoseKind::StandingPresenting && rng.random_bool(0.75) {
        if let Some(board) = scene
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && (o.kind == ObjectKind::TeachingBoard
                        || matches!(o.kind, ObjectKind::Whiteboard | ObjectKind::Display)
                            && o.position.y > 0.6
                            && o.size.z < 0.2)
            })
            .choose(rng)
        {
            // Wall displays face local +Z; people face local -Z. Sample a band
            // in front of the actual display, then face the audience with varied
            // body orientation. The normal placement test still rejects walls,
            // furniture, unsupported floor levels and other people.
            let lateral = rng.random_range(-1.0..1.0) * (board.size.x * 0.5 + 0.45);
            let distance = rng.random_range(0.65..1.65);
            let mut position = board.position
                + Quat::from_rotation_y(board.yaw) * Vec3::new(lateral, 0., distance);
            position.y = scene.floor_height(position.xz());
            return (position, board.yaw + PI + rng.random_range(-0.65..0.65));
        }
    }
    if attendance::has_browsing_floor(scene) && rng.random_bool(0.75) {
        if let Some(display) = scene
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && matches!(
                        o.kind,
                        ObjectKind::GroceryDisplay
                            | ObjectKind::ApparelDisplay
                            | ObjectKind::ExhibitPlinth
                            | ObjectKind::ExhibitionPanel
                            | ObjectKind::DisplayCase
                    )
            })
            .choose(rng)
        {
            let offset = Vec3::new(
                display.size.x * rng.random_range(-0.38..0.38),
                0.,
                display.size.z * 0.5 + rng.random_range(0.68..1.45),
            );
            let mut p = display.transform().transform_point(offset);
            p.y = scene.floor_height(p.xz());
            let away = p - display.position;
            return (p, away.x.atan2(away.z) + rng.random_range(-0.36..0.36));
        }
    }
    if scene.layout.is_public() && rng.random_bool(0.60) {
        if let Some(anchor) = scene
            .objects
            .iter()
            .filter(|o| {
                matches!(
                    o.kind,
                    ObjectKind::InformationStand
                        | ObjectKind::ExhibitPlinth
                        | ObjectKind::ServiceCounter
                        | ObjectKind::Elevator
                )
            })
            .choose(rng)
        {
            let mut p = anchor.position
                + Quat::from_rotation_y(anchor.yaw)
                    * Vec3::new(
                        rng.random_range(-0.45..0.45),
                        0.,
                        anchor.size.z * 0.5 + rng.random_range(0.70..1.3),
                    );
            p.y = scene.floor_height(p.xz());
            return (p, anchor.yaw + rng.random_range(-0.45..0.45));
        }
    }
    let x = rng.random_range(-0.42..0.42) * scene.room_size.x;
    let z = rng.random_range(-0.42..0.42) * scene.room_size.z;
    (
        Vec3::new(x, scene.floor_height(Vec2::new(x, z)), z),
        rng.random_range(-PI..PI),
    )
}

pub fn populate(scene: &mut IndoorManifest, density: f32) {
    if density == 0.0 {
        return;
    }
    let first_standing = place_occupants(scene, density);
    if first_standing < scene.humans.len() && scene.generator_version >= waiting::VERSION {
        waiting::stage(scene, first_standing);
    }
}

/// Place the population and return the first standing passenger eligible for a waiting seat.
fn place_occupants(scene: &mut IndoorManifest, density: f32) -> usize {
    let mut rng = stream(scene.seed, 39);
    let engagement = stream(scene.seed, 0x454e47414745).random_range(0.25..0.95);
    let computer_surfaces: std::collections::BTreeSet<_> = scene
        .objects
        .iter()
        .filter(|o| matches!(o.kind, ObjectKind::Laptop | ObjectKind::Monitor))
        .filter_map(|o| o.support)
        .collect();
    let room = RoomGeometry::default();
    let gathering = attendance::gathering(scene);
    let courtyard = terrace(scene);
    let mut seats: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| {
            o.kind == ObjectKind::Chair
                && super::super::objects::chairs::supports_upright_occupant(o)
        })
        .map(|o| Seat::Chair(o.id))
        .collect();
    // Linked picnic benches are real dining stations. Give each usable
    // portion a chance to host a diner instead of relying solely on the
    // small pool of passengers who happen to stop on their way through.
    if gathering || courtyard {
        seats.extend(waiting::dining_places(scene).map(Seat::Booth));
    }
    sofa::offer(scene, &mut seats);
    seats.shuffle(&mut rng);
    let (attendance, mut standing) = if gathering {
        let (demand, sites) = RoomAttendance::sample(scene, seats.len(), density, &room);
        (Some(demand), sites)
    } else {
        (None, attendance::StandingPlan::default())
    };
    scene.attendance = attendance;
    let mut standby =
        attendance.and_then(|d| dining::prefer_served(scene, &mut seats, d.requested_seated));
    let mut pullbacks = Vec::new();
    let mut seats = seats.into_iter();
    while let Some(seat) = seats.next() {
        if let Some(demand) = attendance {
            if scene.humans.len() >= demand.requested_seated {
                break;
            }
        } else if (scene.generator_version < attendance::VERSION && scene.humans.len() >= 16)
            || !seat.requested(scene, courtyard, density, &mut rng)
        {
            continue;
        }
        let occupant = match seat {
            Seat::Chair(id) => {
                // Upholstery or a footrest can leave less room to tuck.
                // Retry from the same random state after the other seats,
                // using the ordinary clearances and table reach checks.
                let deep_seat = scene.generator_version
                    >= super::super::objects::chairs::OCCUPIED_LOUNGE
                    && matches!(scene.objects[id].variant, 6..=8);
                let saved = (attendance.is_some() || courtyard || deep_seat).then(|| rng.clone());
                let person =
                    chair_occupant(scene, id, engagement, &computer_surfaces, &mut rng, &room);
                if person.is_none() {
                    if let Some(saved) = saved {
                        pullbacks.push((id, saved));
                    }
                }
                person
            }
            Seat::Sofa(bay) => bay.fit(scene, engagement, &mut rng, &room),
            Seat::Booth(bay) => {
                let bank = &scene.objects[bay.bank];
                // A drink on a knee-high coffee table isn't a work surface.
                let working_height = !waiting::club_seat(bank);
                let pose = seated_pose(working_height, false, engagement, &mut rng);
                let mut person = sample_person(
                    rng.random(),
                    scene.objects.len() + scene.humans.len(),
                    bank.position,
                    bank.yaw,
                    pose,
                    Some(bank.id),
                    bank.neighbor,
                );
                let base = person.pose_program.clone().unwrap();
                (0..3)
                    .any(|_| waiting::fit(scene, bay, &mut person, &base, &mut rng, &room.columns))
                    .then_some(person)
            }
        };
        if let Some(person) = occupant {
            scene.humans.push(person);
        } else {
            scene.rejected_human_placements += 1;
        }
        if let Some(standby) = &mut standby {
            standby.after_first_choices(scene, seats.as_mut_slice());
        }
    }
    for (id, saved) in pullbacks {
        if attendance.is_some_and(|d| scene.humans.len() >= d.requested_seated) {
            break;
        }
        if let Some(person) =
            attendance::pull_back_chair(scene, id, engagement, &computer_surfaces, &saved, &room)
        {
            scene.humans.push(person);
        }
    }
    let mat_class = scene.program.as_ref().and_then(|p| p.gym_use)
        == Some(crate::scene::procedural_indoor::program::court::GymUse::MatClass);
    if (scene.layout.is_exercise() || mat_class) && scene.generator_version >= 349 {
        exercise::populate(scene, density);
    } else if scene.layout == IndoorLayout::Gymnasium && scene.generator_version >= 349 {
        exercise::populate_court(scene, density);
    }
    let first_standing = scene.humans.len();
    if let Some(demand) = attendance {
        if demand.requested_standing > 0 {
            standing.recover_presenter(scene, &room);
        }
        for (p, yaw, pose) in standing.sites {
            if scene.humans.len() - first_standing == demand.requested_standing {
                break;
            }
            // Two body/pose proposals per floor patch bound the cost of an obstructed audience.
            for _ in 0..2 {
                if place_standing(scene, p, yaw, pose, true, &mut rng, &room) {
                    break;
                }
            }
        }
    } else {
        let standing = attendance::count(2, density, &mut rng);
        for _ in 0..standing {
            for _ in 0..96 {
                let pose = if courtyard {
                    attendance::attendee_pose(&mut rng)
                } else {
                    standing_pose(&mut rng)
                };
                let (p, yaw) = standing_candidate(scene, pose, &mut rng);
                if place_standing(scene, p, yaw, pose, false, &mut rng, &room) {
                    break;
                }
            }
        }
    }
    if first_standing < scene.humans.len() {
        workstation::stage(scene, first_standing);
    }
    first_standing
}

enum Seat {
    Chair(usize),
    Booth(waiting::Bay),
    Sofa(sofa::Bay),
}

pub(super) fn terrace(scene: &IndoorManifest) -> bool {
    scene.layout == IndoorLayout::Courtyard
        && scene.generator_version
            >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION
}

impl Seat {
    fn support(&self) -> usize {
        match self {
            Self::Chair(id) => *id,
            Self::Booth(bay) => bay.bank,
            Self::Sofa(bay) => bay.bank,
        }
    }

    /// Some visitors arrive together, others find a place on their own.
    /// Mix a common draw from the installed table with an independent one.
    /// Each has the caller's probability, so no table size is favoured.
    fn requested(
        &self,
        scene: &IndoorManifest,
        courtyard: bool,
        density: f32,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        if courtyard && rng.random_bool(0.68) {
            if let Some(table) = scene.objects[self.support()].interaction_target {
                return stream(scene.objects[table].seed, u64::from_le_bytes(*b"TableDay"))
                    .random_bool(density.into());
            }
        }
        rng.random_bool(density.into())
    }
}

fn chair_occupant(
    scene: &IndoorManifest,
    chair_id: usize,
    engagement: f32,
    computer_surfaces: &std::collections::BTreeSet<usize>,
    rng: &mut ChaCha8Rng,
    room: &RoomGeometry,
) -> Option<IndoorHuman> {
    let chair = &scene.objects[chair_id];
    let surface = chair
        .interaction_target
        .and_then(|i| scene.objects.get(i))
        .filter(|o| o.kind.is_surface());
    // Keep low tops as obstacles without posing a typist at knee height.
    let low_table = surface.is_some_and(|o| {
        super::super::objects::chairs::at_low_table(chair, o, scene.generator_version)
    });
    let surface = surface.filter(|_| !low_table);
    let working_surface = surface.is_some();
    let pose = seated_pose(
        working_surface,
        surface.is_some_and(|s| computer_surfaces.contains(&s.id)),
        engagement,
        rng,
    );
    let mut person = sample_person(
        rng.random(),
        scene.objects.len() + scene.humans.len(),
        chair.position,
        chair.yaw,
        pose,
        Some(chair_id),
        chair.neighbor,
    );
    use super::super::objects::chairs;
    let seat = chairs::installed_seat_height(chair, scene.generator_version);
    let stool =
        matches!(chair.variant, 6 | 7) && scene.generator_version >= chairs::stool::FIT_VERSION;
    if seat.is_some() || stool {
        let program = person
            .pose_program
            .as_mut()
            .expect("sampled person has a pose program");
        program.chair_seat_height_m = seat;
        if let Some(side) = chairs::TeachingSeat::writing_side(chair, scene.generator_version) {
            // Settle a little off the centre of the pan. A single arm with
            // a writing tablet needs room on that side of the waist.
            program.weight_shift = 0.65 * program.weight_shift - 0.023 * side;
            program.lean.y = program.lean.y.max(-0.094);
        }
        program.stool_support = stool.then(|| {
            chairs::stool::parameters_at(chair, scene.generator_version)
                .support_at(chair, scene.generator_version)
        });
        person.joints = program.solve(person.stature, person.build, person.shoulder_width, true);
        if let Some((height, pan)) = seat.zip(chairs::occupied_pan(chair, scene.generator_version))
        {
            let mut fit = poses::PanPosture::fit(&person, height, pan);
            let program = person
                .pose_program
                .as_mut()
                .expect("seated person has a pose");
            if scene.generator_version >= chairs::OCCUPIED_LOUNGE
                && matches!(chair.variant, 0..=5 | 9 | chairs::ENSEMBLE_CHAIR)
            {
                let scale = person.stature / 1.75;
                let limits = chairs::heel_limits(
                    chair,
                    scene.generator_version,
                    program.stance * 0.5,
                    0.087 * scale * person.build.sqrt(),
                );
                let close = [15, 19].into_iter().zip(limits).any(|(ankle, limit)| {
                    limit + 0.025 * scale > -person.joints[ankle].z + fit.forward_m
                });
                // Reaching for the worktop can shorten the forward stride;
                // the compact lap proposal can also draw a shoe back by 42 mm.
                if close
                    || limits
                        .iter()
                        .any(|&limit| limit + 0.025 * scale > 0.34 * scale - 0.042 + fit.forward_m)
                {
                    fit.min_ankle_reach_m = Some(limits);
                }
            }
            program.pan_posture = Some(fit);
            if fit.forward_m != 0. || fit.heel_pitch_rad != 0. || fit.min_ankle_reach_m.is_some() {
                person.joints =
                    program.solve(person.stature, person.build, person.shoulder_width, true);
            }
        }
        update_bounds(&mut person);
    }
    contextual_gaze(scene, &mut person, rng, room);
    if scene.generator_version >= poses::table::VERSION
        && surface.is_some_and(|o| o.kind == ObjectKind::Table)
        && pose != HumanPoseKind::SeatedWorking
        && poses::table::rest_hands(&mut person, 0, scene.generator_version)
    {
        let p = person.pose_program.as_ref().unwrap();
        person.joints = p.solve(person.stature, person.build, person.shoulder_width, true);
        update_bounds(&mut person);
    }
    let attempts = match (working_surface, pose) {
        (true, HumanPoseKind::SeatedListening) if seat.is_some() => FITTED_LISTENER_POSES,
        (true, HumanPoseKind::SeatedTalking | HumanPoseKind::SeatedWorking) => {
            WORKTOP_POSE_ATTEMPTS
        }
        _ => 1,
    };
    // Share the one fixed table across all proposals for this occupant.
    // A neighbour hit by an elbow still gets a separate clearance test.
    let fit = surface
        .filter(|t| t.kind.has_table_outline())
        .map(|t| super::super::layout::SeatFit::new(chair_id, t.id));
    let clear = |h: &IndoorHuman| placement_clear_at_seat(scene, h, &room.columns, fit.as_ref());
    let first = if pose == HumanPoseKind::SeatedWorking {
        0
    } else if clear(&person) {
        return Some(person);
    } else {
        1
    };
    if let Some(table) = surface {
        for proposal in first..attempts {
            let mut h = person.clone();
            fit_worktop_at(
                &mut h,
                table,
                proposal,
                scene.generator_version,
                fit.as_ref(),
            );
            if clear(&h) {
                return Some(h);
            }
        }
    }
    if low_table || scene.attendance.is_some() || terrace(scene) {
        // Keep this person's morphology and clothes. In a crowded row a quiet,
        // compact lap pose can fit where the original gesture or knees cannot.
        person.pose = HumanPoseKind::SeatedListening;
        let base = person.pose_program.as_ref()?;
        let mut lap = poses::PoseProgram::sample(person.seed, person.pose);
        lap.chair_seat_height_m = base.chair_seat_height_m;
        lap.pan_posture = base.pan_posture;
        if lap
            .pan_posture
            .is_some_and(|pan| pan.min_ankle_reach_m.is_some())
        {
            lap.stance = base.stance;
        }
        if chair.variant == 10
            && scene.generator_version >= super::super::program::STUDY_PLACES_VERSION
        {
            lap.weight_shift = base.weight_shift;
            lap.lean.y = lap.lean.y.max(-0.094);
        }
        lap.stool_support = base.stool_support;
        lap.stride *= 0.35;
        let mut fit_rng = stream(person.seed, u64::from_le_bytes(*b"ChairLap"));
        fit_lap(&mut person, lap, &mut fit_rng);
        update_bounds(&mut person);
        if clear(&person) {
            return Some(person);
        }
        // A desk crossbar can occupy the first foot position even when the
        // seat is usable. Try the same supported pose as chair settling.
        if scene.generator_version
            >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION
            && scene.layout == IndoorLayout::LectureHall
        {
            let tucked = drawn_feet_at_worktop(&person, surface?, scene.generator_version)?;
            return (drawn_feet_clear_chair(&tucked, chair, scene.generator_version)
                && clear(&tucked))
            .then_some(tucked);
        }
    }
    None
}

fn fit_lap(h: &mut IndoorHuman, pose: poses::PoseProgram, rng: &mut ChaCha8Rng) {
    let gesture = (h.pose == HumanPoseKind::SeatedTalking).then(|| rng.random_range(0..2));
    rest_arms(h, pose, gesture, rng);
}

/// Lower the unoccupied hand(s) without erasing a sampled reply.
fn rest_arms(
    h: &mut IndoorHuman,
    mut pose: poses::PoseProgram,
    gesture: Option<usize>,
    rng: &mut ChaCha8Rng,
) {
    let neutral = pose.solve(h.stature, h.build, h.shoulder_width, true);
    for (arm, shoulder) in [5, 9].into_iter().enumerate() {
        if Some(arm) == gesture {
            continue;
        }
        let side = if arm == 0 { -1. } else { 1. };
        let wrist = Vec3::new(
            side * rng.random_range(0.06..0.20),
            neutral[0].y + rng.random_range(0.055..0.155),
            -rng.random_range(0.15..0.32),
        );
        pose.aim_wrist(
            arm,
            pose.torso_rotation().inverse() * (wrist - neutral[shoulder]),
            h.stature,
        );
    }
    h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
    h.pose_program = Some(pose);
}

fn standing_pose(rng: &mut ChaCha8Rng) -> HumanPoseKind {
    [
        HumanPoseKind::StandingRelaxed,
        HumanPoseKind::StandingPresenting,
        HumanPoseKind::StandingConversation,
        HumanPoseKind::StandingReading,
        HumanPoseKind::StandingWalking,
    ][rng.random_range(0..5)]
}

fn place_standing(
    scene: &mut IndoorManifest,
    p: Vec3,
    yaw: f32,
    pose: HumanPoseKind,
    reserve_routes: bool,
    rng: &mut ChaCha8Rng,
    room: &RoomGeometry,
) -> bool {
    let mut person = sample_person(
        rng.random(),
        scene.objects.len() + scene.humans.len(),
        p,
        yaw,
        pose,
        None,
        false,
    );
    contextual_gaze(scene, &mut person, rng, room);
    if circulation::admit(scene, &room.columns, &mut person, reserve_routes) {
        scene.humans.push(person);
        true
    } else {
        scene.rejected_human_placements += 1;
        false
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn courtyard_parties_can_share_a_table_without_filling_every_table() {
        use crate::scene::procedural_indoor::objects::tables::bistro;
        let mut covers = [0; 5];
        let mut choices = [0; 2];
        let mut rng = stream(9, 41);
        for seed in 0..192 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.45)
                    .unwrap();
            super::super::validate(&scene).unwrap_or_else(|e| panic!("courtyard {seed}: {e}"));
            for t in scene.objects.iter().filter(|o| bistro::applies(o)) {
                let mut guests = 0;
                for o in scene
                    .objects
                    .iter()
                    .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(t.id))
                {
                    let s = Seat::Chair(o.id);
                    assert!(!s.requested(&scene, true, 0., &mut rng));
                    assert!(s.requested(&scene, true, 1., &mut rng));
                    choices[usize::from(s.requested(&scene, true, 0.45, &mut rng))] += 1;
                    guests += usize::from(scene.humans.iter().any(|h| h.chair == Some(o.id)));
                }
                covers[guests] += 1;
            }
        }
        let rate = choices[1] as f32 / (choices[0] + choices[1]) as f32;
        eprintln!("courtyard café demand {rate:.3}, table occupancy {covers:?}");
        assert!((0.35..0.55).contains(&rate));
        assert!(covers[0] > 30 && covers[1] > 10 && covers[2..].iter().sum::<usize>() > 14);
    }

    #[test]
    fn furniture_and_continuous_engagement_condition_pose_mixture() {
        let work_fraction = |surface, computer, engagement| {
            let mut rng = stream(17, 0x504f5345);
            (0..8192)
                .filter(|_| {
                    seated_pose(surface, computer, engagement, &mut rng)
                        == HumanPoseKind::SeatedWorking
                })
                .count() as f32
                / 8192.
        };
        assert_eq!(work_fraction(false, false, 1.), 0.);
        let low = work_fraction(true, true, 0.);
        let high = work_fraction(true, true, 1.);
        assert!((0.24..0.32).contains(&low));
        assert!((0.66..0.74).contains(&high));
        assert!(work_fraction(true, false, 1.) < high);
    }

    #[test]
    fn presenters_use_continuous_supported_placements_without_a_shared_anchor() {
        use std::collections::BTreeSet;
        let mut positions = BTreeSet::new();
        let mut headings = BTreeSet::new();
        let mut cells = [0usize; 24 * 24];
        let mut count = 0;
        for seed in 0..512 {
            let scene = IndoorManifest::generate_with_humans(
                seed,
                super::super::super::layout::IndoorLayout::Mixed,
                0.65,
                0,
                0.25,
            )
            .unwrap();
            super::super::validate(&scene).unwrap_or_else(|e| panic!("room {seed}: {e}"));
            for person in scene
                .humans
                .iter()
                .filter(|p| !p.neighbor && p.pose == HumanPoseKind::StandingPresenting)
            {
                let p = person.position.xz() / scene.room_size.xz();
                assert!((p - Vec2::new(0.18, -0.34)).length() > 1e-5);
                assert_eq!(person.position.y, scene.floor_height(person.position.xz()));
                positions.insert((
                    (p.x * 10_000.).round() as i32,
                    (p.y * 10_000.).round() as i32,
                ));
                headings.insert(((person.yaw.rem_euclid(TAU) / TAU) * 24.) as u32);
                let cell = ((p + Vec2::splat(0.5)) * 24.)
                    .floor()
                    .as_uvec2()
                    .min(UVec2::splat(23));
                cells[(cell.y * 24 + cell.x) as usize] += 1;
                count += 1;
            }
        }
        eprintln!(
            "PRESENTERS rooms=512 count={count} positions={} directions={}",
            positions.len(),
            headings.len()
        );
        assert!(
            count >= 30,
            "presenters must remain in the population: {count}"
        );
        assert_eq!(
            positions.len(),
            count,
            "repeated normalized presenter anchors"
        );
        assert!(
            headings.len() >= 12,
            "presenters must face varied directions"
        );
        assert!(
            *cells.iter().max().unwrap() < count / 6,
            "single-cell concentration"
        );
    }
}

#[cfg(test)]
mod worktop_audit;
