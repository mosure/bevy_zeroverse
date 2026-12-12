use super::*;
use crate::scene::procedural_indoor::humans;
use std::collections::HashSet;

#[test]
fn room_demand_has_empty_full_and_intermediate_draws_and_tracks_density() {
    for density in [0., 0.05, 0.25, 0.5, 0.9, 1.] {
        let mut sum = 0;
        let mut distinct = HashSet::new();
        for seed in 0..4096 {
            let mut r = stream(seed, u64::from_le_bytes(*b"RoomFill"));
            let f = fraction(density, &mut r);
            let n = count(40, f, &mut r);
            assert!(n <= 40);
            sum += n;
            distinct.insert(n);
        }
        assert!((sum as f32 / (4096. * 40.) - density).abs() < 0.016);
        if density == 0. || density == 1. {
            assert_eq!(distinct, HashSet::from([(40. * density) as usize]));
        } else {
            assert!(distinct.contains(&0) && distinct.contains(&40) && distinct.len() >= 16);
        }
        if density == 0.25 {
            assert_eq!(distinct.len(), 41);
        }
    }
}

#[test]
fn gathering_attendance_uses_installed_places_and_clear_floor() {
    for layout in [
        IndoorLayout::LectureHall,
        IndoorLayout::Conference,
        IndoorLayout::Cafeteria,
    ] {
        let mut empty = 0;
        let mut busiest = (0, 0, 0);
        let mut best_seated = (0, 0, 0);
        let mut max_standing = 0;
        let mut booths = 0;
        let mut busy = 0;
        let mut few = 0;
        let mut many = 0;
        let mut packed = (0, 0, 0, 0);
        let mut full = 0;
        for seed in 0..96 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.25).unwrap();
            humans::validate(&scene).unwrap_or_else(|error| panic!("{layout:?} {seed}: {error}"));
            let demand = scene.attendance.unwrap();
            let seats = scene.humans.iter().filter(|h| h.pose.seated()).count();
            let standing = scene.humans.len() - seats;
            let mut occupied = HashSet::new();
            for h in &scene.humans {
                if let Some(id) = h.chair {
                    assert!(occupied.insert((id, h.waiting_seat().map(|s| s.bay))));
                    booths += usize::from(scene.objects[id].kind == ObjectKind::Banquette);
                } else {
                    let (lo, hi) = h.bounds();
                    assert!(standing_access(&scene, lo, hi));
                }
            }
            assert!(
                seats <= demand.requested_seated
                    && demand.requested_seated <= demand.seated_positions
            );
            assert!(
                standing <= demand.requested_standing
                    && demand.requested_standing <= demand.standing_positions
            );
            empty += usize::from(scene.humans.is_empty());
            few += usize::from(!scene.humans.is_empty() && seats * 4 <= demand.seated_positions);
            busy += usize::from(
                demand.seated_positions >= 4 && seats * 4 >= demand.seated_positions * 3,
            );
            many += usize::from(seats > 16);
            if demand.seated_positions >= 12 {
                packed = packed.max((
                    100 * seats / demand.seated_positions,
                    seats,
                    demand.seated_positions,
                    seed,
                ));
            }
            full += usize::from(demand.seated_positions >= 4 && seats == demand.seated_positions);
            busiest = busiest.max((scene.humans.len(), seats, seed));
            best_seated = best_seated.max((seats, demand.seated_positions, seed));
            max_standing = max_standing.max(standing);
        }
        eprintln!("{layout:?} 96 default-density rooms: empty={empty}, lightly seated={few}, at least 75% seated (4+ places)={busy}, above 16 seated={many}, most people (total,seated,seed)={busiest:?}, most seated (seated,positions,seed)={best_seated:?}, most standing={max_standing}, booth diners={booths}, fully seated (4+ places)={full}, highest fill (12+ places; percent,seated,offered,seed)={packed:?}");
        assert!(empty >= 5 && few >= 8 && busy >= 2 && max_standing > 2);
        if layout == IndoorLayout::LectureHall {
            assert!(best_seated.0 > 16);
        }
    }
}

#[test]
fn endpoints_replay_and_archive_initial_attendance() {
    let make = |n, density| {
        IndoorManifest::generate_with_humans(42, IndoorLayout::LectureHall, 0.65, n, density)
            .unwrap()
    };
    let empty = make(0, 0.);
    assert!(empty.humans.is_empty() && empty.attendance.is_none());
    let full = make(0, 1.);
    let receipt = full.attendance.unwrap();
    assert_eq!(receipt.requested_seated, receipt.seated_positions);
    assert_eq!(receipt.requested_standing, receipt.standing_positions);
    let cameras = make(2, 1.);
    assert_eq!(full.humans, cameras.humans);
    assert_eq!(full.attendance, cameras.attendance);
    assert_eq!(
        serde_json::from_slice::<IndoorManifest>(&serde_json::to_vec(&full).unwrap())
            .unwrap()
            .attendance,
        full.attendance
    );
    let mut legacy = serde_json::to_value(&full).unwrap();
    legacy.as_object_mut().unwrap().remove("attendance");
    assert!(serde_json::from_value::<IndoorManifest>(legacy)
        .unwrap()
        .attendance
        .is_none());
}

#[test]
fn diners_can_share_a_banquette_without_sharing_a_cushion_place() {
    for seed in 0..64 {
        for layout in [
            IndoorLayout::Cafeteria,
            IndoorLayout::Restaurant,
            IndoorLayout::Cafe,
        ] {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            let mut occupied = std::collections::BTreeMap::<usize, HashSet<usize>>::new();
            for h in &room.humans {
                if let (Some(id), Some(seat)) = (h.chair, h.waiting_seat()) {
                    assert_eq!(room.objects[id].kind, ObjectKind::Banquette);
                    assert!(occupied.entry(id).or_default().insert(seat.bay));
                }
            }
            if occupied.values().any(|bays| bays.len() > 1) {
                humans::validate(&room).unwrap();
                eprintln!("Shared dining booth in {layout:?} seed {seed}: {occupied:?}");
                return;
            }
        }
    }
    panic!("no shared dining booth in the full-attendance cohort");
}

#[test]
fn busy_class_can_animate_a_bounded_subset_of_the_cast() {
    use crate::human_motion::{HumanMotionConfig, HumanMotionEngine};
    let mut room = (0..32)
        .find_map(|seed| {
            let m =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.65, 0, 1.)
                    .ok()?;
            (m.humans.len() > 16).then_some(m)
        })
        .expect("large lecture cast");
    let count = room.humans.len();
    let policy = HumanMotionConfig {
        engine: HumanMotionEngine::Procedural,
        max_actors: 3,
        fraction: 1.,
        locomotion_fraction: 0.,
        frames: 40,
        ..Default::default()
    };
    humans::activity::fast::select(&mut room, &policy);
    let motion = room.fast_human_motion.as_ref().unwrap();
    motion.validate(&room).unwrap();
    assert_eq!(motion.selected.len(), policy.max_actors);
    assert_eq!(room.humans.len(), count);
}

#[test]
fn populated_training_rooms_admit_multiple_cameras_with_valid_geometry() {
    use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};
    for (layout, seed, minimum) in [
        (IndoorLayout::LectureHall, 52, 17),
        (IndoorLayout::Conference, 71, 12),
        // The small cafeteria has six places and demand for five. Keep it
        // alongside a busy dining room with enough seats for the crowd check.
        (IndoorLayout::Cafeteria, 71, 5),
        (IndoorLayout::Cafeteria, 37, 10),
    ] {
        let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 3, 0.25).unwrap();
        validate_layout(&room).unwrap();
        assert_eq!(room.cameras.len(), 3);
        let seated = room.humans.iter().filter(|h| h.pose.seated()).count();
        let demand = room.attendance.unwrap();
        assert!(
            seated >= minimum,
            "{layout:?} {seed}, seated {seated}, {demand:?}"
        );
        if layout == IndoorLayout::Cafeteria && seed == 71 {
            assert_eq!(seated, demand.requested_seated);
        }
        let stats = validate_geometry(&room).unwrap();
        assert_eq!(stats.human_envelopes_checked, room.humans.len());
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "native headless RGB, semantic and per-person pose capture"]
fn full_audience_survives_color_semantic_and_pose_capture() {
    use crate::{
        app::BevyZeroverseConfig,
        render::{semantic::SemanticLabel, RenderMode},
        scene::{
            procedural_indoor::motion::capture_tests::{
                aim, capture, load, save_color_gallery, SAMPLER,
            },
            ZeroverseSceneType,
        },
    };
    let _lock = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::LectureHall;
    // This lecture hall has seats in both the main hall and the adjoining room.
    // Request full attendance explicitly so the fixture exercises every seat.
    let seed = 86;
    let modes = vec![RenderMode::Color, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_human_density: 1.,
        num_cameras: 1,
        width: 640.,
        height: 384.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        playback_steps: 1,
        render_modes: modes.clone(),
        rotation_augmentation: false,
        initialize_scene: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        ..default()
    });
    let audience: Vec<_> = room
        .humans
        .iter()
        .filter(|h| !h.neighbor && h.pose.seated())
        .collect();
    assert!(
        audience.len() > 16,
        "{} people seated in the hall",
        audience.len()
    );
    assert_eq!(
        room.humans.iter().filter(|h| h.pose.seated()).count(),
        room.attendance.unwrap().seated_positions
    );
    let center = audience.iter().map(|h| h.position).sum::<Vec3>() / audience.len() as f32;
    let toward = Vec3::new(0.17 * room.room_size.x, 0., -0.42 * room.room_size.z);
    let eye = toward.with_y(
        (room.ceiling_height(toward.xz()) - 0.35).min(room.floor_height(toward.xz()) + 2.90),
    );
    aim(&mut app, &[(eye, center + Vec3::Y * 0.94)], 71.);
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 1, &[0], "ZEROVERSE_AUDIENCE_IMAGE");
    let expected: HashSet<_> = room.humans.iter().map(|h| h.id as i64).collect();
    let boxed: HashSet<_> = sample
        .object_obbs
        .iter()
        .filter(|b| b.class_name == "person")
        .map(|b| b.instance_id.unwrap())
        .collect();
    assert_eq!(boxed, expected);
    let poses = sample.human_poses_for_view(0).unwrap();
    assert_eq!(
        poses
            .people
            .iter()
            .map(|h| h.instance_id.unwrap())
            .collect::<HashSet<_>>(),
        expected
    );
    assert_eq!(poses.people.len(), expected.len());
    assert!(poses
        .people
        .iter()
        .all(|h| h.joints.len() == humans::HUMAN_BONE_NAMES.len()));
    let in_view = poses
        .people
        .iter()
        .filter(|h| h.joints.iter().any(|j| j.in_frustum))
        .count();
    let label = SemanticLabel::Person.color().to_linear().to_f32_array();
    let pixels = bytemuck::cast_slice::<u8, [f32; 4]>(&sample.views[0].semantic)
        .iter()
        .filter(|&&v| v == label)
        .count();
    assert!(
        in_view > 10 && pixels > 800,
        "seed {seed}: {in_view} in view, {pixels} person pixels"
    );
    eprintln!("Lecture hall {seed}, {} seated in the main hall, {} annotated people, {in_view} in frustum, {pixels} person pixels", audience.len(), expected.len());
}
#[test]
fn browsing_rooms_admit_both_quiet_and_busy_floor_use() {
    for layout in [
        IndoorLayout::Gallery,
        IndoorLayout::Showroom,
        IndoorLayout::GroceryStore,
        IndoorLayout::ClothingStore,
    ] {
        let (mut quiet, mut busy) = (false, false);
        for seed in 0..28 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.25).unwrap();
            crate::scene::procedural_indoor::validation::validate_layout(&scene).unwrap();
            let demand = scene.attendance.unwrap();
            let standing: Vec<_> = scene
                .humans
                .iter()
                .filter(|h| !h.neighbor && h.chair.is_none())
                .collect();
            assert!(standing.len() <= demand.requested_standing);
            for h in &standing {
                let (lo, hi) = h.bounds();
                assert!(standing_access(&scene, lo, hi));
            }
            quiet |= standing.is_empty();
            busy |= standing.len() >= 3;
        }
        assert!(quiet && busy, "{layout:?} quiet={quiet} busy={busy}");
    }
}

#[test]
fn lost_presentation_uses_a_visible_audience_and_one_offered_site() {
    let mut room =
        IndoorManifest::generate_with_humans(52, IndoorLayout::LectureHall, 0.65, 0, 0.25).unwrap();
    let mut audience = room
        .humans
        .iter()
        .find(|h| h.pose.seated() && !h.neighbor)
        .unwrap()
        .clone();
    // Isolate a spectator and two possible standing positions. Remove
    // the lecture rows, including their circulation and seating reserves.
    room.program = None;
    room.envelope = None;
    room.ceiling_installation = None;
    room.assembly_diagnostics.programs.clear();
    room.room_size = Vec3::new(16., 5., 16.);
    room.floor_plan = crate::scene::procedural_indoor::floorplan::FloorPlan::OpenHall;
    room.entry_door = None;
    let mut screen = room.objects[0].clone();
    room.objects.clear();
    audience.id = 0;
    audience.position = Vec3::ZERO;
    let front = rig::head_rotation(&audience.joints, &audience) * Vec3::NEG_Z;
    audience.yaw = -(-front.x).atan2(-front.z);
    assert!(sight::facing(&audience, Vec3::new(0., 1.62, -2.6)) > 0.48);
    room.humans = vec![audience];
    let plan = || StandingPlan {
        sites: vec![
            (Vec3::Z * 2.6, 0., HumanPoseKind::StandingRelaxed),
            (Vec3::NEG_Z * 2.6, 0., HumanPoseKind::StandingRelaxed),
        ],
        missed_presenter: true,
    };
    let mut clear = room.clone();
    let mut sites = plan();
    sites.recover_presenter(&mut clear, &RoomGeometry::default());
    assert_eq!(sites.sites.len(), 1);
    assert_eq!(clear.humans.len(), 2);
    let host = &clear.humans[1];
    assert_eq!(host.pose, HumanPoseKind::StandingPresenting);
    assert_eq!(host.position, Vec3::NEG_Z * 2.6);
    assert!(sight::facing(host, sight::head(&clear.humans[0])) > 0.86);
    screen.kind = ObjectKind::Whiteboard;
    screen.position = Vec3::NEG_Z * 1.3;
    screen.yaw = 0.;
    screen.size = Vec3::new(2., 2., 0.12);
    room.objects.push(screen);
    room.humans[0].id = room.objects.len();
    let mut blocked = plan();
    blocked.recover_presenter(&mut room, &RoomGeometry::default());
    assert_eq!(room.humans.len(), 1);
    assert_eq!(blocked.sites.len(), 2);
}
