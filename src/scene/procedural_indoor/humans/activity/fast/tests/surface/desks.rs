use super::*;
mod equipment;
mod readers;
mod tablets;
use crate::scene::procedural_indoor::{
    humans::{self, activity::digits, contact::WorktopContact},
    layout::{IndoorObject, ObjectKind},
    motion,
    objects::tables,
    preparation::SceneGeometry,
};

/// The slab ends at the generated underside. Testing a fixed 70 mm below
/// the work surface mistakes a finger passing under a thin desk for a hit.
struct Desktop {
    top: WorktopContact,
    underside: f32,
}

impl Desktop {
    fn new(h: &humans::IndoorHuman, table: &IndoorObject) -> Self {
        let underside = tables::Clearance::new(table).underside();
        Self {
            top: WorktopContact::new(h, table),
            underside: table.position.y - h.position.y + underside,
        }
    }
}

/// Test the fitted sleeve, skin and individual fingers against the actual
/// support perimeter. A wrist position alone cannot detect a buried cuff.
fn desktop_depth(body: &HumanAssembly, desk: &Desktop, f: &Frame) -> [f32; 2] {
    let mut peak = [0_f32; 2];
    forearm_vertices(body, f, |arm, p| {
        let depth = desk.top.height - p.y;
        if depth > peak[arm] && p.y >= desk.underside && desk.top.contains(p, 0.) {
            peak[arm] = depth;
        }
    });
    peak
}

fn forearm_vertices(body: &HumanAssembly, f: &Frame, mut visit: impl FnMut(usize, Vec3)) {
    let skin = body.activity_skin.as_ref().unwrap();
    let m: Vec<_> = skin.palette.iter().map(|b| b.matrix(f)).collect();
    for (&surface, part) in &body.parts {
        if !matches!(
            surface,
            HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top
        ) {
            continue;
        }
        for (p, &bind) in part.positions.iter().zip(&skin.parts[&surface]) {
            let bone = digits::body_bone(skin.palette[bind as usize].bones[0] as usize);
            if !matches!(bone, 6..=8 | 10..=12) {
                continue;
            }
            let q = m[bind as usize].transform_point3(Vec3::from(*p));
            visit(usize::from(bone >= 10), q);
        }
    }
}

#[test]
#[ignore = "full moving office silhouettes against the rib cage and desk"]
fn desk_motion_fitted_population() {
    let rooms = [IndoorLayout::Coworking, IndoorLayout::OpenOffice]
        .into_iter()
        .flat_map(|l| [549, 543, 546, 557, 564, 583, 550, 563, 589, 599].map(|s| (l, s, 0.52, 1.)));
    check_desk_motion(rooms);
}

#[test]
#[ignore = "fitted students in moving lecture halls against the desk, sleeves and armrests"]
fn lecture_motion_fitted_population() {
    check_desk_motion(classrooms());
}

fn classrooms() -> impl Iterator<Item = (IndoorLayout, u64, f32, f32)> {
    (0..192).map(|s| (IndoorLayout::LectureHall, s, 0.65, 0.75))
}

pub(super) fn prepare_seated_motion(scene: &mut IndoorManifest, lecture: bool) -> SceneGeometry {
    let preset = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    let mut policy = preset.effective_human_motion().unwrap().unwrap();
    if lecture {
        // Exercise whole rows, including the readers. The default
        // dynamic preset animates only a subset of the occupants.
        policy.max_actors = 32;
        policy.fraction = 1.;
        policy.locomotion_fraction = 0.;
    }
    stage(scene, &policy);
    scene.indoor_motion = preset
        .effective_indoor_motion()
        .unwrap()
        .map(motion::IndoorMotionReport::new);
    select(scene, &policy);
    let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(scene));
    motion::prepare_world(scene, &mut geometry);
    humans::validate(scene).unwrap();
    geometry
}

// The listener's original forearm stroke put the hand 36 mm through the
// side of the top. Check every key, including the turns of the thumb.
#[test]
fn lifted_forearms_clear_the_turning_listener_and_keep_both_gestures() {
    // Keep the fixed-elbow regression and verify that the fitted sleeve
    // leaves enough room for the full left stroke on the same chair.
    check_turning_listener(539, SeatedHandMotion::Forearm);
    check_turning_listener(
        bevy_zeroverse_capture::GENERATOR_VERSION,
        SeatedHandMotion::Arm,
    );
}

fn check_turning_listener(version: u32, left: SeatedHandMotion) {
    let mut scene =
        IndoorManifest::furnished_fixture(version, 69, IndoorLayout::LectureHall, 0.65, 0.75)
            .unwrap();
    let index = scene.wearer_index(10_086_442_365_811_912_301);
    // Recreate the oblique starting pose. The current seating sampler also
    // offers an upright, free-elbow gesture for this same listener. Keep
    // the original regression independent of which gesture wins.
    let h = &mut scene.humans[index];
    let pose = h.pose_program.as_mut().unwrap();
    pose.lean = Vec2::new(0.059005, 0.07266283);
    pose.arm_reach = [0.6024852, 0.5383109];
    pose.arm_elevation = [-0.7779833, -0.60118383];
    pose.arm_sweep = [0.09109053, 0.2738134];
    h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
    // The desk fit had also swivelled the left elbow about the fixed
    // shoulder-to-wrist axis. Keep the palm and wrist where they were.
    let shoulder = h.joints[5];
    let axis = (h.joints[7] - shoulder).normalize();
    h.joints[6] = shoulder + Quat::from_axis_angle(axis, 0.36) * (h.joints[6] - shoulder);
    humans::update_bounds(h);
    let geometry = prepare_seated_motion(&mut scene, true);
    let body = &geometry.humans[index];
    let ribs = contact::RibCage::dressed_arms(body);
    let actor = &scene.humans[index];
    let pads = Pads::new(&scene, actor);
    let seat = &scene.objects[actor.chair.unwrap()];
    let support = Desktop::new(actor, &scene.objects[seat.interaction_target.unwrap()]);
    let activity = scene
        .supported_activities
        .iter()
        .find(|a| a.actor_id == actor.id)
        .unwrap();
    let SupportedAction::Seated { hands } = activity.action else {
        panic!("expected a seated listener")
    };
    assert_eq!(hands, [left, SeatedHandMotion::Forearm]);
    let mut elbows = [0.0_f32; 2];
    let mut excursion = [0.0_f32; 2];
    let mut depth = 0.0_f32;
    let frames = &body.fast_clip.as_ref().unwrap().0;
    for f in frames {
        depth = depth.max(ribs.depth(body, f)[1]);
        assert!(desktop_depth(body, &support, f)
            .into_iter()
            .all(|d| d < 0.003));
        if let Some(pads) = &pads {
            assert!(pads.measure(body, f).into_iter().all(|d| d < 0.003));
        }
        for (i, k) in [7, 11].into_iter().enumerate() {
            excursion[i] = excursion[i].max(f.joints[k].distance(body.local_joints[k]));
            elbows[i] = elbows[i].max(f.joints[k - 1].distance(body.local_joints[k - 1]));
        }
    }
    eprintln!(
        "TURNED_LISTENER keys={} wrists_m={excursion:?} depth_m={depth}",
        frames.len()
    );
    for (sweep, distance) in hands.into_iter().zip(elbows) {
        if sweep == SeatedHandMotion::Arm {
            assert!(distance > 0.04);
        } else {
            assert!(distance < 1e-5);
        }
    }
    assert!(depth < 0.005 && excursion.into_iter().all(|v| v > 0.04));
}

// The elbow clears the desk. Without testing the moving body against
// itself, a rotating wrist can still put the thumb through the shirt.
#[test]
fn free_hands_clear_the_listener_through_the_entire_stroke() {
    for (seed, wearer) in [
        (19, 5_656_103_738_958_140_734),
        (108, 12_995_761_216_960_948_705),
        (118, 10_059_448_756_012_225_700),
    ] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.65, 0, 0.75)
                .unwrap();
        let geometry = prepare_seated_motion(&mut scene, true);
        let index = scene.wearer_index(wearer);
        let actor = scene.humans[index].id;
        let body = &geometry.humans[index];
        let ribs = contact::RibCage::dressed_arms(body);
        let clip = body.fast_clip.as_ref().unwrap();
        let mut travel = [0.0_f32; 2];
        for frame in &clip.0 {
            assert!(ribs.depth(body, frame)[1] < 0.005);
            for (i, k) in [7, 11].into_iter().enumerate() {
                travel[i] = travel[i].max(frame.joints[k].distance(body.local_joints[k]));
            }
        }
        eprintln!(
            "LISTENER_HANDS room={seed} actor={actor} keys={} wrists_m={travel:?}",
            clip.0.len()
        );
        if seed == 19 {
            assert!(travel.into_iter().all(|v| v > 0.01));
        }
    }
}

#[test]
fn the_palm_clears_the_shirt_when_a_seated_worker_turns_the_hand() {
    let mut scene =
        IndoorManifest::generate_with_humans(5_025_207, IndoorLayout::LectureHall, 0.65, 0, 0.45)
            .unwrap();
    let geometry = prepare_seated_motion(&mut scene, true);
    let index = scene.wearer_index(14_455_921_404_485_047_435);
    let body = &geometry.humans[index];
    let ribs = contact::RibCage::dressed_arms(body);
    let clip = body.fast_clip.as_ref().unwrap();
    let mut worst = 0.0_f32;
    let mut excursion = [0.0_f32; 2];
    let mut check = |frame: &Frame| {
        worst = worst.max(ribs.depth(body, frame)[1]);
        for (i, joint) in [7, 11].into_iter().enumerate() {
            let travel = frame.joints[joint].distance(body.local_joints[joint]);
            excursion[i] = excursion[i].max(travel);
        }
    };
    for frame in &clip.0 {
        check(frame);
    }
    for i in 0..=64 {
        check(&clip.normalized(i as f32 / 64.));
    }
    assert!(worst < 0.005, "palm inside shirt by {worst} m");
    assert!(excursion[0] > 0.01 && excursion[1] > 0.03, "{excursion:?}");
}

#[test]
#[ignore = "measure the one-time clothing profile and a full seated gesture sweep"]
fn measure_seated_sweeps() {
    use humans::activity::{ArmSweep, SeatedHandMotion};
    use std::{hint::black_box, time::Instant};
    let mut n = 0;
    let mut keys = 0;
    let mut elapsed = std::time::Duration::ZERO;
    const REPS: usize = 13;
    for seed in [19, 44, 69, 89, 91] {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.65, 0, 0.75)
                .unwrap();
        let geometry = prepare_seated_motion(&mut room, true);
        for (person, body) in room.humans.iter().zip(&geometry.humans) {
            let Some(clip) = &body.fast_clip else {
                continue;
            };
            if !person.pose.seated() {
                continue;
            }
            n += 1;
            keys += clip.0.len();
            let start = Instant::now();
            for _ in 0..REPS {
                let model = ArmSweep::fit(black_box(body), room.generator_version);
                black_box(model.blocked(black_box(clip), [SeatedHandMotion::Arm; 2]));
            }
            elapsed += start.elapsed();
        }
    }
    assert!(n >= 20);
    eprintln!(
        "SEATED_SWEEP actors={n} keys={keys} microseconds_per_actor={:.3}",
        elapsed.as_secs_f64() * 1e6 / (n * REPS) as f64
    );
}

fn check_desk_motion(rooms: impl IntoIterator<Item = (IndoorLayout, u64, f32, f32)>) {
    let mut readers = 0;
    let mut lecture = false;
    let mut population = 0;
    let mut animated = 0;
    let mut mobile = 0;
    let mut bound = 0;
    let mut collisions = Vec::new();
    for (layout, seed, density, attendance) in rooms {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, attendance).unwrap();
        let classroom = matches!(layout, IndoorLayout::LectureHall | IndoorLayout::Classroom);
        if classroom && !scene.objects.iter().any(|o| scene.has_study_places(o)) {
            continue;
        }
        lecture |= classroom;
        let geometry = prepare_seated_motion(&mut scene, classroom);
        for (h, b) in scene.humans.iter().zip(&geometry.humans) {
            let Some(table) = h
                .chair
                .and_then(|i| scene.objects[i].interaction_target)
                .map(|i| &scene.objects[i])
                .filter(|t| {
                    (t.kind == ObjectKind::Desk || scene.has_study_places(t)) && h.pose.seated()
                })
            else {
                continue;
            };
            population += 1;
            let palms = h.worktop_contact.as_ref().map_or([false; 2], |c| c.palms);
            bound += usize::from(palms != [false; 2]);
            let Some(a) = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
            else {
                continue;
            };
            animated += 1;
            readers += usize::from(
                h.pose_program
                    .as_ref()
                    .is_some_and(|p| p.page_target_m().is_some()),
            );
            let ribs = contact::RibCage::dressed_arms(b);
            let support = Desktop::new(h, table);
            let mut excursion = [0_f32; 2];
            let mut torso = 0_f32;
            let mut pad_hit = 0_f32;
            let pads = Pads::new(&scene, h);
            let mut depth = [0_f32; 2];
            let mut points = [Vec::new(), Vec::new()];
            for i in 0..=20 {
                let f = b.fast_clip.as_ref().unwrap().at(a.phase(i as f32 / 20.));
                let d = desktop_depth(b, &support, &f);
                let intrusion = ribs.depth(b, &f)[1];
                if let Some(pads) = &pads {
                    let [x, y] = pads.measure(b, &f);
                    pad_hit = pad_hit.max(x.max(y));
                }
                assert!(intrusion.is_finite());
                torso = torso.max(intrusion);
                for (side, k) in [7, 11].into_iter().enumerate() {
                    depth[side] = depth[side].max(d[side]);
                    if palms[side] {
                        assert!(f.joints[k].distance(b.local_joints[k]) < 1e-5);
                    }
                    for &p in &points[side] {
                        excursion[side] = excursion[side].max(f.joints[k].distance(p));
                    }
                    points[side].push(f.joints[k]);
                }
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert!(f.joints[k].distance(b.local_joints[k]) < 1e-5);
                }
            }
            if !depth.iter().all(|&d| d < 0.005) || torso >= 0.005 || pad_hit >= 0.003 {
                collisions.push(format!(
                    "{layout:?} room {seed} person {} {:?} ribs {torso} pads {pad_hit} desk {depth:?}",
                    h.id, a.action
                ));
            }
            mobile += usize::from(excursion[0].max(excursion[1]) > 0.08);
            eprintln!("OFFICE {layout:?} {seed} {} {:?} {palms:?} wrist={excursion:.4?} rib={torso:.4} pad={pad_hit:.4} desk={depth:.4?} contacts={:?}",h.id,h.pose,h.worktop_contact.as_ref().map(|_|&b.contacts));
        }
    }
    eprintln!("OFFICE_SUMMARY n={population} animated={animated} mobile={mobile} contact={bound} readers={readers}");
    assert!(collisions.is_empty(), "{collisions:#?}");
    if lecture {
        assert!(readers >= 12 && animated * 2 > population);
    }
    assert!(population > 20 && bound > 0 && animated > 6 && mobile > 2);
}

/// Render geometry is fitted to the individual. Check the inside of the
/// dressed torso at rest as well as during the moving fixture above.
#[test]
#[ignore = "dressed seated pose population"]
fn dressed_seated_census() {
    check_seated_surfaces(
        [
            IndoorLayout::Coworking,
            IndoorLayout::OpenOffice,
            IndoorLayout::Conference,
        ]
        .into_iter()
        .flat_map(|layout| (543..562).map(move |seed| (layout, seed, 0.52, 1.))),
    );
}

#[test]
#[ignore = "dressed forearm, fingertip and pad contacts in mixed layouts"]
fn dressed_seated_mixed_room_census() {
    check_seated_surfaces(
        (93000..93012)
            .map(|seed| (IndoorLayout::Conference, seed, 0.65, 0.85))
            .chain((0..260).map(|seed| (IndoorLayout::Mixed, seed, 0.7, 0.7))),
    );
}

fn check_seated_surfaces(rooms: impl IntoIterator<Item = (IndoorLayout, u64, f32, f32)>) {
    let mut seen = 0;
    let mut seats = 0;
    let mut armrests = 0;
    let mut deep = 0;
    let mut buried = 0;
    for (layout, seed, density, population) in rooms {
        let scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
        for h in scene
            .humans
            .iter()
            .filter(|h| h.pose.seated() && h.exercise_support().is_none())
        {
            let b = humans::body::build_gesturing(h);
            let f = Frame {
                joints: b.local_joints.as_slice().try_into().unwrap(),
                bones: [Mat4::IDENTITY; 21],
                fingers: [None, None],
                face: None,
                head: b.local_head_rotation,
            };
            let ribs = contact::RibCage::dressed_arms(&b);
            let t = h
                .chair
                .and_then(|i| scene.objects[i].interaction_target)
                .map(|i| &scene.objects[i])
                .filter(|t| matches!(t.kind, ObjectKind::Desk | ObjectKind::Table));
            let depth = t.map_or([0.; 2], |t| desktop_depth(&b, &Desktop::new(h, t), &f));
            if let Some(pads) = Pads::new(&scene, h) {
                let [l, r] = pads.measure(&b, &f);
                seats += 1;
                armrests += usize::from(l.max(r) > 0.003);
                eprintln!(
                    "PADS {layout:?} {seed} {} {:.6} {:.6} {:.5?} {:.5?} {:.5?}",
                    h.id,
                    l,
                    r,
                    pads.lo.to_array(),
                    pads.hi.to_array(),
                    h.joints[5..=12]
                        .iter()
                        .map(|x| x.to_array())
                        .collect::<Vec<_>>()
                );
            }
            for (i, side) in [-1., 1.].into_iter().enumerate() {
                let [s, e, w, p] = std::array::from_fn(|n| f.joints[5 + 4 * i + n]);
                let anchors = b.hand_rig.as_ref().unwrap()[i].anchors();
                let forward = (p - w).normalize();
                let normal = forward.cross(anchors[1][0] - anchors[4][0]).normalize() * side;
                let upper = (e - s).normalize();
                let lower = (w - e).normalize();
                let zero = upper.cross(lower).normalize_or(Vec3::X) * side;
                let top = (-upper).reject_from_normalized(lower).normalize_or(Vec3::Y);
                let aligned = Quat::from_rotation_arc(forward, lower) * normal;
                let roll = aligned.dot(top).atan2(aligned.dot(zero)).to_degrees();
                let wrist = (p - w).angle_between(w - e).to_degrees();
                let elbow = (w - e).angle_between(e - s).to_degrees();
                let finger = [1, 2, 3, 4].map(|finger| {
                    let [knuckle, middle] = anchors[finger];
                    let v = (middle - knuckle).normalize();
                    (-normal.dot(v)).atan2(forward.dot(v)).to_degrees()
                });
                let planted = h.worktop_contact.as_ref().is_some_and(|c| c.palms[i]);
                let lap = humans::poses::lap::palm_down(h, &f.joints, i);
                let position = if planted {
                    "table"
                } else if lap {
                    "lap"
                } else {
                    "free"
                };
                let height = t.map_or(-9., |t| w.y - WorktopContact::new(h, t).height);
                eprintln!("ROLL {layout:?} {seed} {} {:?} {i} {position} {elbow:.1} {wrist:.1} {roll:.1} {:.2} {height:.3} {finger:.1?}",h.id,h.pose,normal.y);
            }
            let intrusion = ribs.depth(&b, &f)[1];
            let local = h.pose_program.as_ref().unwrap().torso_rotation().inverse();
            let coords =
                [6, 7, 8, 10, 11, 12].map(|i| (local * (h.joints[i] - h.joints[0])).to_array());
            eprintln!("SITTER {layout:?} {seed} {} {:?} {:?} {:.6} {:.6} {:.6} {} {:.3} {:.3} {:.3} {coords:.4?}",h.id,h.pose,t.map(|t|t.kind),intrusion,depth[0],depth[1],h.neighbor,h.stature,h.build,h.shoulder_width);
            buried += usize::from(depth.iter().any(|&d| d > 0.010));
            deep += usize::from(intrusion > 0.005);
            seen += 1;
        }
    }
    eprintln!(
        "SITTERS people={seen} deep={deep} buried={buried} padded={seats} pad_hits={armrests}"
    );
    assert_eq!(buried, 0);
    assert!(seen > 250 && seats > 100);
    assert_eq!((deep, armrests), (0, 0));
}

#[test]
fn tight_office_chairs_do_not_pin_a_hand_inside_the_wearer() {
    // Includes two listeners with different builds, one with the chair
    // hemmed in by other desks. Test the dressed mesh, not a wrist target.
    use IndoorLayout::{Classroom, Conference, Coworking, LectureHall, Mixed, OpenOffice};
    let busy = |layout, room, wearer| (layout, room, wearer, 0.52, 1.);
    let mixed = |room, wearer| (Mixed, room, wearer, 0.7, 0.7);
    let listener = |layout, room, wearer| (layout, room, wearer, 0.65, 0.75);
    for (layout, seed, person, density, population) in [
        busy(Coworking, 549, 10_026_513_863_984_771_407),
        busy(Coworking, 557, 5_881_375_814_339_983_572),
        busy(Coworking, 550, 17_943_195_072_323_679_242),
        busy(Coworking, 561, 15_138_438_393_501_020_515),
        // The backrest and the shirt must both clear the new arm pose.
        busy(Coworking, 547, 12_574_813_302_772_394_161),
        busy(OpenOffice, 553, 3_236_028_563_310_129_356),
        busy(Conference, 561, 9_788_917_787_811_954_055),
        // Tight desks, including one wearer with a shoulder already on
        // the support and another with no room to spread the elbows.
        mixed(5, 7_522_302_659_267_881_464),
        mixed(37, 7_418_619_886_077_843_596),
        mixed(116, 12_119_644_196_639_822_121),
        mixed(258, 14_851_531_500_442_984_400),
        // In a tight study bay, the sleeve needs room beside the pad.
        listener(LectureHall, 29, 5_609_376_655_652_486_190),
        // Linked rows with little lateral space on the left and right,
        // an upright hand beside the chest and a low projecting cushion.
        listener(LectureHall, 110, 10_286_455_862_158_379_217),
        listener(LectureHall, 150, 6_324_044_578_344_836_991),
        listener(LectureHall, 166, 8_222_523_570_900_754_626),
        listener(LectureHall, 170, 3_370_870_754_429_135_592),
        listener(LectureHall, 145, 4_448_519_176_327_227_731),
        // Listeners turn towards opposite writing tablets, bringing
        // the other sleeve close to the belly. At the inside corner
        // of two tables a low elbow also passes through an armrest.
        listener(Classroom, 197, 17_018_457_672_084_141_777),
        // The wrist doubles back over the rear of the upper leg.
        listener(Classroom, 309, 13_903_513_214_525_642_632),
        listener(Classroom, 416, 2_401_304_805_667_861_292),
        // A centre bay and an end bay, both with the forearm near
        // the edge of the shared support. Keep the original allocation.
        (
            IndoorLayout::ElevatorLanding,
            5_024_998,
            15_896_125_965_891_114_699,
            0.65,
            0.45,
        ),
        (
            IndoorLayout::ElevatorLanding,
            5_025_018,
            12_646_934_230_975_327_504,
            0.65,
            0.45,
        ),
        // On short wearers a cross-body sweep can clear the wrist
        // target while the inside of the sleeve passes through the ribs.
        (
            IndoorLayout::ClothingStore,
            5_025_516,
            8_445_401_593_080_871_153,
            0.65,
            0.45,
        ),
        (
            IndoorLayout::RehearsalRoom,
            5_025_920,
            365_973_488_966_956_733,
            0.65,
            0.45,
        ),
        // Turning the right elbow off a wide armrest must leave
        // space for the front of a blazer on a turned torso.
        (
            IndoorLayout::Hallway,
            5_025_583,
            13_756_567_564_591_758_555,
            0.65,
            0.45,
        ),
        // A deeper cushion fit lowers the real elbow below its estimate.
        (Coworking, 93004, 14_238_782_600_437_751_591, 0.65, 0.85),
    ] {
        let original = IndoorManifest::furnished_557(seed, layout, density, population);
        check_fitted_wearer(&original, person);
        // A new lunch group or an occupied sofa can change who sits
        // at the desk. Check every live chair as well as the named fit.
        let room =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
        for h in &room.humans {
            if h.chair
                .is_some_and(|id| room.objects[id].kind == ObjectKind::Chair)
            {
                check_fitted_wearer(&room, h.seed);
            }
        }
    }
    // Resolving the actual knee travel in 535 changes which person
    // fits first. Keep both original close fits and check every sitter
    // who took a place in those rooms under the current seating policy.
    for (layout, seed, person, density, population) in [
        busy(Conference, 550, 16_579_647_384_295_521_864),
        mixed(225, 15_265_379_028_929_604_699),
    ] {
        let previous =
            IndoorManifest::furnished_fixture(534, seed, layout, density, population).unwrap();
        check_fitted_wearer(&previous, person);
        let current =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
        assert_eq!(previous.layout, current.layout);
        assert!(current.humans.iter().any(|h| h.pose.seated()));
        for h in current.humans.iter().filter(|h| h.pose.seated()) {
            check_fitted_wearer(&current, h.seed);
        }
    }
    // Include the original hemmed-in office chair, two different
    // conference builds, and a tight tablet on the listening side.
    // The same wearer seed can move from a tablet to a writing desk
    // when the banks change. Keep those original chair fits as well.
    for (room, person) in [
        (560, 5_584_620_127_464_711_407),
        (554, 4_002_184_543_931_751_807),
        (554, 8_813_074_350_118_519_931),
        (77, 4_556_265_417_461_773_795),
        (232, 9_436_087_417_544_309_748),
        (197, 17_018_457_672_084_141_777),
        (309, 13_903_513_214_525_642_632),
        (416, 2_401_304_805_667_861_292),
    ] {
        check_fitted_wearer(&humans::fixtures::fitted_seat(room, person), person);
    }
}

#[test]
fn short_forearms_clear_the_torso_on_a_deep_lounge_seat() {
    // The occupied seats in this office can change even though the lounge
    // chair is still present. Refit the original wearer on that exact seat.
    let seed = 5_021_701;
    let person = 11_458_949_932_855_998_985;
    let fitted = humans::fixtures::fitted_seat(seed, person);
    let h = fitted.wearer(person);
    let pan = h.pose_program.as_ref().unwrap().pan_posture.unwrap();
    assert!(h.arm_lengths()[1] < 0.22);
    assert!(pan.forward_m > 0.14);
    check_fitted_wearer(&fitted, person);

    // Also exercise the live allocation, including any replacement sitters.
    let office =
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
    let mut seated = office.humans.iter().filter(|h| h.pose.seated()).peekable();
    assert!(seated.peek().is_some());
    for sitter in seated {
        check_fitted_wearer(&office, sitter.seed);
    }
}

#[test]
fn a_reader_can_let_the_elbow_drop_even_beside_a_wide_pad() {
    // One upper arm used to lift above the shoulder. Another dangled
    // vertically from a high elbow, despite clear space beside the pad.
    for (room, person, arm) in [
        (269, 8_509_062_008_803_375_136, 0),
        (1176, 8_472_339_664_105_629_910, 1),
        (1385, 6_430_020_145_842_735_624, 1),
    ] {
        let seated = |v| {
            IndoorManifest::furnished_fixture(v, room, IndoorLayout::Classroom, 0.65, 0.75).unwrap()
        };
        let previous = seated(546);
        let fitted = seated(547);
        let old = previous.wearer(person);
        let h = fitted.wearer(person);
        assert_eq!(old.position, h.position);
        assert_eq!(old.chair, h.chair);
        let k = 5 + arm * 4;
        let drop = |human: &IndoorHuman| {
            let upper = human.joints[k] - human.joints[k + 1];
            upper.y / upper.length()
        };
        assert!(drop(old) < 0.50, "{room}");
        assert!(drop(h) > 0.55, "{room}");
        let opposite = 5 + (1 - arm) * 4;
        assert_eq!(
            old.joints[opposite..opposite + 4],
            h.joints[opposite..opposite + 4]
        );
        // The book is on the student's desk. A target is recorded only
        // when the page is visible and within the neck's range.
        let page = |h: &IndoorHuman| h.pose_program.as_ref().unwrap().page_target_m();
        assert_eq!(page(old), page(h), "{room}");
        if room == 269 {
            assert!(page(h).is_some());
        }
    }
}

#[test]
fn a_settling_palm_keeps_its_sleeve_outside_the_shirt() {
    let wearer = 39_161_445_221_569_864;
    let fit = |version| {
        IndoorManifest::furnished_fixture(version, 552, IndoorLayout::Coworking, 0.52, 1.).unwrap()
    };
    let old = fit(538);
    let room = fit(539);
    let before = old.wearer(wearer);
    let after = room.wearer(wearer);
    assert!(humans::poses::lap::palm_down(before, &before.joints, 1));
    assert_eq!(after.position, before.position);
    // The other arm and both legs stay fixed. Keep the free palm on
    // the same thigh instead of picking a new raised gesture.
    assert!(humans::poses::lap::palm_down(after, &after.joints, 1));
    assert_eq!(after.joints[..10], before.joints[..10]);
    assert_eq!(after.joints[13..], before.joints[13..]);
    assert!(after.joints[10].distance(before.joints[10]) > 0.003);
    assert_eq!(after.joints[11].y, before.joints[11].y);
    assert!(after.joints[11].distance(before.joints[11]) <= humans::poses::LAP_FIT_TRAVEL_M);
    assert!(after.joints[11].z < before.joints[11].z);
    for j in 9..=11 {
        let length = |h: &IndoorHuman| h.joints[j].distance(h.joints[j + 1]);
        assert!((length(before) - length(after)).abs() < 1e-5);
    }
    check_fitted_wearer(&room, wearer);
}

/// A conversational seat has a table link but no supported reach. In the
/// open office the short listener's inside sleeve used to cross the shirt.
#[test]
fn coffee_table_gestures_clear_the_clothes_and_chair_throughout_the_clip() {
    use crate::scene::procedural_indoor::program::SOCIAL_SPACE_VERSION;
    for (seed, layout, density, people, wearers) in [
        (
            258,
            IndoorLayout::Mixed,
            0.7,
            0.7,
            &[17_200_322_007_066_281_589][..],
        ),
        (
            7_531_680,
            IndoorLayout::Lounge,
            0.65,
            0.45,
            &[13_795_126_144_308_181_016, 525_424_843_092_580_510],
        ),
        // A turned listener in a loose cardigan on a deep sofa cushion.
        (
            7_501_751,
            IndoorLayout::Coworking,
            0.65,
            0.45,
            &[6_940_112_289_693_694_129],
        ),
    ] {
        let mut room =
            IndoorManifest::furnished_fixture(SOCIAL_SPACE_VERSION, seed, layout, density, people)
                .unwrap();
        for &wearer in wearers {
            check_fitted_wearer(&room, wearer);
        }
        let geometry = prepare_seated_motion(&mut room, true);
        for &wearer in wearers {
            let i = room.wearer_index(wearer);
            let h = &room.humans[i];
            let seat = &room.objects[h.chair.unwrap()];
            assert!(
                seat.kind == ObjectKind::Sofa
                    || seat
                        .interaction_target
                        .is_some_and(|t| room.objects[t].kind == ObjectKind::CoffeeTable)
            );
            assert!(h.worktop_contact.is_none());
            let body = &geometry.humans[i];
            let clip = body.fast_clip.as_ref().unwrap();
            let activity = room
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
                .unwrap();
            let ribs = contact::RibCage::dressed_arms(body);
            let pads = Pads::new(&room, h);
            for step in 0..=24 {
                let f = clip.at(activity.phase(step as f32 / 24.));
                let depth = ribs.depth(body, &f)[1];
                assert!(depth < 0.005, "{seed} {wearer} step {step} torso {depth}");
                if let Some(pad) = &pads {
                    let overlap = pad.measure(body, &f);
                    assert!(
                        overlap.iter().all(|&d| d < 0.003),
                        "{seed} {wearer} step {step} chair {overlap:?}"
                    );
                }
            }
        }
    }
}

fn check_fitted_wearer(scene: &IndoorManifest, person: u64) {
    let seed = scene.seed;
    let h = scene.wearer(person);
    assert!(h.pose.seated());
    let b = humans::body::build_gesturing(h);
    let f = Frame {
        joints: b.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        fingers: [None, None],
        face: None,
        head: b.local_head_rotation,
    };
    if let Some(pads) = Pads::new(scene, h) {
        let overlap = pads.measure(&b, &f);
        assert!(
            overlap.iter().all(|&v| v < 0.003),
            "chair {seed} {person} {overlap:?}"
        );
    }
    let depth = contact::RibCage::dressed_arms(&b).depth(&b, &f)[1];
    assert!(
        depth < 0.005,
        "room {seed}, wearer {person}, intrusion {depth}"
    );
}

// The ordinary human clearance mask deliberately skips the occupied chair.
// Test points against the curved upper/lower faces of the pad actually built
// for this product, not just the rectangular proposal clearance.
struct Pads {
    lo: Vec3,
    hi: Vec3,
    triangles: Vec<[Vec3; 3]>,
}
impl Pads {
    fn new(scene: &IndoorManifest, h: &IndoorHuman) -> Option<Self> {
        use crate::scene::procedural_indoor::objects;
        let chair = scene.objects.get(h.chair?)?;
        if chair.kind != ObjectKind::Chair || !matches!(chair.variant, 0..=5 | 9) {
            return None;
        }
        let p = objects::chairs::parameters_at(chair, scene.generator_version);
        let (lo, hi) = p.arm_pad_bounds(chair, scene.generator_version)?;
        let (lo, hi) = (lo - Vec3::splat(1e-5), hi + Vec3::splat(1e-5));
        let mut triangles = vec![];
        let a = objects::build_object(chair);
        for g in a.parts.values() {
            for indices in g.indices.as_chunks::<3>().0 {
                let tri = indices.map(|i| Vec3::from_array(g.positions[i as usize]));
                if tri.iter().all(|v| v.cmpge(lo).all() && v.cmple(hi).all()) {
                    triangles.push(tri);
                }
            }
        }
        assert!(
            triangles.len() >= 144,
            "{} {:?}",
            triangles.len(),
            chair.variant
        );
        Some(Self { lo, hi, triangles })
    }
    fn measure(&self, body: &HumanAssembly, f: &Frame) -> [f32; 2] {
        let rig = body.activity_skin.as_ref().unwrap();
        let palette: Vec<_> = rig.palette.iter().map(|b| b.matrix(f)).collect();
        let mut peak = [0_f32; 2];
        for (&s, g) in &body.parts {
            if !matches!(
                s,
                HumanSurface::Skin | HumanSurface::Shirt | HumanSurface::Top
            ) {
                continue;
            }
            for (&p, &k) in g.positions.iter().zip(&rig.parts[&s]) {
                let bone = digits::body_bone(rig.palette[k as usize].bones[0] as usize);
                if !matches!(bone, 5..=12) {
                    continue;
                }
                let mut v = palette[k as usize].transform_point3(Vec3::from(p));
                v.x = v.x.abs();
                let arm = usize::from(bone >= 9);
                if !(v.cmpge(self.lo).all() && v.cmple(self.hi).all()) {
                    continue;
                }
                let mut top = f32::NEG_INFINITY;
                let mut base = f32::INFINITY;
                for &[a, b, c] in &self.triangles {
                    let e = b - a;
                    let g = c - a;
                    let det = e.xz().perp_dot(g.xz());
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let d = v - a;
                    let t = d.xz().perp_dot(g.xz()) / det;
                    let u = e.xz().perp_dot(d.xz()) / det;
                    if t >= 0. && u >= 0. && t + u <= 1. {
                        let y = a.y + t * e.y + u * g.y;
                        top = top.max(y);
                        base = base.min(y);
                    }
                }
                peak[arm] = peak[arm].max((v.y - base).min(top - v.y));
            }
        }
        peak
    }
}

#[test]
fn a_listener_at_an_oblique_edge_keeps_the_cuff_out_of_the_shirt() {
    // Left and right corners, with different desk edges and chair backs.
    // In each case the original hand cleared the table by folding through
    // the wearer's abdomen. Check both the initial fit and moving fingers.
    for (layout, seed, wearer) in [
        (
            IndoorLayout::Conference,
            5_024_425,
            2_722_036_563_473_534_526,
        ),
        (IndoorLayout::Mixed, 5_020_682, 624_677_312_083_160_698),
        (IndoorLayout::Mixed, 5_020_718, 9_413_971_967_263_503_277),
    ] {
        let mut scene = IndoorManifest::furnished_557(seed, layout, 0.65, 0.45);
        check_fitted_wearer(&scene, wearer);
        let geometry = prepare_seated_motion(&mut scene, true);
        let actor = scene.wearer(wearer);
        let i = scene.humans.iter().position(|p| p.seed == wearer).unwrap();
        let seat = &scene.objects[actor.chair.unwrap()];
        let top = Desktop::new(actor, &scene.objects[seat.interaction_target.unwrap()]);
        let body = &geometry.humans[i];
        let ribs = contact::RibCage::dressed_arms(body);
        let clip = body.fast_clip.as_ref().unwrap();
        assert!(!clip.0.is_empty());
        for frame in &clip.0 {
            let arm = ribs.depth(body, frame)[1];
            let edge = desktop_depth(body, &top, frame);
            assert!(
                arm < 0.005 && edge.iter().all(|d| *d < 0.005),
                "{seed} {arm} {edge:?}"
            );
        }
    }
}

/// The chair blocked the first gesture. Its replacement planted the
/// elbow and lifted a rotated thumb 31 mm inside the wearer's shirt.
/// The final accepted clip, including articulated fingers, is the test.
#[test]
fn a_compact_response_still_moves_and_keeps_the_thumb_outside_the_shirt() {
    let mut scene = humans::fixtures::fitted_seat(93003, 1_702_615_953_611_218_326);
    let cfg = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    let mut activity = policy();
    activity.locomotion_fraction = 0.;
    stage(&mut scene, &activity);
    scene.indoor_motion = cfg
        .effective_indoor_motion()
        .unwrap()
        .map(motion::IndoorMotionReport::new);
    select(&mut scene, &activity);
    let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
    motion::prepare_world(&mut scene, &mut geometry);
    humans::validate(&scene).unwrap();

    let (who, actor) = scene
        .humans
        .iter()
        .enumerate()
        .find(|(_, h)| h.seed == 1_702_615_953_611_218_326)
        .unwrap();
    let a = scene
        .supported_activities
        .iter()
        .find(|a| a.actor_id == actor.id)
        .unwrap();
    assert!(matches!(
        a.action,
        SupportedAction::Seated {
            hands: [SeatedHandMotion::Forearm, _]
        }
    ));
    let b = &geometry.humans[who];
    let clip = b.fast_clip.as_ref().unwrap();
    let chest = contact::RibCage::dressed_arms(b);
    let pads = Pads::new(&scene, actor).unwrap();
    let mut travel = 0_f32;
    let mut depth = 0_f32;
    for f in &clip.0 {
        assert!(f.joints[6].distance(b.local_joints[6]) < 1e-5);
        travel = travel.max(f.joints[7].distance(b.local_joints[7]));
        depth = depth.max(chest.depth(b, f)[1]);
        assert!(pads.measure(b, f).iter().all(|&v| v < 0.003));
    }
    eprintln!("FITTED_RESPONSE travel_m={travel} depth_m={depth}");
    assert!(travel > 0.06 && depth < 0.004);
}

#[test]
#[ignore = "dressed students in shared rows"]
fn dressed_student_census() {
    check_seated_surfaces(classrooms());
}

#[test]
#[ignore = "dressed students and moving hands on angled classroom tables"]
fn classroom_table_pose_survey() {
    let grouped = || (0..512).map(|s| (IndoorLayout::Classroom, s, 0.65, 0.75));
    check_seated_surfaces(grouped());
    check_desk_motion(grouped());
}
