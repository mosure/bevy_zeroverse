use super::*;
mod tablets;
use crate::scene::procedural_indoor::{
    humans::{self, activity::digits, contact::WorktopContact},
    layout::ObjectKind,
    motion,
    preparation::SceneGeometry,
};

/// Test the fitted sleeve, skin and individual fingers against the actual
/// support perimeter. A wrist position alone cannot detect a buried cuff.
fn desktop_depth(body: &HumanAssembly, support: &WorktopContact, f: &Frame) -> [f32; 2] {
    let skin = body.activity_skin.as_ref().unwrap();
    let m: Vec<_> = skin.palette.iter().map(|b| b.matrix(f)).collect();
    let mut peak = [0_f32; 2];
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
            let d = support.height - q.y;
            let arm = usize::from(bone >= 10);
            if d > peak[arm] && d < 0.07 && support.contains(q, 0.) {
                peak[arm] = d;
            }
        }
    }
    peak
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

fn prepare_seated_motion(scene: &mut IndoorManifest, lecture: bool) -> SceneGeometry {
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
    let mut scene =
        IndoorManifest::generate_with_humans(69, IndoorLayout::LectureHall, 0.65, 0, 0.75).unwrap();
    let geometry = prepare_seated_motion(&mut scene, true);
    let index = scene.wearer_index(10_086_442_365_811_912_301);
    let body = &geometry.humans[index];
    let ribs = contact::RibCage::dressed_arms(body);
    let mut excursion = [0.0_f32; 2];
    let mut depth = 0.0_f32;
    let frames = &body.fast_clip.as_ref().unwrap().0;
    for f in frames {
        depth = depth.max(ribs.depth(body, f)[1]);
        for (i, k) in [7, 11].into_iter().enumerate() {
            excursion[i] = excursion[i].max(f.joints[k].distance(body.local_joints[k]));
            assert!(f.joints[k - 1].distance(body.local_joints[k - 1]) < 1e-5);
        }
    }
    eprintln!(
        "TURNED_LISTENER keys={} wrists_m={excursion:?} depth_m={depth}",
        frames.len()
    );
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
                let model = ArmSweep::fit(black_box(body));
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
            let support = WorktopContact::new(h, table);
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
            let depth = t.map_or([0.; 2], |t| {
                desktop_depth(&b, &WorktopContact::new(h, t), &f)
            });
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
        busy(OpenOffice, 560, 5_584_620_127_464_711_407),
        busy(Conference, 554, 4_002_184_543_931_751_807),
        busy(Coworking, 550, 17_943_195_072_323_679_242),
        busy(Coworking, 561, 15_138_438_393_501_020_515),
        busy(Conference, 550, 16_579_647_384_295_521_864),
        busy(Conference, 554, 8_813_074_350_118_519_931),
        // The backrest and the shirt must both clear the new arm pose.
        busy(Coworking, 547, 12_574_813_302_772_394_161),
        busy(OpenOffice, 553, 3_236_028_563_310_129_356),
        busy(Conference, 561, 9_788_917_787_811_954_055),
        // Tight desks, including one wearer with a shoulder already on
        // the support and another with no room to spread the elbows.
        mixed(5, 7_522_302_659_267_881_464),
        mixed(37, 7_418_619_886_077_843_596),
        mixed(116, 12_119_644_196_639_822_121),
        mixed(225, 15_265_379_028_929_604_699),
        mixed(232, 9_436_087_417_544_309_748),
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
        listener(Classroom, 77, 4_556_265_417_461_773_795),
        listener(Classroom, 197, 17_018_457_672_084_141_777),
        // The wrist doubles back over the rear of the upper leg.
        listener(Classroom, 309, 13_903_513_214_525_642_632),
        listener(Classroom, 416, 2_401_304_805_667_861_292),
        // A deeper cushion fit lowers the real elbow below its estimate.
        (Coworking, 93004, 14_238_782_600_437_751_591, 0.65, 0.85),
    ] {
        let scene =
            IndoorManifest::generate_with_humans(seed, layout, density, 0, population).unwrap();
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
        if let Some(pads) = Pads::new(&scene, h) {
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

/// The chair blocked the first gesture. Its replacement planted the
/// elbow and lifted a rotated thumb 31 mm inside the wearer's shirt.
/// The final accepted clip, including articulated fingers, is the test.
#[test]
fn a_compact_response_still_moves_and_keeps_the_thumb_outside_the_shirt() {
    let mut scene =
        IndoorManifest::generate_with_humans(93003, IndoorLayout::Conference, 0.65, 0, 0.85)
            .unwrap();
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
