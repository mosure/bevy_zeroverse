use super::*;
use crate::scene::procedural_indoor::{layout::floor::detail_clear, objects::audit::fixture};

#[test]
fn drawn_feet_keep_metric_leg_lengths_and_respect_installed_chair_frames() {
    use super::super::{layout::GENERATOR_VERSION, objects::chairs};
    let mut fits = 0;
    let mut blocked = 0;
    for seed in 0..96 {
        let mut chair = fixture(ObjectKind::Chair, seed);
        chair.variant = (seed % 5) as u32;
        let table = fixture(ObjectKind::Table, seed);
        let mut h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedWorking,
            Some(0),
            false,
        );
        assert!(drawn_feet_at_worktop(&h, &table, GENERATOR_VERSION).is_none());
        h.pose_program.as_mut().unwrap().chair_seat_height_m =
            chairs::installed_seat_height(&chair, GENERATOR_VERSION);
        let h = drawn_feet_at_worktop(&h, &table, GENERATOR_VERSION).unwrap();
        let mut pose = h.pose_program.clone().unwrap();
        let setback = pose.seated_ankle_setback_m.take().unwrap();
        let neutral = pose.solve(h.stature, h.build, h.shoulder_width, true);
        let [thigh, shin] = pose.limb_proportions.leg_lengths(h.stature / 1.75);
        for hip in [13, 17] {
            let [root, knee, ankle] = [h.joints[hip], h.joints[hip + 1], h.joints[hip + 2]];
            assert!((root.distance(knee) - thigh).abs() < 1e-5);
            assert!((knee.distance(ankle) - shin).abs() < 1e-5);
            assert!((ankle - neutral[hip + 2] - Vec3::Z * setback).length() < 1e-5);
            assert!((ankle.y - 0.105).abs() < 1e-5);
        }
        if drawn_feet_clear_chair(&h, &chair, GENERATOR_VERSION) {
            if fits < 4 {
                let mesh = build_human(&h);
                let sole = &mesh.parts[&HumanSurface::Sole];
                assert!(
                    sole.positions
                        .iter()
                        .map(|p| p[1])
                        .fold(f32::INFINITY, f32::min)
                        .abs()
                        < 0.003
                );
            }
            fits += 1;
        } else {
            blocked += 1;
        }
    }
    println!("drawn feet in 96 chair fixtures: {fits} clear, {blocked} blocked by chair frame");
    assert!(fits > 0 && blocked > 0);
}

#[test]
fn seated_clearance_encloses_rendered_soles_on_floors_and_footrests() {
    use super::super::objects::chairs::stool;
    for seed in 0..24 {
        let mut h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedWorking,
            Some(0),
            false,
        );
        if seed % 2 == 1 {
            let mut chair = fixture(ObjectKind::Chair, seed);
            chair.variant = 6;
            chair.size = Vec3::new(0.61, 0.76, 0.59);
            let pose = h.pose_program.as_mut().unwrap();
            pose.stool_support = Some(stool::parameters(&chair).support(&chair));
            h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
            assert!(h.foot_support_height() > 0.);
        }
        let soles = footwear::seated_soles(&h);
        let mesh = build_human(&h);
        let vertices = &mesh.parts[&HumanSurface::Sole].positions;
        assert!(!vertices.is_empty());
        for &vertex in vertices {
            let p = Vec3::from_array(vertex);
            assert!(
                soles.iter().any(|&(a, b, r)| {
                    let ab = b - a;
                    let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0., 1.);
                    p.distance_squared(a + t * ab) <= r * r
                }),
                "seed {seed}: sole vertex {p} escapes table clearance"
            );
        }
    }
}

#[test]
fn people_respect_the_same_wall_service_gap_as_fixture_admission() {
    let mut scene = IndoorManifest::generate_with_humans(
        87,
        super::super::layout::IndoorLayout::Mixed,
        0.75,
        0,
        0.,
    )
    .unwrap();
    scene.room_size = Vec3::new(10., 4., 10.);
    scene.envelope = None;
    scene.program = None;
    scene.ceiling_installation = None;
    scene.objects.clear();
    scene.rug_supports.clear();
    let person = sample_person(
        42,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingPresenting,
        None,
        false,
    );
    assert!(placement_clear(&scene, &person));
    let (lo, hi) = person.bounds();
    let mut speaker = fixture(ObjectKind::Speaker, 73);
    speaker.size = Vec3::new(0.2, 0.2, 0.06);
    speaker.yaw = 0.;
    speaker.solid = false;
    speaker.support = None;
    speaker.position = Vec3::new(
        hi.x + speaker.size.x * 0.5 + 0.020,
        (lo.y + hi.y) * 0.5,
        (lo.z + hi.z) * 0.5,
    );
    scene.objects.push(speaker);
    assert!(
        !placement_clear(&scene, &person),
        "20 mm must not bypass the 25 mm service reservation"
    );
    scene.objects[0].position.x += 0.010;
    assert!(
        placement_clear(&scene, &person),
        "30 mm clears the service reservation"
    );
    for kind in [ObjectKind::VideoBar, ObjectKind::ConferenceCamera] {
        scene.objects[0].kind = kind;
        assert!(!placement_clear(&scene, &person), "{kind:?} needs 35 mm");
    }
    for kind in [
        ObjectKind::WirelessAccessPoint,
        ObjectKind::CeilingMicrophoneArray,
    ] {
        let device = &mut scene.objects[0];
        device.kind = kind;
        device.position = (lo + hi).with_y(0.) * 0.5 + Vec3::Y * (hi.y + 0.50);
        assert!(
            !placement_clear(&scene, &person),
            "{kind:?} needs air below the case"
        );
        scene.objects[0].position.y += 0.035;
        assert!(placement_clear(&scene, &person));
    }
}

#[test]
fn a_late_conversation_turn_keeps_the_thermostat_accessible() {
    use super::super::{layout::IndoorLayout, validation::validate_layout};
    let scene =
        IndoorManifest::generate_with_humans(740_299, IndoorLayout::Mixed, 0.90, 0, 0.85).unwrap();
    let control = scene
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Thermostat)
        .unwrap();
    assert!(!scene.humans.is_empty());
    assert!(scene
        .humans
        .iter()
        .all(|h| scene.clears_thermostat_access(control, h.bounds())));
    validate_layout(&scene).unwrap();
}

#[test]
fn raised_gesture_does_not_project_a_collision_onto_floor_detail() {
    // Explicit support/pose fixture: the test must not depend on a particular
    // generated room continuing to contain a rug and a standing person.
    let mut scene = IndoorManifest::generate_with_humans(
        87,
        super::super::layout::IndoorLayout::Mixed,
        0.75,
        0,
        0.,
    )
    .unwrap();
    scene.room_size = Vec3::new(10., 4., 10.);
    scene.envelope = None;
    scene.program = None;
    scene.ceiling_installation = None;
    scene.objects.clear();
    scene.rug_supports.clear();
    let mut person = sample_person(
        42,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingPresenting,
        None,
        false,
    );
    let pose = person.pose_program.as_mut().unwrap();
    pose.lean = Vec2::ZERO;
    pose.torso_twist = 0.;
    pose.arm_elevation = [0., 0.];
    pose.arm_sweep = [std::f32::consts::FRAC_PI_2; 2];
    pose.arm_reach = [0.9; 2];
    person.joints = pose.solve(person.stature, person.build, person.shoulder_width, false);
    update_bounds(&mut person);
    let mut mat = fixture(ObjectKind::Rug, 42);
    mat.solid = false;
    mat.size = Vec3::new(0.08, 0.03, 0.08);
    mat.position = person.joints[7].with_y(0.);
    let mut at_foot = mat.clone();
    at_foot.position = person.joints[16].with_y(0.);
    let (lo, hi) = mat.bounds();
    let (a, b) = person.bounds();
    assert!(
        lo.cmplt(b).all() && hi.cmpgt(a).all(),
        "fixture must overlap the whole-body AABB"
    );
    scene.humans = vec![person];
    assert!(
        detail_clear(&scene, &mat),
        "raised arm leaves the floor clear"
    );
    assert!(
        !detail_clear(&scene, &at_foot),
        "actual foot contact must remain blocked"
    );
    scene.humans.clear();
    assert!(
        detail_clear(&scene, &at_foot),
        "only the foot blocks the floor fixture"
    );
}
