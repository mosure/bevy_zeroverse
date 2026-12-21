use super::*;
use crate::{
    human_motion::planning,
    scene::procedural_indoor::validation::{validate_geometry, validate_layout_for_generator},
};

fn hall(version: u32, seed: u64) -> IndoorManifest {
    IndoorManifest::furnished_fixture(version, seed, IndoorLayout::Hallway, 0.65, 1.).unwrap()
}

fn clear(scene: &IndoorManifest, h: &IndoorHuman, distance: f32) -> bool {
    let goal = h.position + Quat::from_rotation_y(h.yaw) * Vec3::NEG_Z * distance;
    segment_clear(
        h.position,
        goal,
        h.stature + 0.015,
        0.27,
        &planning::obstacles(scene, h.id, None),
    )
}

#[test]
fn a_stride_turns_away_from_a_blocked_path_without_moving_the_visitor() {
    for (seed, id) in [(9_248_030, 61), (9_248_045, 36), (9_248_053, 36)] {
        let old = hall(VERSION - 1, seed);
        let before = old.humans.iter().find(|h| h.id == id).unwrap();
        assert_eq!(before.pose, HumanPoseKind::StandingWalking);
        assert!(!clear(&old, before, 0.6));
        let m = hall(VERSION, seed);
        validate_layout_for_generator(&m, VERSION).unwrap();
        validate_geometry(&m).unwrap();
        let h = m.wearer(before.seed);
        assert_eq!(m.humans.len(), old.humans.len());
        assert_eq!(h.position, before.position);
        assert_eq!(h.stature, before.stature);
        assert_eq!(h.pose, before.pose);
        assert!(clear(&m, h, 1.8), "{seed}");
        let repeat = hall(VERSION, seed);
        assert_eq!(repeat.wearer(h.seed), h);
        let program = h.pose_program.as_ref().unwrap();
        assert!(program.push_off_rad.is_some());
        assert_eq!(
            program.solve(h.stature, h.build, h.shoulder_width, false),
            h.joints
        );
    }
}

#[test]
fn hall_traffic_is_selective_and_keeps_a_free_walking_direction() {
    let seed = 9_248_041;
    let before = hall(VERSION - 1, seed);
    let h = before.humans.iter().find(|h| h.id == 82).unwrap();
    assert_eq!(h.pose, HumanPoseKind::StandingPresenting);
    let room = hall(VERSION, seed);
    let passer = room.wearer(h.seed);
    assert_eq!(passer.position, h.position);
    assert_eq!(passer.pose, HumanPoseKind::StandingWalking);
    assert!(clear(&room, passer, 1.8));
    let visitor = hall(VERSION, 9_248_134);
    assert_eq!(
        visitor.humans.iter().find(|h| h.id == 121).unwrap().pose,
        HumanPoseKind::StandingPresenting
    );
    let mut bad = room.clone();
    let id = bad.wearer_index(h.seed);
    bad.humans[id].pose_program.as_mut().unwrap().push_off_rad = Some(1.);
    assert!(super::super::super::validate(&bad).is_err());
}
