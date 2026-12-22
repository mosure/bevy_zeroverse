//! Locate the original wearer even when an installation changes the object
//! count. Manifest IDs follow the last object and are local to one room.
use super::IndoorHuman;
use crate::scene::procedural_indoor::layout::IndoorManifest;

impl IndoorManifest {
    pub(super) fn wearer_index(&self, seed: u64) -> usize {
        self.humans
            .iter()
            .position(|h| h.seed == seed)
            .unwrap_or_else(|| panic!("room {} is missing wearer {seed}", self.seed))
    }

    pub(super) fn wearer(&self, seed: u64) -> &IndoorHuman {
        &self.humans[self.wearer_index(seed)]
    }
}

/// Name, room seed, wearer seed and hair style. Exercise the same exact
/// chair fits in the contact tests and the optional camera captures.
pub(super) const BACKRESTS: [(&str, u64, u64, u8); 5] = [
    ("default", 93024, 4_742_913_179_242_558_952, 10),
    ("arm", 93001, 3_221_895_657_188_412_785, 12),
    ("elbow", 93006, 17_767_368_078_101_566_181, 14),
    ("low", 93002, 13_447_748_993_786_387_814, 10),
    ("high", 93010, 15_427_975_080_255_625_928, 9),
];

// A new desk layout or an extra laptop can replace the population of a
// whole room. Retain the tight stations and pose inputs from generator
// 503, before the sleeve and backrest solver. Never store solved joints,
// garment geometry, motion keys, overlap measurements or fit decisions.
pub(super) fn fitted_seat(seed: u64, person: u64) -> IndoorManifest {
    fitted_seat_at(
        seed,
        person,
        crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
    )
}

pub(super) fn fitted_seat_at(seed: u64, person: u64, version: u32) -> IndoorManifest {
    use super::{
        contact::WorktopContact, poses::PanPosture, sample_person, settle_task_poses,
        update_bounds, HumanPoseKind,
    };
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, IndoorObject, ObjectKind, PlacementStructure},
        objects::chairs,
    };
    #[derive(serde::Deserialize)]
    struct Example {
        room: u64,
        layout: IndoorLayout,
        density: f32,
        station: Vec<IndoorObject>,
        occupants: Vec<Occupant>,
    }
    #[derive(serde::Deserialize)]
    struct Occupant {
        wearer: u64,
        pose: HumanPoseKind,
        gaze: f32,
        pan_posture: Option<PanPosture>,
        lean: bevy::prelude::Vec2,
        torso_twist: f32,
        weight_shift: f32,
        stance: f32,
        stride: f32,
        arm_reach: [f32; 2],
        arm_elevation: [f32; 2],
        arm_sweep: [f32; 2],
        targets: Option<[bevy::prelude::Vec3; 2]>,
        seat: usize,
    }
    let examples: Vec<Example> =
        serde_json::from_str(include_str!("fixtures/chair_fit.json")).unwrap();
    let case = examples
        .into_iter()
        .find(|s| s.room == seed && s.occupants[0].wearer == person)
        .expect("registered seating fixture");
    let mut scene =
        IndoorManifest::generate_with_humans(seed, case.layout, case.density, 0, 0.).unwrap();
    scene.generator_version = version;
    scene.objects = case.station;
    // All recorded stations stood on the floor. A rug in a newer
    // furnishing can otherwise leave a support plane without its mesh.
    scene.rug_supports.clear();
    // The second sitter at the conference table limits the speaker's
    // reach. Keep both in the same fitting and swept-arm tests.
    for case in case.occupants {
        let chair = &scene.objects[case.seat];
        assert_eq!(chair.kind, ObjectKind::Chair);
        let mut h = sample_person(
            case.wearer,
            scene.objects.len() + scene.humans.len(),
            chair.position,
            chair.yaw,
            case.pose,
            Some(chair.id),
            chair.neighbor,
        );
        h.head_yaw = case.gaze;
        let pose = h.pose_program.as_mut().unwrap();
        pose.chair_seat_height_m = chairs::installed_seat_height(chair, scene.generator_version);
        pose.pan_posture = case.pan_posture;
        pose.lean = case.lean;
        pose.torso_twist = case.torso_twist;
        pose.weight_shift = case.weight_shift;
        pose.stance = case.stance;
        pose.stride = case.stride;
        pose.arm_reach = case.arm_reach;
        pose.arm_elevation = case.arm_elevation;
        pose.arm_sweep = case.arm_sweep;
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        if let Some(targets) = case.targets {
            let mut w = WorktopContact::new(&h, &scene.objects[chair.interaction_target.unwrap()]);
            // Reconstruct the pre-fit work contact from the two local
            // support targets. The elbow and fingers still solve on the body.
            let lengths = h.arm_lengths();
            for (arm, target) in targets.into_iter().enumerate() {
                w.arm(&mut h.joints, arm, target, h.stature / 1.75, lengths);
            }
            w.palms = [true; 2];
            h.worktop_contact = Some(w);
        }
        update_bounds(&mut h);
        scene.humans.push(h);
    }
    settle_task_poses(&mut scene, &PlacementStructure::new());
    scene
}
