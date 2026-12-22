//! Keep the tabletop replay tied to a fitted hand and a visible gesture.
//! Check the default fixture on CPU so changes to the room sampler can't
//! silently remove the actor from an otherwise ignored optical test.
use super::*;
use crate::scene::procedural_indoor::humans::body::build_for_scene;

pub(super) const SEED: u64 = 5;

pub(super) fn participant(scene: &IndoorManifest) -> (&SupportedActivity, &IndoorHuman) {
    scene
        .supported_activities
        .iter()
        .find_map(|a| {
            a.seated_phrases.as_ref()?;
            let h = scene.humans.iter().find(|h| h.id == a.actor_id)?;
            let [left, right] = h.worktop_contact.as_ref()?.palms;
            let SupportedAction::Seated { hands } = a.action else {
                return None;
            };
            let free = usize::from(left);
            (left != right
                && matches!(
                    hands[free],
                    SeatedHandMotion::Arm | SeatedHandMotion::Forearm
                ))
            .then_some((a, h))
        })
        .unwrap_or_else(|| {
            panic!(
                "room {} needs a seated gesture with one supported hand",
                scene.seed
            )
        })
}

/// Return the planted palm joint. The other wrist must actually move.
pub(super) fn check_arms(h: &IndoorHuman, body: &HumanAssembly, clip: &Clip) -> usize {
    let free = usize::from(h.worktop_contact.as_ref().unwrap().palms[0]);
    let wrist = 7 + 4 * free;
    let palm = 8 + 4 * (1 - free);
    assert!(clip
        .0
        .iter()
        .any(|f| f.joints[wrist].distance(body.local_joints[wrist]) > 0.08));
    for f in &clip.0 {
        for j in [palm - 1, palm] {
            assert!(f.joints[j].distance(body.local_joints[j]) < 1e-5);
        }
    }
    palm
}

/// A joint can have the right coordinates even when its mesh is hidden.
/// Require first-surface person pixels within 5 cm of the exported palm.
pub(super) fn visible_pixels(v: &crate::sample::View, center: Vec3, person: [f32; 4]) -> usize {
    let calibration = v.calibration.as_ref().unwrap();
    let width = calibration.image_size[0] as usize;
    let view_from_world = Mat4::from_cols_array_2d(&v.world_from_view).inverse();
    let hand = view_from_world.transform_point3(center);
    rgba(&v.semantic)
        .iter()
        .zip(rgba(&v.depth))
        .enumerate()
        .filter(|(i, (label, depth))| {
            if **label != person || (depth[0] + hand.z).abs() > 0.05 {
                return false;
            }
            let uv = [(*i % width) as f32 + 0.5, (*i / width) as f32 + 0.5];
            calibration
                .unproject(uv, depth[0])
                .is_some_and(|p| Vec3::from(p).distance_squared(hand) <= 0.05_f32.powi(2))
        })
        .count()
}

#[test]
fn fitted_table_gestures_leave_either_supported_hand_in_place() {
    use crate::scene::{procedural_indoor::preparation::plan_indoor, ZeroverseSceneSettings};

    for (seed, planted) in [(SEED, 12), (2, 8)] {
        let config = seated_config(seed, true, 8);
        let settings = ZeroverseSceneSettings {
            num_cameras: config.num_cameras,
            rotation_augmentation: config.rotation_augmentation,
            scene_type: config.scene_type.clone(),
            ..default()
        };
        let plan = bevy::tasks::block_on(plan_indoor(seed, &config, &settings, default())).unwrap();
        let (activity, h) = participant(plan.manifest());
        let body = build_for_scene(plan.manifest(), h);
        let clip = Clip::new(activity, h, &body);
        assert_eq!(check_arms(h, &body, &clip), planted, "seed {seed}");
    }
}
