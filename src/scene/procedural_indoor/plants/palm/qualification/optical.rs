use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            plants::tests::optical::{installed, verify},
        },
        ZeroverseSceneType,
    },
};

// Select a plant by its actual installation. A room-local object index
// can become a different product after an unrelated furnishing change.
const CASES: [(u64, IndoorLayout, Option<ObjectKind>, &str); 2] = [
    (
        443040,
        IndoorLayout::Lounge,
        Some(ObjectKind::SideTable),
        "ZV_PALM_TABLE",
    ),
    (443006, IndoorLayout::Conference, None, "ZV_PALM_FLOOR"),
];

#[test]
fn fan_closeups_cover_a_supported_palm_and_a_floor_specimen() {
    for (seed, layout, support, _) in CASES {
        let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.15).unwrap();
        let o = installed(&room, 15, support);
        assert_eq!(o.size.y < 0.5, support.is_some());
    }
}

#[test]
#[ignore = "native optical attachments, including software Vulkan"]
fn tabletop_and_floor_fans_match_calibrated_depth_from_two_sides() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, support, gallery) in CASES {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app, room) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: layout,
            indoor_seed: Some(seed),
            indoor_density: 0.65,
            indoor_human_density: 0.15,
            indoor_camera: Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2,
            width: 512., height: 400.,
            playback_steps: 1, render_modes: modes.clone(), z_depth: true, depth_format: DepthFormat::Linear,
            initialize_scene: false, rotation_augmentation: false, headless: true, editor: false, gizmos: false, keybinds: false, image_copiers: true,
            ..default()
        });
        let o = installed(&room, 15, support);
        let target = o.position + Vec3::Y * (o.size.y * 0.56);
        let into_room = Vec3::new(-o.position.x, 0., -o.position.z).normalize();
        let shots = [(0.30, 0.42), (-0.52, 0.72)].map(|(yaw, elevation)| {
            let offset = Quat::from_rotation_y(yaw) * into_room + Vec3::Y * elevation;
            (
                target + offset.normalize() * o.size.max_element() * 1.37,
                target,
            )
        });
        aim(&mut app, &shots, 46.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);

        verify(
            &room,
            o,
            &sample.views,
            0.002 * o.size.max_element() + 0.0003,
        );
    }
}
