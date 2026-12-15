use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{layout::IndoorLayout, motion::MotionKind},
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires a native graphics adapter, including software Vulkan"]
fn default_furniture_motion_is_visible_in_stationary_training_views() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
    ];
    let cameras = 3;
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Conference,
        indoor_seed: Some(84001),
        indoor_density: 0.65,
        indoor_human_density: 0.3,
        indoor_motion: Some("{}".into()),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: cameras,
        width: 256.,
        height: 256.,
        playback_steps: 4,
        render_modes: modes.clone(),
        ..default()
    });
    let report = scene.indoor_motion.as_ref().unwrap();
    let moving_chairs: Vec<_> = report
        .mechanisms
        .iter()
        .filter(|m| {
            m.kind == MotionKind::Chair && m.rejection.is_none() && m.translation_m.length() > 0.4
        })
        .collect();
    assert!(
        moving_chairs.len() >= 2,
        "fewer than two chairs travelled over 40 cm"
    );
    // Frame one admitted stroke from the aisle. The other two views retain
    // the generated rig, so both the close-up and ordinary training views run.
    let movement = moving_chairs
        .iter()
        .max_by(|a, b| {
            a.translation_m
                .length_squared()
                .total_cmp(&b.translation_m.length_squared())
        })
        .unwrap();
    let seat = &scene.objects[movement.object_id.unwrap()];
    let travel = movement.translation_m;
    let target = seat.position + travel * 0.5 + Vec3::Y * seat.size.y * 0.5;
    let eye = seat.position + travel + Vec3::Y * 1.95 + Vec3::Y.cross(travel.normalize()) * 0.65;
    aim(&mut app, &[(eye, target)], 62.);
    let sample = capture(&mut app, vec![0.5, 1., 0.], modes);
    assert_eq!(sample.views.len(), 4 * cameras);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion.as_ref(),
        Some(report)
    );
    let chair = SemanticLabel::Chair.color().to_linear().to_f32_array();
    let mut moving_pixels = vec![];
    for camera in 0..cameras {
        let first = &sample.views[camera];
        let mid = &sample.views[cameras + camera];
        let last = &sample.views[2 * cameras + camera];
        let rewind = &sample.views[3 * cameras + camera];
        for view in [mid, last, rewind] {
            assert_eq!(first.world_from_view, view.world_from_view);
        }
        assert!(
            first.semantic == rewind.semantic,
            "semantic rewind in view {camera}"
        );
        assert!(first.depth == rewind.depth, "depth rewind in view {camera}");
        let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&first.semantic);
        let flow = bytemuck::cast_slice::<u8, [f32; 4]>(&first.optical_flow);
        let count = labels
            .iter()
            .zip(flow)
            .filter(|(label, v)| **label == chair && v[2] == 1. && v[0].hypot(v[1]) > 2.)
            .count();
        if count > 32 {
            assert!(first.color != last.color);
            assert!(first.depth != last.depth);
        }
        moving_pixels.push(count);
    }
    eprintln!(
        "{} travelling chairs, moving chair pixels per fixed view {moving_pixels:?}",
        moving_chairs.len()
    );
    assert!(moving_pixels[0] > 32 && moving_pixels[1..].iter().any(|&n| n > 32));
    save_color_gallery(
        &sample,
        cameras,
        &[0, 1, 2],
        "ZEROVERSE_MOVING_CHAIRS_GALLERY",
    );
}
