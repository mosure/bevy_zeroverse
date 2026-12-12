use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native optical attachments, including software Vulkan"]
fn tabletop_and_floor_fans_match_calibrated_depth_from_two_sides() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, id, gallery) in [
        (443000, IndoorLayout::Lounge, 29, "ZV_PALM_TABLE"),
        (443006, IndoorLayout::Conference, 9, "ZV_PALM_FLOOR"),
    ] {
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
        let o = room.objects.iter().find(|o| o.id == id).unwrap();
        assert!(o.kind == ObjectKind::Plant && o.variant % SPECIES == 15);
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

        let mesh = build_manifest_object(&room, o);
        let tf = o.transform();
        let triangles = mesh
            .parts
            .values()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().map(|ids| {
                    ids.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize])))
                })
            })
            .collect::<Vec<_>>();
        for (i, view) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(
                view,
                &triangles,
                SemanticLabel::Plant.color().to_linear().to_f32_array(),
            );
            assert!(
                errors.len() > 100,
                "seed {seed} view {i} has {} interior hits",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "{seed} view {i}: {} interior hits, p95 depth error {p95:.6} m",
                errors.len()
            );
            assert!(p95 < 0.002 * o.size.max_element() + 0.0003);
        }
    }
}
