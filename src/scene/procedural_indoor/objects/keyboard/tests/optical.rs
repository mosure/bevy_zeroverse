use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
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
#[ignore = "native calibrated optical attachments, including software Vulkan"]
fn installed_keysets_match_depth_and_semantics_from_two_operator_views() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, id, kind, gallery) in [
        (
            444002,
            IndoorLayout::Mixed,
            40,
            ObjectKind::Keyboard,
            "ZV_KEYBOARD_GALLERY",
        ),
        (
            444000,
            IndoorLayout::OpenOffice,
            19,
            ObjectKind::Laptop,
            "ZV_LAPTOP_GALLERY",
        ),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app,room)=load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor, indoor_layout:layout, indoor_seed:Some(seed),
            indoor_density:0.65,indoor_human_density:0.15,
            indoor_camera:Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance:Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras:2,width:448.,height:320.,playback_steps:1,render_modes:modes.clone(),z_depth:true,
            depth_format:DepthFormat::Linear,initialize_scene:false,rotation_augmentation:false,headless:true,
            editor:false,gizmos:false,keybinds:false,image_copiers:true,..default()
        });
        let o = room.objects.iter().find(|o| o.id == id).unwrap();
        assert_eq!(o.kind, kind);
        let mesh = build_manifest_object(&room, o);
        let keys = &mesh.parts[&(Surface::Plastic, keycaps::label(o).to_string())];
        let tf = o.transform();
        let center = keys
            .positions
            .iter()
            .fold(Vec3::ZERO, |sum, p| sum + Vec3::from(*p))
            / keys.positions.len() as f32;
        let target = tf.transform_point(center);
        let shots = [Vec3::new(-0.17, 0.82, 0.64), Vec3::new(0.48, 0.41, 0.75)].map(|d| {
            (
                target + tf.rotation * d.normalize() * o.size.x * 1.04,
                target,
            )
        });
        aim(&mut app, &shots, 45.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let tris = keys
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|ids| ids.map(|i| tf.transform_point(Vec3::from(keys.positions[i as usize]))))
            .collect::<Vec<_>>();
        let label = if kind == ObjectKind::Keyboard {
            SemanticLabel::Keyboard
        } else {
            SemanticLabel::Laptop
        };
        for (view, frame) in sample.views.iter().enumerate() {
            let errors =
                labeled_depth_errors(frame, &tris, label.color().to_linear().to_f32_array());
            assert!(
                errors.len() > 250,
                "{seed} view {view}: {} keycap hits",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "{seed} view {view}: {} keycap hits, p95 {p95:.7} m",
                errors.len()
            );
            assert!(p95 < 0.0008, "{seed} view {view}: p95 {p95}");
        }
    }
}
