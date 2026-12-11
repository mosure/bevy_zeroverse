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
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native calibrated optical attachments, including software Vulkan"]
fn installed_clouds_baffles_and_timber_match_calibrated_views() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, system, id, gallery) in [
        (
            445027,
            IndoorLayout::Gallery,
            CeilingSystem::AcousticCloud,
            2,
            "ZV_CLOUD_VIEWS",
        ),
        (
            445006,
            IndoorLayout::Lounge,
            CeilingSystem::Baffles,
            5,
            "ZV_BAFFLE_VIEWS",
        ),
        (
            445001,
            IndoorLayout::Conference,
            CeilingSystem::TimberSlats,
            0,
            "ZV_SLAT_VIEWS",
        ),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app,room)=load(BevyZeroverseConfig{
            scene_type:ZeroverseSceneType::ProceduralIndoor,indoor_layout:layout,indoor_seed:Some(seed),
            indoor_density:0.65,indoor_human_density:0.15,
            indoor_camera:Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance:Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras:2,width:384.,height:320.,playback_steps:1,render_modes:modes.clone(),z_depth:true,
            depth_format:DepthFormat::Linear,initialize_scene:false,rotation_augmentation:false,headless:true,
            editor:false,gizmos:false,keybinds:false,image_copiers:true,..default()
        });
        let m = &room.ceiling_installation.as_ref().unwrap().modules[id];
        assert_eq!(m.system, system);
        let run = if m.size.x >= m.size.z {
            Vec3::X
        } else {
            Vec3::Z
        };
        let cross = run.cross(Vec3::Y);
        let span = m.size.x.max(m.size.z);
        let target = m.center;
        let shots = [
            (
                target + span * (0.12 * run + 0.17 * cross - 1.12 * Vec3::Y),
                target,
            ),
            (
                target + span * (0.48 * run - 0.45 * cross - 0.89 * Vec3::Y),
                target,
            ),
        ];
        aim(&mut app, &shots, 58.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let triangles = m
            .geometry(&room)
            .parts
            .into_values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|tri| tri.map(|i| Vec3::from(g.positions[i as usize])))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for (view, frame) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(
                frame,
                &triangles,
                SemanticLabel::Ceiling.color().to_linear().to_f32_array(),
            );
            assert!(
                errors.len() > 100,
                "seed {seed}, view {view}, {} module hits",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "seed {seed}, view {view}, {} ceiling hits, p95 {p95:.7} m",
                errors.len()
            );
            assert!(p95 < 0.0015, "seed {seed}, view {view}, p95 {p95}");
        }
    }
}
