use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native guest and detail views of a fitted stair hall"]
fn calibrated_stair_views_keep_flush_finishes_on_the_floor_plane() {
    let _guard = SAMPLER.lock().unwrap();
    let form = std::env::var("STAIR_EDGE").unwrap_or_else(|_| "metal".into());
    let seed = (0..512)
        .find(|&s| {
            let m = flight(s, VERSION);
            let c = m.construction.unwrap();
            let e = c.tread_edge.unwrap();
            match form.as_str() {
                "metal" => e.kind == StepNosing::MetalWithInsert,
                "timber" => e.kind == StepNosing::Timber,
                "ends" => e.flight_ends_only && c.landing.is_some(),
                "bare" => e.kind == StepNosing::Integral,
                _ => panic!("unknown stair finish"),
            }
        })
        .unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::StairHall,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 2,
        width: 640.,
        height: 400.,
        playback_steps: 1,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let m = scene.envelope.as_ref().unwrap().mezzanine.as_ref().unwrap();
    let c = m.construction.as_ref().unwrap();
    let edge = c.tread_edge.unwrap();
    let k = 2 * m.stair_axis;
    let up = Vec3::AXES[k] * if m.ascending_positive() { 1. } else { -1. };
    let side = Vec3::AXES[2 - k];
    let nose = |i: u32| {
        let (lo, hi) = m.treads().nth(i as usize).unwrap();
        let mut front = (lo + hi) * 0.5;
        front[k] = if m.ascending_positive() { lo[k] } else { hi[k] };
        front.with_y(hi.y)
    };
    let detail = if edge.flight_ends_only {
        c.landing.as_ref().map_or(0, |l| l.after_riser - 1)
    } else {
        4
    };
    let stock_mid = if c.nosing_depth > 0. {
        edge.setback_m + c.nosing_depth * 0.5
    } else {
        0.035
    };
    let target = nose(detail) + up * stock_mid;
    let wide = nose(0).with_y(1.58) - up * 2.10 + side * 0.23;
    let eye = target - up * 0.66 + side * 0.23 + Vec3::Y * 0.64;
    aim(
        &mut app,
        &[(wide, nose(5) + Vec3::Y * 0.27), (eye, target + up * 0.07)],
        59.,
    );
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], "STAIR_VIEWS");
    let mut worst = 0.0f32;
    let mut contrast = 0.0f32;
    for (i, view) in sample.views.iter().enumerate() {
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let viewing = world.inverse();
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let normal = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let color = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let reference = nose(if i == 0 { 2 } else { detail });
        let mut samples = 0;
        for across in [-0.18, -0.08, 0.0, 0.09, 0.17] {
            let mut rgb = [Vec3::ZERO; 2];
            for (j, run) in [if i == 0 { 0.105 } else { stock_mid }, 0.155]
                .into_iter()
                .enumerate()
            {
                let p = reference + up * run + side * across;
                let pixel = k.project(viewing.transform_point3(p).to_array()).unwrap();
                assert!(k.in_image(pixel));
                let [x, y] = pixel.map(|v| v.floor() as usize);
                let index = y * k.image_size[0] as usize + x;
                assert_eq!(
                    sem[index],
                    SemanticLabel::Floor.color().to_linear().to_f32_array()
                );
                let hit = world.transform_point3(Vec3::from_array(
                    k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[index][0])
                        .unwrap(),
                ));
                worst = worst.max((p.y - hit.y).abs());
                let n = Vec3::from_slice(&normal[index]) * 2. - Vec3::ONE;
                assert!(n.dot(viewing.transform_vector3(Vec3::Y)) > 0.996);
                rgb[j] = Vec3::from_slice(&color[index]);
                assert!(rgb[j].is_finite());
            }
            if i == 1 {
                contrast += rgb[0].distance(rgb[1]);
            }
            samples += 1;
        }
        assert_eq!(samples, 5);
    }
    contrast /= 5.;
    eprintln!("StairHall {seed} {form}, substrate {:?}, edge {:?}, close RGB difference {contrast:.5}, max tread height error {worst:.7} m",c.tread_surface,edge);
    assert!(worst < 0.001 && (edge.kind == StepNosing::Integral || contrast > 0.003));
}
