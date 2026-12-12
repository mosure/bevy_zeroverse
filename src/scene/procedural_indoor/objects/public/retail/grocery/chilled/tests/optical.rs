use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

fn stack(room: &IndoorManifest) -> Option<(&IndoorObject, ChilledPackage, Vec3)> {
    room.objects.iter().find_map(|o| {
        let stock = refrigerated_stock(o, VERSION)?;
        let p = stock
            .packages
            .iter()
            .filter(|p| p.tier == 1)
            .min_by(|a, b| a.base_m.x.abs().total_cmp(&b.base_m.x.abs()))?;
        Some((o, *p, stock.package_sizes_m[p.product]))
    })
}

#[test]
#[ignore = "native RGB, semantic and depth capture from a furnished grocery aisle"]
fn installed_chilled_stock_is_visible_in_color_depth_and_semantic_views() {
    let _guard = SAMPLER.lock().unwrap();
    let first = std::env::var("COLD_START_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(56100u64);
    let seed = (first..first + 64)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, IndoorLayout::GroceryStore, 0.65, 0, 0.)
                .is_ok_and(|room| stack(&room).is_some())
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::GroceryStore,
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_seed: Some(seed),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        width: 480.,
        height: 320.,
        playback_steps: 1,
        rotation_augmentation: false,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    let (o, p, size) = stack(&room).unwrap();
    let tf = o.transform();
    let target = p.base_m + Vec3::Y * size.y * 0.50;
    let wide = Vec3::new(0., o.size.y * 0.54, 0.);
    let shots = [
        (
            Vec3::new(0.15, o.size.y * 0.55 + 0.10, o.size.z * 0.5 + 1.05),
            wide,
        ),
        (target + Vec3::new(0.04, 0.055, 0.54), target),
    ]
    .map(|(eye, at)| (tf.transform_point(eye), tf.transform_point(at)));
    aim(&mut app, &shots, 63.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "COLD_CAPTURE");
    for (idx, v) in sample.views.iter().enumerate() {
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&v.depth);
        let labels = [SemanticLabel::Food, SemanticLabel::DrinkContainer]
            .map(|l| l.color().to_linear().to_f32_array());
        let mut count = 0;
        let mut peak = 0.0_f32;
        for (i, _) in sem.iter().enumerate().filter(|(_, p)| labels.contains(*p)) {
            assert!(
                depth[i][0].is_finite()
                    && depth[i][0] > 0.
                    && rgb[i][..3].iter().all(|v| v.is_finite())
            );
            peak = peak.max(rgb[i][0]);
            count += 1;
        }
        assert!(
            count > 600 && peak > 0.01,
            "view {idx}, product pixels={count} peak={peak}"
        );
        if idx == 1 {
            let k = v.calibration.as_ref().unwrap();
            let world = Mat4::from_cols_array_2d(&v.world_from_view);
            let expected = tf.transform_point(target);
            let uv = k
                .project(world.inverse().transform_point3(expected).to_array())
                .unwrap();
            let [x, y] = uv.map(|n| n.floor() as usize);
            let i = y * k.image_size[0] as usize + x;
            assert_eq!(sem[i], labels[0]);
            let hit = world.transform_point3(Vec3::from_array(
                k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                    .unwrap(),
            ));
            let local = tf.rotation.inverse() * (hit - expected);
            assert!(
                local.xz().length() <= size.x * 0.505 && local.y.abs() <= size.y * 0.51,
                "hit outside selected tub: {local:?}"
            );
        }
        eprintln!("grocery seed={seed} case={} shelf={} form=tub tier={} view={idx} visible_product_pixels={count}",o.id,p.shelf,p.tier);
    }
}
