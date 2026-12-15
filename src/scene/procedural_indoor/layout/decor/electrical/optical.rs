use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            envelope::ray_triangle,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            objects,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless outlet captures including case lips, bores and recessed contacts"]
fn installed_socket_pixels_match_the_archived_mesh_from_both_sides() {
    let _lock = SAMPLER.lock().unwrap();
    for (seed, layout, standard, gallery) in [
        (450013, IndoorLayout::Mixed, 2, "ZV_OUTLET_LOW"),
        (450050, IndoorLayout::Mixed, 0, "ZV_OUTLET_FLAT"),
        (450218, IndoorLayout::Kitchen, 1, "ZV_OUTLET_WELL"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app, scene) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: layout,
            indoor_seed: Some(seed),
            indoor_density: 0.65,
            indoor_human_density: 0.2,
            indoor_camera: Some(r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2,
            width: 480.,
            height: 320.,
            ssaa_factor: 1,
            render_modes: modes.clone(),
            playback_steps: 1,
            z_depth: true,
            depth_format: DepthFormat::Linear,
            initialize_scene: false,
            rotation_augmentation: false,
            headless: true,
            editor: false,
            gizmos: false,
            keybinds: false,
            image_copiers: true,
            ..default()
        });
        assert_eq!(electrical_parameters(&scene).standard, standard);
        let plate = scene
            .objects
            .iter()
            .find(|o| {
                o.kind == ObjectKind::WallOutlet
                    && if scene.layout == IndoorLayout::Kitchen {
                        o.position.y - scene.floor_height(o.position.xz()) > 0.7
                    } else {
                        o.size.x > 0.19
                    }
            })
            .unwrap();
        let frame = plate.transform();
        let target = frame.transform_point(Vec3::Y * plate.size.y * 0.5);
        let shots =
            [-0.19, 0.16].map(|x| (target + frame.rotation * Vec3::new(x, 0.095, 0.38), target));
        aim(&mut app, &shots, 47.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);

        let mesh = objects::build_manifest_object(&scene, plate);
        let triangles: Vec<_> =
            mesh.parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(|t| {
                        t.map(|i| frame.transform_point(Vec3::from(g.positions[i as usize])))
                    })
                })
                .collect();
        let label = SemanticLabel::WallOutlet.color().to_linear().to_f32_array();
        for view in &sample.views {
            let cal = view.calibration.as_ref().unwrap();
            let [w, h] = cal.image_size.map(|n| n as usize);
            let world = Mat4::from_cols_array_2d(&view.world_from_view);
            let origin = world.w_axis.truncate();
            let rgb = bytemuck::cast_slice::<_, [f32; 4]>(&view.color);
            let depth = bytemuck::cast_slice::<_, [f32; 4]>(&view.depth);
            let sem = bytemuck::cast_slice::<_, [f32; 4]>(&view.semantic);
            let (mut hit, mut labeled, mut matched) = (0, 0, 0);
            for y in (0..h).step_by(3) {
                for x in (0..w).step_by(3) {
                    let i = w * y + x;
                    let pixel = [x as f32 + 0.5, y as f32 + 0.5];
                    let dir = world
                        .transform_vector3(cal.unproject(pixel, 1.).unwrap().into())
                        .normalize();
                    let normal = frame.rotation * Vec3::Z;
                    let t = (target - origin).dot(normal) / dir.dot(normal);
                    let p = frame.rotation.inverse() * (origin + dir * t - target);
                    if p.xy()
                        .abs()
                        .cmpgt(plate.size.xy() * 0.5 + Vec2::splat(0.04))
                        .any()
                    {
                        continue;
                    }
                    assert!(rgb[i].iter().all(|v| v.is_finite()));
                    labeled += usize::from(sem[i] == label);
                    if let Some(distance) = triangles
                        .iter()
                        .filter_map(|&tri| ray_triangle(origin, dir, tri))
                        .min_by(f32::total_cmp)
                    {
                        hit += 1;
                        let read =
                            Vec3::from_array(cal.unproject(pixel, depth[i][0]).unwrap()).length();
                        matched += usize::from(sem[i] == label && (read - distance).abs() < 0.001);
                    }
                }
            }
            eprintln!("seed={seed} hits={hit} labeled={labeled} matched={matched}");
            assert!(hit > 200 && matched as f32 >= 0.98 * hit.max(labeled) as f32);
        }
    }
}
