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
#[ignore = "native lossless RGB, semantic and metric depth through fitted vents from both rooms"]
fn installed_louver_slots_match_calibrated_pixels_on_both_faces() {
    let _session = SAMPLER.lock().unwrap();
    for (seed, layout, id, gallery) in [
        (441144, IndoorLayout::OpenOffice, 1, "LOUVER_LOW_CAPTURE"),
        (441236, IndoorLayout::OpenOffice, 1, "LOUVER_HIGH_CAPTURE"),
        (441019, IndoorLayout::Hallway, 1, "LOUVER_TALL_CAPTURE"),
        (441092, IndoorLayout::Hallway, 4, "LOUVER_METAL_CAPTURE"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
        let (mut app, scene) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor, indoor_seed: Some(seed), indoor_layout: layout,
            indoor_density: 0.65, indoor_human_density: 0.,
            indoor_camera: Some(r#"{"primary_room":false,"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#.into()),
            headless: true, editor: false, gizmos: false, keybinds: false, initialize_scene: false,
            width: 416., height: 416., num_cameras: 2, playback_steps: 1, image_copiers: true,
            rotation_augmentation: false, z_depth: true, depth_format: DepthFormat::Linear,
            ssaa_factor: 1, render_modes: modes.clone(), ..default()
        });
        let d = scene
            .door_installations()
            .into_iter()
            .find(|d| d.id == id)
            .unwrap();
        let leaf = d.leaves()[0];
        let tf = leaf.transform;
        let fit = Fit::new(&d, leaf, 0, &Joinery::sample(&d.program));
        let hole = fit.opening.unwrap();
        let bank = d.program.louver_stock.unwrap().fit(hole, leaf.size.z);
        let shots = [-1., 1.].map(|side| {
            let aim = hole.center().extend(0.);
            let eye = [1.56, 1.26, 0.96, 0.73]
                .into_iter()
                .map(|distance| {
                    tf.transform_point(aim + Vec3::new(0.12 * side, 0.21, side * distance))
                })
                .find(|&p| scene.camera_clear(p))
                .unwrap();
            (eye, tf.transform_point(aim))
        });
        aim(&mut app, &shots, 57.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let door = SemanticLabel::Door.color().to_linear().to_f32_array();
        for (i, v) in sample.views.iter().enumerate() {
            let k = v.calibration.as_ref().unwrap();
            let [w, h] = k.image_size.map(|x| x as usize);
            let world = Mat4::from_cols_array_2d(&v.world_from_view);
            let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
            let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&v.depth);
            let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
            let eye = tf.rotation.inverse() * (world.w_axis.truncate() - tf.translation);
            let mut opaque = 0;
            let mut gaps = 0;
            let mut foreground = 0;
            let mut edges = 0;
            let mut max_error = 0.0_f32;
            for y in (2..h - 2).step_by(3) {
                for x in (2..w - 2).step_by(3) {
                    let pixel = [x as f32 + 0.5, y as f32 + 0.5];
                    let direction =
                        world.transform_vector3(Vec3::from(k.unproject(pixel, 1.).unwrap()));
                    let ray = tf.rotation.inverse() * direction.normalize();
                    let mid = -eye.z / ray.z;
                    let xy = (eye + ray * mid).truncate();
                    if ((xy - hole.center()).abs() / hole.size()).max_element() > 0.39 {
                        continue;
                    }
                    let idx = y * w + x;
                    assert!(rgb[idx].iter().all(|c| c.is_finite()));
                    let t = k
                        .unproject(pixel, depth[idx][0])
                        .map(|p| Vec3::from(p).length())
                        .unwrap_or(f32::INFINITY);
                    let half_path = leaf.size.z * 0.5 / ray.z.abs();
                    if t < mid - half_path - 0.001 {
                        foreground += 1;
                        continue;
                    }
                    // The pixel at a hard raster edge can quantize to its immediate
                    // neighbor. Compare stable interiors of blades and of slots.
                    if [idx - 1, idx + 1, idx - w, idx + w]
                        .iter()
                        .any(|&j| sem[j] != sem[idx] || (depth[j][0] - depth[idx][0]).abs() > 0.045)
                    {
                        edges += 1;
                        continue;
                    }
                    match bank.sight_hit(eye, ray, leaf.size * 0.5) {
                        Some(hit) => {
                            assert_eq!(sem[idx], door, "{seed}, view {i}, pixel {x},{y}");
                            let error = (t - hit).abs();
                            max_error = max_error.max(error);
                            assert!(
                                error < 0.001,
                                "{seed}/{i} ({x},{y}) solid err={error} t={t} hit={hit}"
                            );
                            opaque += 1;
                        }
                        None => {
                            assert!(
                                t > mid + half_path + 0.002,
                                "{seed}/{i} ({x},{y}) gap at {mid}, saw {t}"
                            );
                            gaps += 1;
                        }
                    }
                }
            }
            eprintln!("camera room={seed} view={i} blade={opaque} gap={gaps} foreground={foreground} silhouette={edges} max_error_m={max_error:.7}");
            assert!(
                opaque > 50 && gaps > 12,
                "{seed}/{i} saw {opaque} blade pixels and {gaps} slot pixels"
            );
        }
    }
}
