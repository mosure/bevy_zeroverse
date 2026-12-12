use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            envelope::{guardrail, ray_triangle},
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB, depth and semantic captures of installed sloping guards"]
fn stair_guard_pixels_agree_with_uprights_and_openings() {
    let _lock = SAMPLER.lock().unwrap();
    for (seed, gallery) in [
        (449004, "ZV_GUARD_PICKETS"),
        (449008, "ZV_GUARD_BLADES"),
        (449028, "ZV_GUARD_ROUND"),
        (449104, "ZV_GUARD_PAIRED"),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let (mut app, scene) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: IndoorLayout::StairHall,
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
        let m = scene.envelope.as_ref().unwrap().mezzanine.as_ref().unwrap();
        let s = &m.construction.as_ref().unwrap().guard;
        let stock = s.balusters.unwrap();
        let (start, end) = m
            .rails()
            .into_iter()
            .find(|(a, b)| b.y - a.y > 0.1)
            .unwrap();
        let axis = (end - start).with_y(0.).normalize();
        let side = Vec3::AXES[2 * (1 - m.stair_axis)];
        let target = start.lerp(end, 0.57) + Vec3::Y * 0.62;
        let eye = target + side * m.stair_width() * 0.78;
        let shots = [-0.37, 0.31].map(|d| (eye + axis * d + Vec3::Y * 0.18, target));
        aim(&mut app, &shots, 49.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);

        // Trace only the near guard between the shoe and the stair grip.
        // Rays missing it must continue into the rest of the actual room.
        let mut rail = Assembly::default();
        guardrail::build(
            &mut rail,
            s,
            GuardRun {
                start,
                end,
                height: m.rail_height,
                stair_rise: m.riser_height(),
            },
            |p| p.y,
            &mut Vec::new(),
        );
        let triangles: Vec<_> = rail
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|i| Vec3::from(g.positions[i as usize])))
            })
            .collect();
        for view in &sample.views {
            let cal = view.calibration.as_ref().unwrap();
            let [w, h] = cal.image_size.map(|n| n as usize);
            let world = Mat4::from_cols_array_2d(&view.world_from_view);
            let origin = world.w_axis.truncate();
            let rgb = bytemuck::cast_slice::<_, [f32; 4]>(&view.color);
            let depth = bytemuck::cast_slice::<_, [f32; 4]>(&view.depth);
            let sem = bytemuck::cast_slice::<_, [f32; 4]>(&view.semantic);
            let label = SemanticLabel::OtherStructure
                .color()
                .to_linear()
                .to_f32_array();
            let mut counts = [0; 2];
            let mut matched = [0; 2];
            for y in (0..h).step_by(6) {
                for x in (0..w).step_by(6) {
                    let pixel = [x as f32 + 0.5, y as f32 + 0.5];
                    let dir = world
                        .transform_vector3(cal.unproject(pixel, 1.).unwrap().into())
                        .normalize();
                    let t = (start - origin).dot(side) / dir.dot(side);
                    let p = origin + dir * t;
                    let f = (p - start).dot(axis) / (end - start).dot(axis);
                    if !(0.05..0.95).contains(&f)
                        || !(0.33..0.78).contains(&(p.y - start.lerp(end, f).y))
                    {
                        continue;
                    }
                    let i = w * y + x;
                    assert!(rgb[i].iter().all(|v| v.is_finite()));
                    let read =
                        Vec3::from_array(cal.unproject(pixel, depth[i][0]).unwrap()).length();
                    let hit = triangles
                        .iter()
                        .filter_map(|&tri| ray_triangle(origin, dir, tri))
                        .min_by(f32::total_cmp);
                    if let Some(d) = hit {
                        counts[0] += 1;
                        matched[0] += usize::from(sem[i] == label && (read - d).abs() < 0.001);
                    } else {
                        counts[1] += 1;
                        matched[1] += usize::from(read > t + 0.030);
                    }
                }
            }
            eprintln!(
                "{seed} {:?} faces/gaps {matched:?} of {counts:?}",
                stock.profile
            );
            for (n, ok) in counts.into_iter().zip(matched) {
                assert!(n > 80 && ok as f32 >= 0.98 * n as f32);
            }
        }
    }
}
