use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            envelope::ray_triangle,
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished-room optical capture"]
fn passive_devices_render_as_two_objects_in_the_requested_two_view_rig() {
    let _guard = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::GroceryStore;
    let kinds = [ObjectKind::SecurityCamera, ObjectKind::WirelessAccessPoint];
    let seed = (41_202..41_302)
        .find(|&seed| {
            IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).is_ok_and(|s| {
                kinds
                    .into_iter()
                    .all(|k| s.objects.iter().any(|o| o.kind == k))
            })
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 400.,
        height: 272.,
        playback_steps: 1,
        render_modes: modes.clone(),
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
    let devices = kinds.map(|k| room.objects.iter().find(|o| o.kind == k).unwrap());
    let shots = devices.map(|o| {
        let stock = Stock::sample(o.kind, o.seed);
        let direction = if o.kind == ObjectKind::SecurityCamera {
            (stock.forward() + Vec3::X * 0.85).normalize()
        } else {
            Vec3::new(-0.15, -1., -0.19).normalize()
        };
        let target = o.position + Vec3::Y * (o.size.y * 0.44);
        let delta = direction * o.size.max_element() * 2.7;
        (target + o.transform().rotation * delta, target)
    });
    aim(&mut app, &shots, 54.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZEROVERSE_CEILING_DEVICE_GALLERY");
    for (o, v) in devices.into_iter().zip(&sample.views) {
        let label = SemanticLabel::from_label(o.kind.class_name())
            .unwrap()
            .color()
            .to_linear()
            .to_f32_array();
        let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
        let mask = rgba(&v.semantic);
        let rgb = rgba(&v.color);
        let depth = rgba(&v.depth);
        let k = v.calibration.as_ref().unwrap();
        let [w, h] = k.image_size.map(|n| n as usize);
        let mut a = Assembly::default();
        build(
            &mut a,
            o,
            crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
        );
        let triangles: Vec<_> = a
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|i| Vec3::from_array(g.positions[i as usize])))
            })
            .collect();
        let local = o.transform().compute_affine().inverse();
        let world = Mat4::from_cols_array_2d(&v.world_from_view);
        let eye = local.transform_point3(world.w_axis.truncate());
        let interior: Vec<_> = (1..h - 1)
            .flat_map(|y| (1..w - 1).map(move |x| y * w + x))
            .filter(|&i| {
                [i, i - 1, i + 1, i - w, i + w]
                    .into_iter()
                    .all(|j| mask[j] == label)
            })
            .collect();
        assert!(
            interior.len() > 150,
            "seed {seed} {:?}: {} interior pixels",
            o.kind,
            interior.len()
        );
        for i in interior
            .iter()
            .copied()
            .step_by((interior.len() / 32).max(1))
        {
            assert!(rgb[i].iter().all(|v| v.is_finite()) && depth[i][0] > 0.);
            let pixel = [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5];
            let point = Vec3::from_array(k.unproject(pixel, depth[i][0]).unwrap());
            let ray = local
                .transform_vector3(world.transform_vector3(point))
                .normalize();
            let t = triangles
                .iter()
                .filter_map(|&t| ray_triangle(eye, ray, t))
                .min_by(f32::total_cmp)
                .unwrap();
            assert!(
                (point.length() - t).abs() < 0.006,
                "seed {seed}, {:?} pixel {pixel:?} measured {} model {t}",
                o.kind,
                point.length()
            );
        }
        eprintln!(
            "seed {seed} {:?}, {:?}: {} interior pixels",
            o.kind,
            Stock::sample(o.kind, o.seed).form,
            interior.len()
        );
    }
}
