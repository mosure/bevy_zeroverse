use super::*;
use crate::{
    render::{depth::DepthFormat, semantic::SemanticLabel},
    scene::{
        procedural_indoor::{
            architecture::IndoorSpotlight,
            envelope::ray_triangle,
            layout::{IndoorLayout, ObjectKind, SupportPlane},
            motion::MotionKind,
            objects,
            shading::contact::ceiling_bias,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless RGB, position, depth and semantic capture on a fixed camera"]
fn a_sliding_cup_keeps_optical_contact_with_the_table_through_a_seek() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(93010),
        indoor_layout: IndoorLayout::Cafe,
        indoor_density: 0.65,
        dynamic_scene: true,
        indoor_human_density: 0.,
        human_motion: Some("false".into()),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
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
        rotation_augmentation: false,
        num_cameras: 1,
        width: 320.,
        height: 224.,
        ssaa_factor: 1,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        playback_steps: 4,
        render_modes: modes.clone(),
        ..default()
    });
    let m = scene
        .indoor_motion
        .as_ref()
        .unwrap()
        .mechanisms
        .iter()
        .filter(|m| {
            m.kind == MotionKind::Prop
                && m.rejection.is_none()
                && m.object_id.is_some_and(|id| {
                    let o = &scene.objects[id];
                    !o.neighbor
                        && matches!(o.kind, ObjectKind::CoffeeCup | ObjectKind::Mug)
                        && scene.support_plane(o) == Some(SupportPlane::Top)
                })
        })
        .max_by(|a, b| {
            a.translation_m
                .length_squared()
                .total_cmp(&b.translation_m.length_squared())
        })
        .expect("admitted cup on a tabletop");
    let o = &scene.objects[m.object_id.unwrap()];
    assert_eq!(m.lift_m, 0.);
    let rest = o.transform();
    let support = &scene.objects[o.support.unwrap()];
    let travel = m.translation_m.length();
    assert!(travel > 0.035);
    let target = o.position + 0.5 * (Vec3::Y * o.size.y + m.translation_m);
    let outward = (o.position - support.position)
        .with_y(0.)
        .try_normalize()
        .unwrap_or(Vec3::Z);
    let span = travel + o.size.length() + 0.1;
    aim(
        &mut app,
        &[(target + span * (outward + 0.46 * Vec3::Y), target)],
        54.,
    );
    let stop = m
        .operation_cycle
        .map_or(m.interval[1], |c| c.reaches_stop_at);
    let mid = (m.interval[0] + stop) * 0.5;
    let sample = capture(&mut app, vec![mid, stop, 0.], modes);
    assert_eq!(sample.views.len(), 4);
    // Same draw, changing only the receiver bias. A detached shadow can make a
    // correctly seated cup look airborne even when every depth check passes.
    let world = app.world_mut();
    let mut lights = world.query_filtered::<&mut SpotLight, With<IndoorSpotlight>>();
    for mut light in lights.iter_mut(world) {
        if light.shadow_depth_bias == ceiling_bias(500) {
            light.shadow_depth_bias = ceiling_bias(499);
        }
    }
    let reference = capture(&mut app, vec![mid, stop, 0.], vec![RenderMode::Color]);
    assert_eq!(reference.views.len(), sample.views.len());
    let geometry = objects::build_manifest_object(&scene, o);
    let foot: Vec<_> = geometry
        .parts
        .values()
        .flat_map(|g| g.positions.iter().copied())
        .map(Vec3::from_array)
        .filter(|p| p.y.abs() < 1e-5)
        .collect();
    assert!(foot.len() >= 3);
    let foot_radius = foot.iter().map(|p| p.xz().length()).fold(0., f32::max);
    let table = objects::build_manifest_object(&scene, support);
    let table_tris: Vec<_> = table
        .parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|i| Vec3::from_array(g.positions[i as usize])))
        })
        .collect();
    let local = support.transform().compute_affine().inverse();
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let label = SemanticLabel::DrinkContainer
        .color()
        .to_linear()
        .to_f32_array();
    let radius = o.size.xz().length() * 0.5 + 0.004;
    for ((v, control), t) in sample
        .views
        .iter()
        .zip(&reference.views)
        .zip([0., mid, stop, 0.])
    {
        assert!((v.trajectory_progress.unwrap() - t).abs() < 1e-6);
        assert_eq!(v.world_from_view, control.world_from_view);
        let model = m.rigid_transform_at(t).unwrap().mul_transform(rest);
        let frame = local * model.compute_affine();
        for p in &foot {
            let from = frame.transform_point3(*p) + Vec3::Y * 0.1;
            let depth = table_tris
                .iter()
                .filter_map(|tri| ray_triangle(from, Vec3::NEG_Y, *tri))
                .min_by(f32::total_cmp)
                .expect("table must support the entire foot");
            assert!((depth - 0.1).abs() < 0.0001, "lost contact at {t}: {depth}");
        }
        let tris: Vec<_> = geometry
            .parts
            .values()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().map(move |tri| {
                    tri.map(|idx| model.transform_point(Vec3::from(g.positions[idx as usize])))
                })
            })
            .collect();
        let errors = labeled_depth_errors(v, &tris, label);
        assert!(
            errors.len() >= 12 && errors[9 * errors.len() / 10] < 0.003,
            "cup depth at {t}: {errors:?}"
        );
        let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
        let positions = bytemuck::cast_slice::<u8, [f32; 4]>(&v.position);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        let original = bytemuck::cast_slice::<u8, [f32; 4]>(&control.color);
        let top = support.position.y + support.size.y;
        let mut surface_pixels = 0;
        let mut contact_pixels = 0;
        let mut darker = 0;
        let mut base = f32::INFINITY;
        for (i, (p, class)) in positions.iter().zip(labels).enumerate() {
            let p = lo + (hi - lo) * Vec3::from_slice(p);
            let distance = p.xz().distance(model.translation.xz());
            if *class == label && distance <= radius {
                base = base.min(p.y - top);
            } else if *class != label && distance <= radius * 1.7 && (p.y - top).abs() < 0.002 {
                surface_pixels += 1;
                if distance <= foot_radius + 0.01 {
                    contact_pixels += 1;
                    let diff = Vec3::from_slice(&original[i]) - Vec3::from_slice(&rgb[i]);
                    darker += usize::from(diff.element_sum() > 0.03);
                }
            }
        }
        assert!(
            surface_pixels > 32,
            "missing visible tabletop around the cup"
        );
        assert!(
            base.abs() < 0.006,
            "cup base relative to support at {t}: {base} m"
        );
        eprintln!("shadow at {t:.3}: {darker} of {contact_pixels} tabletop pixels within 1 cm of the foot darkened");
        assert!(darker >= 8, "missing contact shadow at {t}");
        eprintln!(
            "time {t:.3}, travel {:.3} m, visible base {base:.4} m above tabletop, {} depth rays",
            (model.translation - o.position).length(),
            errors.len()
        );
    }
    let start = &sample.views[0];
    let end = &sample.views[2];
    let [start_rgb, end_rgb] = [start, end].map(|v| bytemuck::cast_slice::<u8, [f32; 4]>(&v.color));
    let changed = bytemuck::cast_slice::<u8, [f32; 4]>(&start.semantic)
        .iter()
        .zip(bytemuck::cast_slice::<u8, [f32; 4]>(&end.semantic))
        .zip(start_rgb.iter().zip(end_rgb))
        .filter(|((a, b), (c, d))| {
            (**a == label) != (**b == label) && (0..3).any(|k| (c[k] - d[k]).abs() > 0.01)
        })
        .count();
    assert!(
        changed > 32,
        "cup silhouette moved across {changed} RGB pixels"
    );
    let rewind = &sample.views[3];
    assert!(start.position == rewind.position && start.depth == rewind.depth);
    assert!(start.semantic == rewind.semantic);
    save_color_gallery(&sample, 1, &[0, 1, 2], "ZEROVERSE_TABLETOP_SLIDE_GALLERY");
    save_color_gallery(
        &reference,
        1,
        &[0, 1, 2],
        "ZEROVERSE_TABLETOP_REFERENCE_GALLERY",
    );
}
