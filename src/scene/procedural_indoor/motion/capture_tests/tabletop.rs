use super::*;
use crate::{
    render::{depth::DepthFormat, semantic::SemanticLabel},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, ObjectKind, SupportPlane},
            motion::MotionKind,
            objects,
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
    let geometry = objects::build_manifest_object(&scene, o);
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let label = SemanticLabel::DrinkContainer
        .color()
        .to_linear()
        .to_f32_array();
    let radius = o.size.xz().length() * 0.5 + 0.004;
    for (v, t) in sample.views.iter().zip([0., mid, stop, 0.]) {
        assert!((v.trajectory_progress.unwrap() - t).abs() < 1e-6);
        let model = m.rigid_transform_at(t).unwrap().mul_transform(rest);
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
        let top = support.position.y + support.size.y;
        let mut surface_pixels = 0;
        let mut base = f32::INFINITY;
        for (p, class) in positions.iter().zip(labels) {
            let p = lo + (hi - lo) * Vec3::from_slice(p);
            let distance = p.xz().distance(model.translation.xz());
            if *class == label && distance <= radius {
                base = base.min(p.y - top);
            } else if *class != label && distance <= radius * 1.7 && (p.y - top).abs() < 0.002 {
                surface_pixels += 1;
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
}
