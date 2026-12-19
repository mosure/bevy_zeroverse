use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{layout::IndoorLayout, motion::MotionKind},
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "requires a native graphics adapter, including software Vulkan"]
fn default_furniture_motion_is_visible_in_stationary_training_views() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
    ];
    let cameras = 3;
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Conference,
        indoor_seed: Some(84001),
        indoor_density: 0.65,
        indoor_human_density: 0.3,
        indoor_motion: Some("{}".into()),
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
        num_cameras: cameras,
        width: 256.,
        height: 256.,
        playback_steps: 4,
        render_modes: modes.clone(),
        ..default()
    });
    let report = scene.indoor_motion.as_ref().unwrap();
    let moving_chairs: Vec<_> = report
        .mechanisms
        .iter()
        .filter(|m| {
            m.kind == MotionKind::Chair && m.rejection.is_none() && m.translation_m.length() > 0.4
        })
        .collect();
    assert!(
        moving_chairs.len() >= 2,
        "fewer than two chairs travelled over 40 cm"
    );
    // Frame one admitted stroke from the aisle. The other two views retain
    // the generated rig, so both the close-up and ordinary training views run.
    let movement = moving_chairs
        .iter()
        .max_by(|a, b| {
            a.translation_m
                .length_squared()
                .total_cmp(&b.translation_m.length_squared())
        })
        .unwrap();
    let seat = &scene.objects[movement.object_id.unwrap()];
    let travel = movement.translation_m;
    let target = seat.position + travel * 0.5 + Vec3::Y * seat.size.y * 0.5;
    let eye = seat.position + travel + Vec3::Y * 1.95 + Vec3::Y.cross(travel.normalize()) * 0.65;
    aim(&mut app, &[(eye, target)], 62.);
    let sample = capture(&mut app, vec![0.5, 1., 0.], modes);
    assert_eq!(sample.views.len(), 4 * cameras);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion.as_ref(),
        Some(report)
    );
    let chair = SemanticLabel::Chair.color().to_linear().to_f32_array();
    let mut moving_pixels = vec![];
    for camera in 0..cameras {
        let first = &sample.views[camera];
        let mid = &sample.views[cameras + camera];
        let last = &sample.views[2 * cameras + camera];
        let rewind = &sample.views[3 * cameras + camera];
        for view in [mid, last, rewind] {
            assert_eq!(first.world_from_view, view.world_from_view);
        }
        assert!(
            first.semantic == rewind.semantic,
            "semantic rewind in view {camera}"
        );
        assert!(first.depth == rewind.depth, "depth rewind in view {camera}");
        let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&first.semantic);
        let flow = bytemuck::cast_slice::<u8, [f32; 4]>(&first.optical_flow);
        let count = labels
            .iter()
            .zip(flow)
            .filter(|(label, v)| **label == chair && v[2] == 1. && v[0].hypot(v[1]) > 2.)
            .count();
        if count > 32 {
            assert!(first.color != last.color);
            assert!(first.depth != last.depth);
        }
        moving_pixels.push(count);
    }
    eprintln!(
        "{} travelling chairs, moving chair pixels per fixed view {moving_pixels:?}",
        moving_chairs.len()
    );
    assert!(moving_pixels[0] > 32 && moving_pixels[1..].iter().any(|&n| n > 32));
    save_color_gallery(
        &sample,
        cameras,
        &[0, 1, 2],
        "ZEROVERSE_MOVING_CHAIRS_GALLERY",
    );
}

#[test]
#[ignore = "native moving-chair RGB, depth, semantic and optical flow capture"]
fn supported_bag_agrees_with_the_moving_chair_in_both_views_and_after_seek() {
    use crate::scene::procedural_indoor::objects;
    let _session = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(5_020_431, IndoorLayout::Mixed);
    cfg.indoor_human_density = 0.45;
    cfg.indoor_motion = Some(
        r#"{"chair_fraction":1,"chair_travel_m":0.52,"chair_swivel_degrees":48,"prop_fraction":1}"#
            .into(),
    );
    cfg.render_modes.push(RenderMode::OpticalFlow);
    cfg.playback_steps = 4;
    cfg.width = 320.;
    cfg.height = 224.;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let bag = room
        .objects
        .iter()
        .find(|o| objects::bags::on_seat(o))
        .unwrap();
    let chair = &room.objects[bag.support.unwrap()];
    let report = room.indoor_motion.as_ref().unwrap();
    let movement = report.mechanism_for_object(bag.id).unwrap();
    assert_eq!(movement.kind, MotionKind::Chair);
    assert_eq!(movement.object_id, Some(chair.id));
    let stop = movement
        .operation_cycle
        .map_or(movement.interval[1], |c| c.reaches_stop_at);
    let mid = (movement.interval[0] + stop) * 0.5;
    let target = bag.position + 0.5 * (Vec3::Y * bag.size.y + movement.translation_m);
    let shots = [-0.5, 0.45].map(|dx| {
        (
            target + chair.transform().rotation * Vec3::new(dx, 0.55, -1.13),
            target,
        )
    });
    aim(&mut app, &shots, 53.);
    let sample = capture(&mut app, vec![mid, stop, 0.], modes);
    assert_eq!(sample.views.len(), 8);
    let geometry = objects::build_manifest_object(&room, bag);
    let label = SemanticLabel::Bag.color().to_linear().to_f32_array();
    save_color_gallery(&sample, 2, &[0, 1, 2], "ZEROVERSE_SEATED_BAG_GALLERY");
    for (step, t) in [0., mid, stop, 0.].into_iter().enumerate() {
        let model = movement.rigid_transform_at(t).unwrap() * bag.transform();
        let triangles: Vec<_> = geometry
            .parts
            .values()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().map(move |f| {
                    f.map(|k| model.transform_point(Vec3::from_array(g.positions[k as usize])))
                })
            })
            .collect();
        for (cam, view) in sample.views[step * 2..][..2].iter().enumerate() {
            let errors = labeled_depth_errors(view, &triangles, label);
            assert!(
                errors.len() > 15,
                "missing bag in {cam} at {t}, {} depth hits",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "chair {} bag {} camera {cam} time {t:.3}, {} depth hits p95 {p95:.6}m",
                chair.id,
                bag.id,
                errors.len()
            );
            assert!(p95 < 0.001);
        }
    }
    for cam in 0..2 {
        let first = &sample.views[cam];
        let last = &sample.views[4 + cam];
        let rewind = &sample.views[6 + cam];
        assert!(first.depth == rewind.depth && first.semantic == rewind.semantic);
        assert!(first.color != last.color && first.depth != last.depth);
        let labels = bytemuck::cast_slice::<u8, [f32; 4]>(&first.semantic);
        let flow = bytemuck::cast_slice::<u8, [f32; 4]>(&first.optical_flow);
        let moved = labels
            .iter()
            .zip(flow)
            .filter(|(pixel, v)| **pixel == label && v[2] == 1. && v[0].hypot(v[1]) > 1.)
            .count();
        assert!(moved > 32, "camera {cam} saw {moved} moving bag pixels");
    }
}
