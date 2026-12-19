//! The moving piece is the front. A load on the fixed deck keeps its own
//! label, depth and zero motion as it comes into view behind the leaf.
use super::*;
use crate::{
    render::{glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    scene::procedural_indoor::motion::capture_tests::{
        aim, camera_config, capture, load, object_depth_errors, save_color_gallery, SAMPLER,
    },
};
use bevy::prelude::ColorToComponents;

#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn a_turning_leaf_exposes_a_stationary_locker_item_to_two_cameras() {
    let _guard = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(5_025_941, IndoorLayout::LockerRoom);
    cfg.width = 400.;
    cfg.height = 320.;
    cfg.indoor_human_density = 0.45;
    cfg.indoor_motion = Some(
        serde_json::to_string(&IndoorMotionConfig {
            cabinet_fraction: 1.,
            prop_fraction: 1.,
            chair_fraction: 0.,
            door_fraction: 0.,
            fan_fraction: 0.,
            covering_fraction: 0.,
            appliance_fraction: 0.,
            cart_fraction: 0.,
            max_mechanisms: 128,
            operation_return_fraction: 1.,
            ..default()
        })
        .unwrap(),
    );
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::OpticalFlow,
        RenderMode::CoVisibility,
    ];
    cfg.render_modes = modes.clone();
    cfg.annotation_glass = AnnotationGlass::Surface;
    cfg.playback_steps = 4;
    cfg.playback_step = 0.25;
    let (mut app, room) = load(cfg);
    let motion = room.indoor_motion.as_ref().unwrap();
    // Find the moving compartment by its contents. Unrelated placed objects
    // can change instance IDs without changing the hinge or its load.
    let (item, owner, bank, hinge) = room
        .objects
        .iter()
        .find_map(|item| {
            if item.kind != ObjectKind::KitchenTowel {
                return None;
            }
            let owner = &room.objects[item.support?];
            if owner.kind != ObjectKind::Locker || owner.neighbor {
                return None;
            }
            let bank = education::parameters(owner);
            let p = owner
                .transform()
                .compute_affine()
                .inverse()
                .transform_point3(item.position);
            let slot = bank
                .free_decks(owner)
                .find(|d| (d.lo.y - p.y).abs() < 0.0001 && d.lo.x < p.x && p.x < d.hi.x)?;
            let hinge = motion.mechanisms.iter().find(|m| {
                m.object_id == Some(owner.id)
                    && m.locker_compartment == Some([slot.bay, slot.tier])
                    && m.rejection.is_none()
                    && m.angle_radians.abs() > 0.5
            })?;
            (slot.bay == 3 && slot.tier == 3 && bank.front == 0)
                .then_some((item, owner, bank, hinge))
        })
        .expect("loaded compartment with a moving door");
    assert!(motion.mechanism_for_object(item.id).is_none());
    let [bay, tier] = hinge.locker_compartment.unwrap();
    let tf = owner.transform();
    let parent = tf.compute_affine().inverse();
    let mid = parent.transform_point3(item.position) + Vec3::Y * item.size.y * 0.5;
    let leaf = &bank.bays[bay];
    let (lo, hi) = leaf.opening(tier, bank.panel_m);
    let center = Vec3::new(
        leaf.left + leaf.width * 0.5,
        (lo + hi) * 0.5,
        -owner.size.z * 0.5 + bank.body_depth_m,
    );
    let target = tf.transform_point(mid.lerp(center, 0.32));
    let side = bank.fittings.as_ref().unwrap().handing.latch_side(bay);
    let cycle = hinge.operation_cycle.unwrap();
    let times = [
        (cycle.starts_at + cycle.reaches_stop_at) * 0.5,
        cycle.reaches_stop_at,
        0.,
    ];
    let angles = [
        Vec3::new(side * 0.12, 0.11, 0.89),
        Vec3::new(side * 0.39, 0.23, 1.20),
    ]
    .map(|d| (target + tf.rotation * d, target));
    aim(&mut app, &angles, 46.0);
    let sample = capture(&mut app, times.to_vec(), modes);
    assert_eq!(sample.views.len(), 8);
    save_color_gallery(&sample, 2, &[0, 1, 2], "ZEROVERSE_LOCKER_STORAGE_PNG");

    let label = SemanticLabel::from_label(item.kind.class_name()).unwrap();
    let item_color = label.color().to_linear().to_f32_array();
    let locker_color = SemanticLabel::from_label("locker")
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    let [low, high] = sample.aabb.map(Vec3::from_array);
    let inverse = item.transform().compute_affine().inverse();
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    for camera in 0..2 {
        let at = |step: usize| &sample.views[2 * step + camera];
        let initial = at(0);
        let stop = at(2);
        assert!(initial.depth != stop.depth && initial.color != stop.color);
        let again = at(3);
        assert!(
            initial.color == again.color
                && initial.depth == again.depth
                && initial.semantic == again.semantic
                && initial.position == again.position
                && initial.co_visibility == again.co_visibility
        );

        let errors = object_depth_errors(&room, item, stop, &label);
        assert!(errors.len() > 32 && errors.last().is_some_and(|e| *e < 0.001));
        let mut visible = [0; 3];
        let mut shared = 0;
        let mut turning = 0;
        for (step, count) in visible.iter_mut().enumerate() {
            let v = at(step);
            assert_eq!(v.world_from_view, initial.world_from_view);
            assert_eq!(v.calibration, initial.calibration);
            let semantics = rgba(&v.semantic);
            let flow = rgba(&v.optical_flow);
            let co = rgba(&v.co_visibility);
            for (i, p) in rgba(&v.position).iter().enumerate() {
                if p[3] == 0. || flow[i][2] != 1. {
                    continue;
                }
                let world = low + (high - low) * Vec3::new(p[0], p[1], p[2]);
                let delta = Vec2::new(flow[i][0], flow[i][1]);
                if semantics[i] == locker_color && delta.length() > 0.5 {
                    let q = parent.transform_point3(world);
                    if q.y >= lo && q.y <= hi && (q.x - center.x).abs() < leaf.width * 0.55 {
                        turning += 1;
                    }
                }
                if semantics[i] != item_color {
                    continue;
                }
                let q = inverse.transform_point3(world) - Vec3::Y * item.size.y * 0.5;
                if q.abs().cmpgt(item.size * 0.5 + Vec3::splat(0.001)).any() {
                    continue;
                }
                *count += 1;
                assert!(delta.length() < 0.001);
                shared += usize::from(
                    step == 2 && co[i][0] as u32 == 1 << (1 - camera) && co[i][1] == 1.,
                );
            }
        }
        eprintln!("camera {camera} visible {visible:?}, {turning} moving, {shared} shared");
        assert!(turning > 120 && shared > 50 && visible[2] > visible[0] + 100);
    }
}
