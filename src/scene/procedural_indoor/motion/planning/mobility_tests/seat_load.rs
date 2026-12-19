use super::*;
use crate::scene::procedural_indoor::{
    layout::SupportPlane,
    objects::{bags, chairs::SeatBearing},
};

fn loaded_chair() -> (IndoorManifest, SceneGeometry) {
    let (mut scene, mut g) = room();
    scene
        .indoor_motion
        .as_mut()
        .unwrap()
        .policy
        .reposition_return_fraction = 1.;
    let (chair, deck) = (0..24)
        .find_map(|seed| {
            let mut chair = fixture(ObjectKind::Chair, seed);
            chair.variant = 1;
            chair.yaw = -0.67;
            chair.position = Vec3::new(1.2, 0., -2.8);
            SeatBearing::for_chair(&chair, scene.generator_version).map(|deck| (chair, deck))
        })
        .unwrap();
    let mut bag = fixture(ObjectKind::Bag, 15);
    bag.size = Vec3::new(0.253, 0.327, 0.141);
    bag.support = Some(0);
    bag.solid = false;
    bag.variant |= bags::ON_SEAT;
    bag.yaw = chair.yaw + 0.16;
    let q = 0.5 * (deck.min + deck.max);
    bag.position = chair
        .transform()
        .transform_point(Vec3::new(q.x + 0.009, deck.height, q.y));
    add(&mut scene, &mut g, chair);
    add(&mut scene, &mut g, bag);
    assert_eq!(
        scene.support_plane(&scene.objects[1]),
        Some(SupportPlane::Seat)
    );
    assert!(g.objects[1].joints.is_empty());
    (scene, g)
}

#[test]
fn chair_swivel_and_reposition_carry_the_load_in_its_own_frame() {
    let (mut scene, mut g) = loaded_chair();
    let mesh = rest_vertices(&g.objects[1]);
    prepare(&mut scene, &mut g);
    let report = scene.indoor_motion.clone().unwrap();
    assert_eq!(report.mechanisms.len(), 1);
    let m = &report.mechanisms[0];
    assert!(m.rejection.is_none(), "{m:?}");
    assert_eq!(m.object_id, Some(0));
    assert_eq!(m.carried_object_ids, [1]);
    assert_eq!(report.mechanism_for_object(1), Some(m));
    assert!(m.angle_radians.abs() > 0.01 && m.translation_m.length() > 0.01);
    let cycle = m.operation_cycle.unwrap();
    assert_eq!(g.objects[0].joints.len(), 2);
    assert_eq!(g.objects[1].joints.len(), 1);
    let load = &g.objects[1].joints[0];
    assert_eq!(load.kind, MotionKind::Chair);
    let tf = scene.objects[1].transform();
    for t in [0., 0.25, 0.52, cycle.reaches_stop_at, 0.86, 1., 0.25, 0.] {
        let rendered = tf * load.transform(load.amount(t));
        let annotated = m.rigid_transform_at(t).unwrap() * tf;
        for point in g.objects[1].parts.values().flat_map(|g| &g.positions) {
            let p = Vec3::from_array(*point);
            assert!(
                annotated
                    .transform_point(p)
                    .distance(rendered.transform_point(p))
                    < 1e-5
            );
        }
    }
    prepare(&mut scene, &mut g);
    assert_eq!(scene.indoor_motion.as_ref().unwrap(), &report);
    assert_eq!(mesh, rest_vertices(&g.objects[1]));
}

#[test]
fn blocked_loaded_chair_parks_both_instances_on_readmission() {
    let (mut scene, mut g) = loaded_chair();
    prepare(&mut scene, &mut g);
    assert!(g.objects[1].joints[0].accepted);
    // Obstruct only the raised volume of the bag, clear of the cushion.
    let mut block = fixture(ObjectKind::Cabinet, 0);
    block.size = Vec3::splat(0.05);
    block.position = scene.objects[1].position + Vec3::Y * 0.14;
    add(&mut scene, &mut g, block);
    prepare(&mut scene, &mut g);
    let report = scene.indoor_motion.as_ref().unwrap();
    let chair = report
        .mechanisms
        .iter()
        .find(|m| m.object_id == Some(0))
        .unwrap();
    assert_eq!(chair.rejection.as_deref(), Some("static_geometry"));
    assert!(chair.carried_object_ids.is_empty());
    assert!(report.mechanism_for_object(1).is_none());
    assert!(g.objects[1].joints.is_empty());
    scene.objects.pop();
    g.objects.pop();
    prepare(&mut scene, &mut g);
    assert!(g.objects[1].joints[0].accepted);
}
