use super::*;
use crate::scene::procedural_indoor::{
    layout::ObjectKind,
    objects::{self, audit},
};

fn policy() -> IndoorMotionConfig {
    IndoorMotionConfig {
        chair_fraction: 1.,
        appliance_fraction: 1.,
        cabinet_fraction: 1.,
        prop_fraction: 1.,
        cart_fraction: 1.,
        max_mechanisms: 128,
        ..default()
    }
}
fn fixture(kind: ObjectKind, seed: u64) -> super::super::super::layout::IndoorObject {
    let mut o = audit::fixture(kind, seed);
    o.id = 0;
    o.position = Vec3::ZERO;
    o.yaw = 0.;
    o
}
fn room() -> (IndoorManifest, SceneGeometry) {
    let (mut s, g) = super::tests::empty();
    s.envelope = None;
    s.ceiling_installation = None;
    s.room_size = Vec3::new(30., 5., 30.);
    s.indoor_motion = Some(IndoorMotionReport::new(policy()));
    (s, g)
}
fn add(
    scene: &mut IndoorManifest,
    g: &mut SceneGeometry,
    mut o: super::super::super::layout::IndoorObject,
) {
    o.id = scene.objects.len();
    g.objects.push(objects::build_manifest_object(scene, &o));
    scene.objects.push(o);
}
fn rest_vertices(a: &Assembly) -> Vec<[u32; 8]> {
    let mut values: Vec<_> = a
        .parts
        .values()
        .flat_map(|g| {
            g.positions
                .iter()
                .zip(&g.normals)
                .zip(&g.uvs)
                .map(|((p, n), uv)| {
                    [p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1]].map(f32::to_bits)
                })
        })
        .collect();
    values.sort_unstable();
    values
}

mod desk_fan;
mod practice_props;
mod projection_screen;
mod seat_load;
mod tabletop;
mod teaching_board;

#[test]
fn choosing_other_prints_preserves_every_moving_stack_reservation() {
    use objects::literature::collection;
    let profile = policy();
    let mut redirected = 0;
    for seed in 0..64 {
        let mut early = fixture(ObjectKind::Books, seed);
        early.variant = 0;
        early.support = Some(27);
        let mut stack = early.clone();
        stack.seed += 180;
        stack.id = 1;
        let mut pair = [early, stack.clone()];
        collection::arrange(&mut pair, collection::VERSION);
        let sample = |o| {
            let a = objects::build_object_at_version(o, Some(&profile), collection::VERSION);
            let j = &a.joints[0];
            let swept: Vec<_> = admission_sweeps(&a, j, Transform::IDENTITY, collection::VERSION)
                .into_iter()
                .map(Sweep::world)
                .collect();
            assert!(!swept.is_empty());
            (j.parts.clone(), swept)
        };
        let (plain, before) = sample(&stack);
        let (other, after) = sample(&pair[1]);
        redirected += usize::from(plain != other);
        assert_eq!(before, after, "stack {seed}");
    }
    assert!(redirected > 12, "only {redirected} changed stacks");
}

#[test]
fn lounge_storage_motion_stays_on_the_lower_deck_and_inside_its_rim() {
    let mut accepted = std::collections::BTreeSet::new();
    let (blank, mut g) = room();
    let mut rejections = std::collections::BTreeMap::new();
    for seed in 0..144 {
        let mut table = fixture(ObjectKind::CoffeeTable, seed);
        table.size = Vec3::new(1.72, 0.53, 0.82);
        table.yaw = 1.19;
        let Some(deck) =
            objects::tables::parameters(&table).lounge_shelf(&table, blank.generator_version)
        else {
            continue;
        };
        if accepted.contains(deck.deck.name()) {
            continue;
        }
        let mut s = blank.clone();
        g.objects.clear();
        let mut item = fixture(ObjectKind::Notepad, seed + 123);
        item.support = Some(0);
        item.solid = false;
        item.size = Vec3::new(0.12, 0.015, 0.16);
        item.position = table.transform().transform_point(Vec3::new(
            deck.center_xz_m.x,
            deck.top_y_m,
            deck.center_xz_m.y,
        ));
        let local = table.transform().compute_affine().inverse();
        add(&mut s, &mut g, table);
        add(&mut s, &mut g, item);
        prepare(&mut s, &mut g);
        let movement = &s.indoor_motion.as_ref().unwrap().mechanisms[0];
        if let Some(reason) = &movement.rejection {
            *rejections
                .entry((deck.deck.name(), reason.clone()))
                .or_insert(0) += 1;
            continue;
        }
        assert!(movement.translation_m.length() > 0.001 || movement.angle_radians.abs() > 0.01);
        let (lo, hi) = deck.storage_bounds();
        for step in 0..=32 {
            let tf = movement
                .rigid_transform_at(step as f32 / 32.)
                .unwrap()
                .compute_affine()
                * s.objects[1].transform().compute_affine();
            for v in g.objects[1].parts.values().flat_map(|g| &g.positions) {
                let p = local.transform_point3(tf.transform_point3(Vec3::from_array(*v)));
                assert!(p.xz().cmpge(lo).all() && p.xz().cmple(hi).all());
                assert!(p.y >= deck.top_y_m - 1e-5 && p.y < deck.underside_y_m);
            }
        }
        accepted.insert(deck.deck.name());
        if accepted.len() == 3 {
            break;
        }
    }
    assert_eq!(accepted.len(), 3, "{accepted:?} {rejections:?}");
}

#[test]
fn all_unoccupied_chair_and_stool_families_move_but_recliners_and_fixed_seats_do_not() {
    for family in 0..=10 {
        for seed in 0..8 {
            let (mut scene, mut g) = room();
            let mut o = fixture(ObjectKind::Chair, seed);
            o.variant = family;
            if family == 8 {
                o.size = Vec3::new(0.95, 1., 0.95);
            }
            add(&mut scene, &mut g, o);
            assert!(!g.objects[0].joints.is_empty(), "family {family}/{seed}");
            prepare(&mut scene, &mut g);
            let report = &scene.indoor_motion.as_ref().unwrap().mechanisms;
            assert!(
                report.iter().any(|m| m.rejection.is_none()),
                "{family}/{seed}: {report:?}"
            );
        }
    }
    let mut o = fixture(ObjectKind::Chair, 0);
    o.variant = 11;
    assert!(objects::build_object_with_motion(&o, Some(&policy()))
        .joints
        .is_empty());
    o.variant = 8;
    o.size = Vec3::new(0.95, 1.22, 1.5);
    o.seed = (0..100)
        .find(|&seed| {
            o.seed = seed;
            objects::seating::is_recliner(&o)
        })
        .unwrap();
    assert!(objects::build_object_with_motion(&o, Some(&policy()))
        .joints
        .is_empty());
}

#[test]
fn operated_appliances_and_laptops_keep_rest_meshes_and_admit_real_motion() {
    use ObjectKind::*;
    let mut stats = std::collections::BTreeMap::new();
    for kind in [
        Refrigerator,
        Oven,
        Range,
        Microwave,
        Dishwasher,
        DrawerUnit,
        Cabinet,
        KitchenCupboard,
        KitchenCounter,
        Pantry,
        Laptop,
    ] {
        let mut admitted = 0;
        let mut selected = 0;
        let mut reasons = std::collections::BTreeMap::<String, usize>::new();
        for seed in 0..12 {
            let (mut scene, mut g) = room();
            let o = fixture(kind, seed);
            let rest = objects::build_object(&o);
            add(&mut scene, &mut g, o);
            // Splitting articulated parts must not alter material coordinates.
            assert_eq!(
                rest_vertices(&rest),
                rest_vertices(&g.objects[0]),
                "{kind:?}/{seed}"
            );
            prepare(&mut scene, &mut g);
            for m in &scene.indoor_motion.as_ref().unwrap().mechanisms {
                selected += 1;
                if let Some(reason) = &m.rejection {
                    *reasons.entry(reason.clone()).or_default() += 1;
                } else {
                    admitted += 1;
                    assert!(m.angle_radians.abs() + m.translation_m.length() > 0.001);
                }
            }
        }
        stats.insert(
            format!("{kind:?}"),
            serde_json::json!({"selected":selected,"admitted":admitted,"rejections":reasons}),
        );
    }
    std::fs::create_dir_all("out/object_motion_review").unwrap();
    std::fs::write(
        "out/object_motion_review/appliance_admission.json",
        serde_json::to_vec_pretty(&stats).unwrap(),
    )
    .unwrap();
    assert!(
        stats.values().all(|s| s["admitted"].as_u64().unwrap() > 0
            && s["admitted"].as_u64().unwrap() * 2 >= s["selected"].as_u64().unwrap()),
        "{stats:#?}"
    );
}

#[test]
fn maximum_policy_moves_many_supported_props_without_overhang_or_peer_clipping() {
    use ObjectKind::*;
    let (mut scene, mut g) = room();
    scene
        .indoor_motion
        .as_mut()
        .unwrap()
        .policy
        .prop_pickup_fraction = 1.0;
    let mut table = fixture(Cabinet, 0);
    table.size = Vec3::new(9., 0.75, 9.);
    // A rectangular test support with exact contact plane; no legs needed here.
    let mut top = Assembly::default();
    top.box_part(
        Surface::Wood,
        "table",
        Vec3::Y * 0.725,
        Vec3::new(9., 0.05, 9.),
        0.,
    );
    scene.objects.push(table);
    g.objects.push(top);
    let kinds = [
        Phone,
        Pencil,
        Mug,
        Mouse,
        Keyboard,
        Notepad,
        WaterBottle,
        Stapler,
        CoffeeCup,
        SodaCan,
        TissueBox,
        Headphones,
        SoapDispenser,
        Sponge,
        CuttingBoard,
        Bowl,
        Dishware,
        Flatware,
        Bread,
        UtensilHolder,
        KnifeBlock,
        PenHolder,
        DocumentTray,
        TapeDispenser,
        DeskOrganizer,
        Notebook,
        Books,
        Kettle,
        DeskLamp,
        DeskFan,
        Speaker,
        DryingRack,
        PaperTowel,
        KitchenTowel,
        FruitBowl,
        Vase,
        Microphone,
        DrinkingGlass,
        TableNapkin,
    ];
    for (i, kind) in kinds.into_iter().enumerate() {
        let mut o = fixture(kind, i as u64 + 1);
        o.support = Some(0);
        o.position = Vec3::new(
            (i % 6) as f32 * 1.3 - 3.25,
            0.75,
            (i / 6) as f32 * 1.3 - 3.25,
        );
        if kind == DrinkingGlass {
            // The existing six-column assortment leaves the centre open.
            o.position = Vec3::new(0., 0.75, 0.);
        }
        if kind == TableNapkin {
            o.position = Vec3::new(0., 0.75, 1.30);
        }
        add(&mut scene, &mut g, o);
    }
    prepare(&mut scene, &mut g);
    let report = scene.indoor_motion.as_ref().unwrap();
    assert_eq!(report.mechanisms.len(), kinds.len());
    assert!(
        report
            .mechanisms
            .iter()
            .filter(|m| m.rejection.is_none()
                && m.lift_m > 0.
                && m.translation_m.length() > 0.
                && m.angle_radians.abs() > 0.)
            .count()
            >= 10,
        "combined lift, slide and turn should survive on an open tabletop"
    );

    assert!(
        report
            .mechanisms
            .iter()
            .filter(|m| m.rejection.is_none())
            .count()
            >= 32,
        "{report:#?}"
    );
    for kind in [DrinkingGlass, TableNapkin] {
        let prop = scene.objects.iter().find(|o| o.kind == kind).unwrap();
        let pickup = report
            .mechanisms
            .iter()
            .find(|m| m.object_id == Some(prop.id) && m.rejection.is_none())
            .unwrap();
        assert!(pickup.lift_m > 0.);
    }
    for m in &report.mechanisms {
        if m.rejection.is_some() {
            continue;
        }
        let id = m.object_id.unwrap();
        let o = &scene.objects[id];
        let a = &g.objects[id];
        let joint = &a.joints[0];
        assert!(support_clear(&scene, o, &sweeps(a, joint, o.transform())));
        for step in 0..=100 {
            let delta = m.rigid_transform_at(step as f32 / 100.).unwrap();
            for p in a.parts.values().flat_map(|g| &g.positions) {
                let p = delta.transform_point(o.transform().transform_point(Vec3::from_array(*p)));
                assert!(p.y >= 0.749 && p.x.abs() < 4.5 && p.z.abs() < 4.5);
            }
        }
    }
    let old = report.clone();
    prepare(&mut scene, &mut g);
    assert_eq!(&old, scene.indoor_motion.as_ref().unwrap());
}

#[test]
fn laundry_cart_motion_keeps_cloth_and_running_gear_in_one_annotated_instance() {
    let (mut scene, mut g) = room();
    let cart = (0..32)
        .map(|s| fixture(ObjectKind::LaundryCart, s))
        .find(|o| {
            use objects::public::laundry::cart::{LaundryCart, Load};
            LaundryCart::for_object(o).load == Load::LooseLaundry
        })
        .unwrap();
    add(&mut scene, &mut g, cart);
    prepare(&mut scene, &mut g);
    let m = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert_eq!(m.kind, MotionKind::Cart);
    assert!(m.rejection.is_none() && m.carried_object_ids.is_empty());
    for class in ["mobile_cart", "clothes"] {
        assert!(m.semantic_labels.iter().any(|s| s == class));
    }
    let body = &g.objects[0];
    let joint = &body.joints[0];
    assert_eq!(joint.parts.len(), body.parts.len());
    for t in [0., 0.25, 0.61, 1.] {
        let reported = m.rigid_transform_at(t).unwrap();
        let actual = joint.transform(joint.amount(t));
        for part in &joint.parts {
            let v = Vec3::from(body.parts[part].positions[0]);
            assert!(
                reported
                    .transform_point(v)
                    .distance(actual.transform_point(v))
                    < 1e-5
            );
        }
    }
}

#[test]
fn loaded_cart_carries_annotation_instances_and_rejects_connected_wires() {
    let (mut scene, mut g) = room();
    scene
        .indoor_motion
        .as_mut()
        .unwrap()
        .policy
        .reposition_return_fraction = 1.;
    let cart = fixture(ObjectKind::MobileCart, 7);
    let height = cart.size.y;
    add(&mut scene, &mut g, cart);
    let mut phone = fixture(ObjectKind::Phone, 12);
    phone.support = Some(0);
    phone.position = Vec3::new(0.05, height, 0.05);
    add(&mut scene, &mut g, phone);
    prepare(&mut scene, &mut g);
    let report = scene.indoor_motion.clone().unwrap();
    assert_eq!(report.mechanisms.len(), 1);
    let m = &report.mechanisms[0];
    assert!(m.rejection.is_none(), "{m:?}");
    assert_eq!(m.carried_object_ids, [1]);
    assert!(m.semantic_labels.contains(&"phone".to_owned()));
    assert!(m.semantic_labels.contains(&"mobile_cart".to_owned()));
    let child = &g.objects[1].joints[0];
    let cycle = m
        .operation_cycle
        .expect("moving cart returns with its cargo");
    assert_eq!(child.operation_cycle, Some(cycle));
    for t in [
        0.,
        cycle.reaches_stop_at,
        1.,
        0.23,
        cycle.leaves_stop_at,
        0.,
    ] {
        let parent_delta = m.rigid_transform_at(t).unwrap();
        let child_delta = child.transform(child.amount(t));
        for p in g.objects[1].parts.values().flat_map(|g| &g.positions) {
            let p = Vec3::from_array(*p);
            let expected =
                parent_delta.transform_point(scene.objects[1].transform().transform_point(p));
            let actual = scene.objects[1]
                .transform()
                .transform_point(child_delta.transform_point(p));
            assert!(expected.distance(actual) < 1e-5);
        }
    }
    prepare(&mut scene, &mut g);
    assert_eq!(scene.indoor_motion.as_ref().unwrap(), &report);
    let mut cable = fixture(ObjectKind::Cable, 1);
    cable.id = 2;
    cable.cable_target = Some(1);
    scene.objects.push(cable);
    g.objects.push(Assembly::default());
    prepare(&mut scene, &mut g);
    assert_eq!(
        scene.indoor_motion.as_ref().unwrap().mechanisms[0]
            .rejection
            .as_deref(),
        Some("connected_cable")
    );
    let wired = scene.indoor_motion.as_ref().unwrap();
    assert!(wired.mechanisms[0].carried_object_ids.is_empty());
    assert!(g.objects[1].joints.iter().all(|j| !j.accepted));
    assert_eq!(
        wired.mechanisms[1].rejection.as_deref(),
        Some("connected_cable")
    );

    // Tether just the cart. The loose phone can move across its shelf.
    scene.objects[2].cable_target = Some(0);
    prepare(&mut scene, &mut g);
    let parked = scene.indoor_motion.clone().unwrap();
    assert_eq!(
        parked.mechanisms[0].rejection.as_deref(),
        Some("connected_cable")
    );
    let loose = parked
        .mechanism_for_object(1)
        .expect("loose phone on a stationary cart");
    assert_eq!((loose.object_id, loose.kind), (Some(1), MotionKind::Prop));
    assert!(loose.translation_m.length() > 0. || loose.angle_radians != 0.);
    assert!(support_clear(
        &scene,
        &scene.objects[1],
        &sweeps(
            &g.objects[1],
            &g.objects[1].joints[0],
            scene.objects[1].transform()
        )
    ));
    prepare(&mut scene, &mut g);
    assert_eq!(scene.indoor_motion.as_ref(), Some(&parked));

    scene.objects.pop();
    g.objects.pop();
    prepare(&mut scene, &mut g);
    assert_eq!(scene.indoor_motion.as_ref(), Some(&report));
}

#[test]
fn props_cannot_slide_off_round_tables_even_with_clear_geometry() {
    let (mut scene, mut g) = room();
    let mut table = fixture(ObjectKind::Table, 5);
    table.size = Vec3::new(0.7, 0.75, 0.7);
    let mut phone = fixture(ObjectKind::Phone, 1);
    phone.id = 1;
    phone.support = Some(0);
    phone.position = Vec3::Y * 0.75;
    add(&mut scene, &mut g, table);
    add(&mut scene, &mut g, phone);
    g.objects[1].joints[0].translation = Vec3::X * 4.;
    g.objects[1].joints[0].angle = 0.;
    prepare(&mut scene, &mut g);
    let m = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert!(m.rejection.is_none(), "{m:?}");
    assert!(m.translation_m.length() < 0.35);
    assert!(support_clear(
        &scene,
        &scene.objects[1],
        &sweeps(
            &g.objects[1],
            &g.objects[1].joints[0],
            scene.objects[1].transform()
        )
    ));
}

#[test]
fn moving_desk_lamp_keeps_direct_light_attached_during_reverse_playback() {
    let (mut scene, mut g) = room();
    let mut support = fixture(ObjectKind::Cabinet, 0);
    support.size = Vec3::new(2., 0.75, 2.);
    scene.objects.push(support);
    g.objects.push(Assembly::default());
    let mut lamp = fixture(ObjectKind::DeskLamp, 17);
    lamp.support = Some(0);
    lamp.position = Vec3::Y * 0.75;
    add(&mut scene, &mut g, lamp);
    prepare(&mut scene, &mut g);
    let m = &scene.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert!(m.rejection.is_none(), "{m:?}");
    let beam = super::super::super::objects::accessories::lamps::beam(&scene.objects[1]);
    let eye = beam.position + beam.direction * 0.04;
    let reflections = super::super::super::gi::ReflectionEmitters::new(&scene);
    assert!(reflections.radiance(eye, -beam.direction, 0.06).is_none());
    let mut app = App::new();
    app.init_resource::<Assets<Mesh>>()
        .init_resource::<crate::camera::Playback>()
        .add_plugins(IndoorMotionPlugin);
    let world = app.world_mut();
    let root = world.spawn_empty().id();
    super::super::super::architecture::spawn_lights(
        &scene,
        super::super::super::IndoorQuality::Auto,
        root,
        &mut world.commands(),
    );
    world.flush();
    let (entity, rest) = world
        .query_filtered::<(Entity, &Transform), With<CarriedTransform>>()
        .single(world)
        .map(|(e, t)| (e, *t))
        .unwrap();
    for progress in [0.3, 1., 0.3, 0.] {
        app.world_mut()
            .resource_mut::<crate::camera::Playback>()
            .progress = progress;
        app.update();
        let actual = *app.world().get::<Transform>(entity).unwrap();
        let expected = m.rigid_transform_at(progress).unwrap().mul_transform(rest);
        assert!(actual.translation.distance(expected.translation) < 1e-6);
        assert!(actual.rotation.dot(expected.rotation).abs() > 0.999999);
    }
}

#[test]
fn island_doors_and_drawer_boxes_operate_within_real_carcasses() {
    for seed in 0..8 {
        let (mut scene, mut g) = room();
        let mut o = fixture(ObjectKind::KitchenCounter, seed);
        objects::kitchen::configure_island(&mut o);
        let bays = objects::kitchen::island_parameters(&o).unwrap().bays as usize;
        let rest = objects::build_object(&o);
        audit::check(&o, &rest).unwrap();
        add(&mut scene, &mut g, o);
        assert_eq!(rest_vertices(&rest), rest_vertices(&g.objects[0]));
        assert!(g.objects[0].joints.len() >= bays * 2);
        prepare(&mut scene, &mut g);
        let report = scene.indoor_motion.as_ref().unwrap();
        let accepted = report
            .mechanisms
            .iter()
            .filter(|m| m.rejection.is_none())
            .count();
        assert!(accepted >= bays, "{seed}: {report:#?}");
    }
}

#[test]
fn motion_geometry_gallery_uses_the_actual_admitted_mesh_transforms() {
    use ObjectKind::*;
    let kinds = [
        Chair,
        MobileCart,
        Phone,
        Pencil,
        Laptop,
        Refrigerator,
        Oven,
        Dishwasher,
        KitchenCupboard,
    ];
    let n = 192;
    let mut gallery = image::RgbImage::new(n * 3, n * kinds.len() as u32);
    let mut metadata = vec![];
    for (row, kind) in kinds.into_iter().enumerate() {
        let (mut scene, mut g) = room();
        // Use a compact, uncluttered support so phone/pencil trajectories can
        // be reviewed without GPU activity alongside ongoing training.
        if matches!(kind, Phone | Pencil) {
            let mut support = fixture(Cabinet, 0);
            support.size = Vec3::new(0.7, 0.75, 0.7);
            scene.objects.push(support);
            g.objects.push(Assembly::default());
        }
        let owner = scene.objects.len();
        let seed = u64::from(kind == KitchenCupboard);
        let mut o = fixture(kind, seed);
        if kind == Chair {
            o.variant = 6;
        }
        if owner > 0 {
            o.support = Some(0);
            o.position.y = 0.75;
        }
        add(&mut scene, &mut g, o);
        prepare(&mut scene, &mut g);
        let a = &g.objects[owner];
        let posed = |t: f32| {
            let mut posed = Assembly::default();
            for ((surface, label), mesh) in &a.parts {
                let tf = tag(label)
                    .and_then(|i| a.joints.get(i))
                    .filter(|j| j.accepted)
                    .map_or(Transform::IDENTITY, |j| j.transform(j.amount(t)));
                let mut mesh = mesh.clone();
                for p in &mut mesh.positions {
                    *p = tf.transform_point(Vec3::from_array(*p)).to_array();
                }
                for n in &mut mesh.normals {
                    *n = (tf.rotation * Vec3::from_array(*n)).to_array();
                }
                posed.part(*surface, label).append(mesh);
            }
            posed
        };
        let b = (0..=20)
            .map(|i| posed(i as f32 / 20.).bounds())
            .reduce(union)
            .unwrap();
        for (column, t) in [0., 0.5, 1.].into_iter().enumerate() {
            let img = super::super::super::geometry::preview::orthographic(
                &posed(t),
                (b.0 + b.1) * 0.5,
                (b.1 - b.0).length() * 1.05,
                n,
                Vec3::new(0.7, 0.45, 1.),
            );
            image::imageops::replace(
                &mut gallery,
                &img,
                column as i64 * n as i64,
                row as i64 * n as i64,
            );
        }
        metadata.push(
            serde_json::json!({"row":row,"kind":format!("{kind:?}"),"seed":seed,
            "motion":scene.indoor_motion.as_ref().unwrap().mechanisms}),
        );
    }
    std::fs::create_dir_all("out/object_motion_review").unwrap();
    gallery
        .save("out/object_motion_review/mobility.png")
        .unwrap();
    std::fs::write(
        "out/object_motion_review/gallery.json",
        serde_json::to_vec_pretty(&serde_json::json!({"cpu_flat_shaded":true,
            "normalized_progress":[0.,0.5,1.],"rows":metadata}))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn pickups_set_down_on_the_support_and_shorten_under_an_overhead_obstruction() {
    fn trial(version: u32, clearance: Option<f32>) -> (IndoorManifest, SceneGeometry) {
        let (mut s, mut g) = room();
        s.generator_version = version;
        s.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
            prop_fraction: 1.,
            prop_pickup_fraction: 1.,
            prop_travel_m: 0.,
            prop_rotation_degrees: 0.,
            prop_lift_m: 0.42,
            reposition_return_fraction: 1.,
            ..policy()
        }));
        let mut shelf = fixture(ObjectKind::Cabinet, 0);
        shelf.size = Vec3::new(1.4, 0.75, 1.4);
        s.objects.push(shelf);
        let mut deck = Assembly::default();
        deck.box_part(
            Surface::Wood,
            "cabinet",
            Vec3::Y * 0.725,
            Vec3::new(1.4, 0.05, 1.4),
            0.,
        );
        g.objects.push(deck);
        let mut o = fixture(ObjectKind::Notepad, 12);
        o.support = Some(0);
        o.position.y = 0.75;
        o.yaw = 0.32;
        add(&mut s, &mut g, o);
        if let Some(space) = clearance {
            let height = 0.75 + g.objects[1].bounds().1.y + space;
            g.architecture.box_part(
                Surface::Wood,
                "shelf",
                Vec3::Y * (height + 0.01),
                Vec3::new(1.4, 0.02, 1.4),
                0.,
            );
        }
        prepare(&mut s, &mut g);
        (s, g)
    }
    let current = super::super::super::layout::GENERATOR_VERSION;
    let (s, g) = trial(current, None);
    let movement = &s.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert!(movement.rejection.is_none(), "{movement:?}");
    assert!(movement.lift_m > 0.1 && movement.lift_m <= 0.42);
    assert_eq!(movement.lift_m, movement.requested_lift_m);
    assert!(movement.operation_cycle.is_none());
    let (previous, _) = trial(SURFACE_SLIDE_VERSION - 1, None);
    let old = &previous.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert!(old.operation_cycle.is_some() && old.lift_m == movement.lift_m);
    let (tight, geometry) = trial(current, Some(movement.lift_m * 0.7));
    let fitted = &tight.indoor_motion.as_ref().unwrap().mechanisms[0];
    assert!(
        fitted.rejection.is_none() && fitted.lift_m < movement.lift_m && fitted.lift_m > 0.01,
        "{fitted:?}"
    );
    for (motion, scene, geo) in [(movement, &s, &g), (fitted, &tight, &geometry)] {
        let pose = scene.objects[1].transform();
        assert_eq!(motion.rigid_transform_at(0.).unwrap(), Transform::IDENTITY);
        assert_eq!(motion.rigid_transform_at(1.).unwrap(), Transform::IDENTITY);
        let peak = (motion.interval[0] + motion.interval[1]) * 0.5;
        assert!(
            (motion.rigid_transform_at(peak).unwrap().translation.y - motion.lift_m).abs() < 1e-5
        );
        for n in 0..101 {
            let t = n as f32 / 100.;
            let tf = motion.rigid_transform_at(t).unwrap().mul_transform(pose);
            let joint = &geo.objects[1].joints[0];
            assert!(
                tf.translation.distance(
                    pose.mul_transform(joint.transform(joint.amount(t)))
                        .translation
                ) < 1e-5
            );
            for v in geo.objects[1].parts.values().flat_map(|g| &g.positions) {
                let p = tf.transform_point(Vec3::from_array(*v));
                assert!(motion
                    .swept_bounds
                    .iter()
                    .any(|&(lo, hi)| p.cmpge(lo - 1e-5).all() && p.cmple(hi + 1e-5).all()));
            }
        }
    }
    assert_eq!(s.indoor_motion, trial(current, None).0.indoor_motion);
    assert!(trial(TEMPORAL_PROGRAM_VERSION - 1, None)
        .0
        .indoor_motion
        .unwrap()
        .mechanisms
        .is_empty());
}
