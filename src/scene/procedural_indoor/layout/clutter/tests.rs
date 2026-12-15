use super::*;
use crate::scene::procedural_indoor::{objects, validation::validate_layout};
use std::{collections::BTreeSet, f32::consts::TAU};

#[test]
fn explicit_empty_and_dense_table_policies_share_physical_admission() {
    use crate::scene::procedural_indoor::items::distribution::ClutterSettings;
    let mut clear = 0;
    let mut busy = 0;
    for layout in [
        IndoorLayout::Conference,
        IndoorLayout::Cafe,
        IndoorLayout::Kitchen,
        IndoorLayout::Classroom,
    ] {
        for seed in 0..8 {
            for probability in [0., 1.] {
                let scene = IndoorManifest::generate_with_clutter(
                    seed,
                    layout,
                    0.75,
                    0,
                    0.4,
                    ClutterSettings {
                        probability,
                        minimum: 0.65,
                        maximum: 1.,
                        ..Default::default()
                    },
                )
                .unwrap();
                validate_layout(&scene)
                    .unwrap_or_else(|e| panic!("{layout:?}/{seed}/{probability}: {e}"));
                for support in scene.objects.iter().filter(|o| {
                    matches!(
                        o.kind,
                        ObjectKind::Desk
                            | ObjectKind::Table
                            | ObjectKind::CoffeeTable
                            | ObjectKind::SideTable
                    )
                }) {
                    let count = scene
                        .objects
                        .iter()
                        .filter(|o| {
                            o.support == Some(support.id)
                                && !(support.kind == ObjectKind::Desk
                                    && o.kind == ObjectKind::Laptop)
                                && !matches!(
                                    o.kind,
                                    ObjectKind::Cable
                                        | ObjectKind::Projector
                                        | ObjectKind::Monitor
                                        | ObjectKind::Keyboard
                                        | ObjectKind::Mouse
                                )
                        })
                        .count();
                    if probability == 0. {
                        assert_eq!(count, 0, "{layout:?}/{seed}: {:?}", support.kind);
                        clear += 1;
                    } else {
                        busy += usize::from(count >= 4);
                    }
                }
                let restored: IndoorManifest =
                    serde_json::from_str(&serde_json::to_string(&scene).unwrap()).unwrap();
                assert_eq!(scene.clutter, restored.clutter);
            }
        }
    }
    assert!(clear >= 20 && busy >= 10, "clear={clear} busy={busy}");
}

#[test]
fn loose_surface_programs_are_varied_bounded_supported_and_replayable() {
    let base =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
    let mut counts = Vec::new();
    let mut kinds = BTreeSet::new();
    let mut angles = BTreeSet::new();
    let mut equipment = std::collections::BTreeMap::<String, Vec<serde_json::Value>>::new();
    for seed in 0..128 {
        let mut scene = base.clone();
        let mut support = objects::audit::fixture(ObjectKind::Table, seed);
        support.id = 0;
        support.size = Vec3::new(1.5, 0.75, 2.8);
        support.yaw = 0.35;
        scene.objects = vec![support.clone()];
        scene.humans.clear();
        scene
            .program
            .as_mut()
            .unwrap()
            .domain
            .as_mut()
            .unwrap()
            .clutter = 0.75;
        let program = composition::parameters(&scene, &support);
        let mut replay = scene.clone();
        scene.dress_loose_surface(&support);
        replay.dress_loose_surface(&support);
        assert_eq!(scene.objects, replay.objects);
        assert!(scene.objects.len() <= program.target_items + 1);
        assert!(program.max_attempts <= 288);
        for o in &scene.objects[1..] {
            assert!(
                scene.prop_clear(o, &support, 0.012),
                "support clearance seed={seed}, object={o:?}"
            );
            assert!((o.position.y - support.size.y).abs() < 1e-5);
            kinds.insert(format!("{:?}", o.kind));
            angles.insert(((o.yaw - support.yaw).rem_euclid(TAU) * 12. / TAU) as u32);
            if matches!(
                o.kind,
                ObjectKind::Speaker
                    | ObjectKind::Headphones
                    | ObjectKind::Stapler
                    | ObjectKind::TapeDispenser
            ) {
                let mesh = objects::build_object(o);
                objects::audit::check(o, &mesh).unwrap();
                let local = support
                    .transform()
                    .compute_affine()
                    .inverse()
                    .transform_point3(o.position);
                equipment.entry(format!("{:?}",o.kind)).or_default().push(serde_json::json!({
                    "seed":o.seed,"size":o.size,"support_uv":[local.x/support.size.x,local.z/support.size.z],
                    "yaw":o.yaw-support.yaw,"geometry_bounds":mesh.bounds()
                }));
            }
        }
        counts.push(scene.objects.len() - 1);
    }
    counts.sort();
    assert!(counts[127] >= 18, "dense tables not generated: {counts:?}");
    assert!(
        counts[96] >= counts[32] + 5,
        "clutter too uniform: {counts:?}"
    );
    assert!(kinds.len() >= 20);
    assert_eq!(angles.len(), 12);
    assert_eq!(equipment.len(), 4);
    let mut distributions = serde_json::Map::new();
    for (kind, items) in &equipment {
        let mut cells = BTreeSet::new();
        let mut bins = [0; 12];
        let mut near_axis = 0;
        for item in items {
            let uv = &item["support_uv"];
            cells.insert((
                ((uv[0].as_f64().unwrap() + 0.5) * 8.) as i32,
                ((uv[1].as_f64().unwrap() + 0.5) * 8.) as i32,
            ));
            let yaw = item["yaw"].as_f64().unwrap();
            bins[((yaw.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU * 12.)
                as usize)
                .min(11)] += 1;
            near_axis += usize::from((2. * yaw).sin().abs() < (4_f64.to_radians()).sin());
        }
        assert!(
            items.len() > 10 && cells.len() > 8,
            "{kind}: insufficient accepted placements"
        );
        distributions.insert(kind.clone(),serde_json::json!({"count":items.len(),"spatial_cells_8x8":cells.len(),"yaw_bins":bins,"axis_fraction":near_axis as f64/items.len() as f64}));
    }
    println!(
        "accepted audio/stationery: {}",
        serde_json::Value::Object(distributions.clone())
    );
    if let Some(path) = std::env::var_os("ZEROVERSE_OBJECT_REPORT") {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("accepted-audio.json"),serde_json::to_vec_pretty(&serde_json::json!({
            "tables":128,"physical_admission_and_replay":true,"distributions":distributions,"items":equipment
        })).unwrap()).unwrap();
    }
    println!("table qualification: count min/p25/median/p75/max={}/{}/{}/{}/{}, {} kinds, {} heading bins",counts[0],counts[32],counts[64],counts[96],counts[127],kinds.len(),angles.len());
}

#[test]
fn loose_clutter_density_zero_is_empty_and_area_increases_the_budget() {
    let mut scene =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
    let small = objects::audit::fixture(ObjectKind::Table, 91);
    let mut large = small.clone();
    large.size.x *= 2.;
    large.size.z *= 2.;
    scene
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .clutter = 0.;
    scene.objects = vec![small.clone()];
    scene.dress_loose_surface(&small);
    assert_eq!(scene.objects.len(), 1);
    scene
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .clutter = 0.4;
    let a = composition::parameters(&scene, &small);
    let b = composition::parameters(&scene, &large);
    assert!(b.target_items >= a.target_items * 3);
}

#[test]
fn clutter_population_preserves_room_layout_and_seated_person_clearance() {
    let mut tables = 0;
    let mut supported = 0;
    let mut occupied = 0;
    for layout in [
        IndoorLayout::Mixed,
        IndoorLayout::Conference,
        IndoorLayout::Cafe,
        IndoorLayout::Classroom,
    ] {
        for seed in 0..32 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.7, 0, 0.4).unwrap();
            validate_layout(&scene).unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            occupied += scene.humans.iter().filter(|h| h.chair.is_some()).count();
            for support in scene
                .objects
                .iter()
                .filter(|o| matches!(o.kind, ObjectKind::Table | ObjectKind::Desk))
            {
                tables += 1;
                for o in scene
                    .objects
                    .iter()
                    .filter(|o| o.support == Some(support.id))
                {
                    // Generation also has functional legacy content with 10 mm
                    // margins; validate the shared zero-overlap contract here.
                    assert!(scene.prop_clear(o, support, 0.), "{layout:?}/{seed}: {o:?}");
                    supported += 1;
                }
            }
        }
    }
    assert!(occupied > 10 && supported > 500 && tables > 100);
    println!("clutter rooms: 128, surfaces={tables}, supported={supported}, seated={occupied}");
}

#[test]
fn supplies_follow_places_and_stay_separated_on_shared_tables() {
    let mut scene =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
    scene.clutter.probability = 1.;
    scene.clutter.minimum = 0.9;
    let mut repeated = 0;
    let mut busy = 0;
    let mut multiple_pencils = 0;
    for seed in 0..64 {
        for (kind, size) in [
            (ObjectKind::Desk, Vec3::new(1.55, 0.75, 0.82)),
            (ObjectKind::Table, Vec3::new(2.0, 0.75, 6.4)),
        ] {
            let mut support = objects::audit::fixture(kind, seed);
            support.id = 0;
            support.size = size;
            support.yaw = 0.72;
            scene.objects = vec![support.clone()];
            scene.dress_loose_surface(&support);
            let personal = kind == ObjectKind::Desk;
            let props = &scene.objects[1..];
            let count = |item| props.iter().filter(|o| o.kind == item).count();
            if personal {
                assert!(count(ObjectKind::Phone) <= 2);
                assert!(props.iter().filter(|o| is_drink(o.kind)).count() <= 2);
                busy += usize::from(props.len() >= 6);
                multiple_pencils += usize::from(count(ObjectKind::Pencil) > 1);
            }
            for tool in [
                ObjectKind::Stapler,
                ObjectKind::TapeDispenser,
                ObjectKind::PenHolder,
            ] {
                if personal {
                    assert!(count(tool) <= 1);
                } else if count(tool) > 1 {
                    repeated += 1;
                    for a in props.iter().filter(|o| o.kind == tool) {
                        for b in props.iter().filter(|o| o.kind == tool && o.id < a.id) {
                            assert!(a.position.xz().distance(b.position.xz()) >= 0.68);
                        }
                    }
                }
            }
        }
    }
    assert!(
        busy > 10 && repeated > 0 && multiple_pencils > 0,
        "busy {busy}, shared tools {repeated}, pencil sets {multiple_pencils}"
    );
}

#[test]
fn paired_pencils_respect_the_pad_frame_and_clear_working_patch() {
    use crate::scene::procedural_indoor::placement::rotated_half;
    let scene =
        IndoorManifest::generate_with_humans(14, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
    let mut support = objects::audit::fixture(ObjectKind::Desk, 42);
    support.position = Vec3::new(1.4, 0.05, -0.7);
    support.yaw = 0.63;
    support.size = Vec3::new(2., 0.75, 1.1);
    let mut pad = objects::audit::fixture(ObjectKind::Notebook, 85);
    pad.size = Vec3::new(0.15, 0.014, 0.21);
    pad.yaw = support.yaw - 0.91;
    pad.position = support
        .transform()
        .transform_point(Vec3::new(0.51, support.size.y, -0.02));
    let mut program = composition::parameters(&scene, &support);
    program.clear_center = Vec2::ZERO;
    program.clear_half = Vec2::splat(0.23);
    let size = Vec3::new(0.008, 0.009, 0.177);
    let mut sides = [0; 2];
    let mut rng = stream(support.seed, 91240);
    for _ in 0..128 {
        if let Some((offset, yaw)) = program.beside_pad(&support, &pad, size, 1., &mut rng) {
            let p = support
                .transform()
                .transform_point(offset.with_y(support.size.y));
            let local = pad.transform().rotation.inverse() * (p - pad.position);
            let angle = yaw + support.yaw - pad.yaw;
            let gap = local.x.abs() - pad.size.x * 0.5 - rotated_half(size.xz(), angle).x;
            assert!((0.0179..=0.0761).contains(&gap));
            assert!(angle.sin().abs() <= 0.40);
            assert!(offset.y == 0. && local.y.abs() < 1e-5);
            assert!(offset
                .xz()
                .abs()
                .cmpge(program.clear_half + rotated_half(size.xz(), yaw))
                .any());
            sides[usize::from(local.x > 0.)] += 1;
        }
    }
    assert!(sides[0] > 5 && sides[1] > sides[0], "{sides:?}");
    program.clear_center = Vec2::new(0.51, -0.02);
    program.clear_half = Vec2::splat(0.34);
    assert!(program
        .beside_pad(&support, &pad, size, 1., &mut rng)
        .is_none());
}
