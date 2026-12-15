use super::*;
use crate::scene::procedural_indoor::{
    items::sizing,
    objects::{audit, build_object, containers::bins},
};
use std::collections::{BTreeMap, BTreeSet};

fn metrics(kind: ObjectKind, seed: u64) -> IndoorObject {
    let mut o = audit::fixture(kind, seed);
    let mut r = stream(seed, 0x53544f5241474554);
    o.size = match kind {
        ObjectKind::CoatRack => racks::dimensions(&mut r),
        ObjectKind::TrashCan => bins::dimensions(&mut r),
        _ => sizing::loose(kind, &mut r).unwrap(),
    };
    o
}

#[test]
fn storage_and_rack_extremes_fit_replay_and_remain_grounded() {
    for (kind, sizes) in [
        (
            ObjectKind::StorageBox,
            [[0.17, 0.075, 0.12], [0.55, 0.40, 0.38], [0.28, 0.24, 0.45]],
        ),
        (
            ObjectKind::TrashCan,
            [[0.24, 0.25, 0.18], [0.46, 0.82, 0.55], [0.40, 0.38, 0.27]],
        ),
        (
            ObjectKind::CoatRack,
            [[0.43, 1.42, 0.40], [1.28, 1.90, 0.43], [0.73, 1.96, 0.80]],
        ),
    ] {
        for seed in 0..96 {
            for size in sizes {
                let mut o = audit::fixture(kind, seed);
                o.size = Vec3::from_array(size);
                let a = build_object(&o);
                let q = audit::check(&o, &a)
                    .unwrap_or_else(|e| panic!("{kind:?}/{seed}/{size:?}: {e}"));
                assert!(q.max_envelope_overrun_m < 0.0005, "{kind:?}/{seed}: {q:?}");
                assert!(
                    a.bounds().0.y.abs() < 0.0001,
                    "{kind:?}/{seed}: {:?}",
                    a.bounds()
                );
                assert!(q.triangles < 10_000, "{kind:?}/{seed}: {q:?}");
                let b = build_object(&o);
                assert_eq!(a.parts.len(), b.parts.len());
                for (k, g) in &a.parts {
                    let h = &b.parts[k];
                    assert_eq!(g.positions, h.positions);
                    assert_eq!(g.normals, h.normals);
                    assert_eq!(g.uvs, h.uvs);
                    assert_eq!(g.indices, h.indices);
                }
            }
        }
    }
}

// Independent vertical triangle intersection: a dark plane or closed solid
// cannot masquerade as an open cavity in this check.
fn top_at(a: &Assembly, q: Vec2) -> f32 {
    let mut y = f32::NEG_INFINITY;
    for g in a.parts.values() {
        for ids in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
            let e = b.xz() - a.xz();
            let f = c.xz() - a.xz();
            let v = q - a.xz();
            let det = e.perp_dot(f);
            if det.abs() < 1e-10 {
                continue;
            }
            let u = v.perp_dot(f) / det;
            let w = e.perp_dot(v) / det;
            if u >= -1e-5 && w >= -1e-5 && u + w <= 1.00001 {
                y = y.max(a.y + u * (b.y - a.y) + w * (c.y - a.y));
            }
        }
    }
    y
}

#[test]
fn open_containers_have_real_cavities_and_closed_lids_have_seams() {
    let mut open = 0;
    let mut bin_modes = BTreeSet::new();
    for seed in 0..256 {
        let o = metrics(ObjectKind::StorageBox, seed);
        let p = boxes::parameters(&o);
        let a = super::super::build_object_at_version(&o, None, 379);
        let hit = top_at(&a, Vec2::ZERO);
        if p.lid == 0. {
            open += 1;
            assert!((hit - p.floor).abs() < 1e-5, "{seed}: false cavity {hit}");
        } else {
            assert!((hit - o.size.y).abs() < 1e-5);
            assert!(p.seam > o.size.y * 0.003);
        }
        for side in [-1., 1.] {
            let path = p.handle_path(side);
            for v in [path[0], *path.last().unwrap()] {
                let h = p.half_at(v.y);
                let equation =
                    (v.x / h.x).abs().powf(p.roundness) + (v.z / h.y).abs().powf(p.roundness);
                assert!((equation - 1.).abs() < 1e-4, "handle detached");
            }
        }
        let o = metrics(ObjectKind::TrashCan, seed);
        let p = bins::parameters(&o);
        bin_modes.insert(p.lid);
        if p.lid_height == 0. {
            let mut a = build_object(&o);
            // Isolate the basket and its liner to probe their contact even through loose contents.
            a.parts
                .retain(|(_, label), _| super::super::part_label(label) == "trash_can");
            let x = p.body.x * if p.divider_x >= 0. { -0.20 } else { 0.20 };
            let hit = top_at(&a, Vec2::new(x, 0.));
            let gap = hit - p.floor;
            if let Some(liner) = p.liner {
                assert!(
                    (liner.roll_m * 0.35..=liner.roll_m + 1e-5).contains(&gap),
                    "{seed}: liner bottom lost contact with the bin floor, gap {gap}"
                );
            } else {
                assert!(gap.abs() < 1e-5, "{seed}: bin cavity obscured {hit}, {p:?}");
            }
        }
    }
    assert!((60..145).contains(&open), "open boxes {open}/256");
    assert_eq!(bin_modes.len(), 5);
    println!("storage cavity audit: open_boxes={open}/256, bin_modes={bin_modes:?}");
}

#[test]
fn station_inlets_are_open_through_the_lid_and_have_a_continuous_load_bearing_face() {
    use bins::InletKind;
    let mut seen = BTreeMap::new();
    for seed in 0..256 {
        let mut o = metrics(ObjectKind::TrashCan, seed);
        for role in [bins::WASTE_STATION, bins::WASTE_STATION | bins::RECYCLING] {
            o.variant = role;
            let p = bins::parameters(&o);
            let inlet = p.inlet.unwrap();
            let half = inlet.width_depth_m * 0.5;
            let a = build_object(&o);
            let q = audit::check(&o, &a).unwrap();
            assert!(q.max_envelope_overrun_m < 0.0001);
            for u in [-0.60, 0., 0.60] {
                for v in [-0.60, 0., 0.60] {
                    let hit = top_at(&a, inlet.offset_m + Vec2::new(u, v) * half);
                    assert!(
                        (p.floor - 1e-5..p.body.y - p.rim_height * 0.2).contains(&hit),
                        "{seed}/{role}: obstruction or missing bottom at {u}/{v}: {hit}"
                    );
                }
            }
            let top = p.body.y + p.seam + p.lid_height;
            for sign in [-1., 1.] {
                let edge = inlet.offset_m.x + sign * (half.x + inlet.bevel_m);
                let land = Vec2::new((edge + sign * p.body.x * 0.47) * 0.5, inlet.offset_m.y);
                assert!(
                    (top_at(&a, land) - top).abs() < 1e-5,
                    "{seed}: missing lid at {land}"
                );
            }
            if inlet.kind == InletKind::BottlesAndCans {
                assert_eq!(half.x, half.y);
                let outside = inlet.offset_m + Vec2::splat(0.86) * (half + inlet.bevel_m);
                assert!(
                    (top_at(&a, outside) - top).abs() < 1e-5,
                    "{seed}: square bottle port"
                );
            }
            if inlet.kind == InletKind::Paper {
                assert!(half.max_element() / half.min_element() > 2.6);
            }
            *seen.entry(format!("{:?}", inlet.kind)).or_insert(0) += 1;
        }
    }
    assert_eq!(seen.len(), 4);
    assert!(seen.values().all(|&n| n > 40));
}

#[test]
fn rack_support_hook_and_rail_programs_are_independent_and_clear() {
    let mut forms = [0; 2];
    let mut hooks = BTreeSet::new();
    let mut feet = BTreeSet::new();
    let mut occupancy = BTreeSet::new();
    let mut phases = BTreeSet::new();
    for seed in 0..256 {
        let o = metrics(ObjectKind::CoatRack, seed);
        let p = racks::parameters(&o);
        forms[p.rail as usize] += 1;
        feet.insert(p.feet);
        hooks.insert(p.hooks.len());
        occupancy.insert(p.hanger_x.len());
        assert!(p.foot_span.max_element() + p.upright * 2. < o.size.x.max(o.size.z) * 0.5);
        if p.rail {
            for (i, x) in p.hanger_x.iter().enumerate() {
                assert!(x.abs() < p.rail_width * 0.41);
                for other in &p.hanger_x[i + 1..] {
                    assert!((x - other).abs() > p.upright * 5.);
                }
            }
        } else {
            phases.insert(((p.hooks[0].angle - p.foot_phase).rem_euclid(TAU) * 100.) as u32);
            for h in &p.hooks {
                assert!(h.root_height + h.rise + p.upright * 1.05 < p.height);
                assert!(h.reach + p.upright * 1.05 < p.radius);
            }
            // Actual ground contacts must enclose a nonzero support area.
            let a = build_object(&o);
            let points: Vec<_> = a
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .map(|p| Vec3::from_array(*p))
                .filter(|p| p.y.abs() < 1e-5)
                .map(|p| p.xz())
                .collect();
            let lo = points
                .iter()
                .fold(Vec2::splat(f32::INFINITY), |a, &b| a.min(b));
            let hi = points
                .iter()
                .fold(Vec2::splat(f32::NEG_INFINITY), |a, &b| a.max(b));
            assert!((hi - lo).min_element() > o.size.x.min(o.size.z) * 0.35);
        }
    }
    assert!(forms.iter().all(|v| *v > 70));
    assert!(hooks.len() >= 5);
    assert_eq!(feet.len(), 3);
    assert!(occupancy.len() >= 4);
    assert!(phases.len() > 70);
    println!("rack audit: forms={forms:?}, hook_counts={hooks:?}, feet={feet:?}, hanger_occupancy={occupancy:?}");
}

#[test]
fn storage_finish_seeds_preserve_geometry_and_semantic_ownership() {
    for kind in [
        ObjectKind::StorageBox,
        ObjectKind::TrashCan,
        ObjectKind::CoatRack,
    ] {
        let mut changed = 0;
        for seed in 0..64 {
            let o = metrics(kind, seed);
            let a = build_object(&o);
            let mut o2 = o.clone();
            o2.finish_seed = Some(seed ^ 0xcafe1234);
            let b = build_object(&o2);
            let shape = |a: &Assembly| {
                let mut v: Vec<_> = a
                    .parts
                    .values()
                    .flat_map(|g| g.positions.iter().map(|p| p.map(f32::to_bits)))
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(shape(&a), shape(&b));
            let mut expected = BTreeSet::from([kind.class_name()]);
            if kind == ObjectKind::CoatRack
                && (!racks::dressing::garments(&o, &racks::parameters(&o)).is_empty()
                    || racks::headwear::Hat::sample(
                        &o,
                        &racks::parameters(&o),
                        PERSONAL_ITEMS_VERSION,
                    )
                    .is_some())
            {
                expected.insert("clothes");
            }
            if kind == ObjectKind::TrashCan {
                for item in bins::parameters(&o).contents {
                    expected.insert(match item.kind {
                        bins::DiscardKind::CrushedCan => "drink_container",
                        bins::DiscardKind::CrumpledPaper | bins::DiscardKind::FoldedPaper => {
                            "paper"
                        }
                    });
                }
            }
            for assembly in [&a, &b] {
                let labels: BTreeSet<_> =
                    assembly.parts.keys().map(|(_, l)| part_label(l)).collect();
                assert_eq!(labels, expected);
            }
            changed += usize::from(
                a.parts.keys().collect::<Vec<_>>() != b.parts.keys().collect::<Vec<_>>(),
            );
        }
        assert!(changed > 20, "{kind:?} finish stream collapsed");
    }
}

#[test]
fn storage_metric_sampling_and_gallery() {
    let output = std::env::var_os("ZEROVERSE_OBJECT_REPORT").map(std::path::PathBuf::from);
    let mut image = output
        .as_ref()
        .map(|_| image::RgbImage::new(8 * 192, 3 * 192));
    let mut report = BTreeMap::new();
    for (row, kind) in [
        ObjectKind::StorageBox,
        ObjectKind::TrashCan,
        ObjectKind::CoatRack,
    ]
    .into_iter()
    .enumerate()
    {
        let mut samples = Vec::new();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::ZERO;
        for seed in 0..128 {
            let o = metrics(kind, seed);
            lo = lo.min(o.size);
            hi = hi.max(o.size);
            let a = build_object(&o);
            let q = audit::check(&o, &a).unwrap_or_else(|e| panic!("{kind:?}/{seed}: {e}"));
            samples.push(serde_json::json!({"seed":seed,"size":o.size,"program":audit::program(&o),"mesh":q}));
            if let Some(image) = image.as_mut().filter(|_| seed < 8) {
                let (span, height) = match kind {
                    ObjectKind::StorageBox => (0.73, 0.18),
                    ObjectKind::TrashCan => (1.1, 0.40),
                    _ => (2.7, 0.95),
                };
                let frame = crate::scene::procedural_indoor::geometry::preview::orthographic(
                    &a,
                    Vec3::Y * height,
                    span,
                    192,
                    Vec3::new(1.1, 1.25, 1.6),
                );
                image::imageops::replace(image, &frame, seed as i64 * 192, row as i64 * 192);
            }
        }
        assert!(
            (hi / lo).cmpgt(Vec3::splat(1.25)).all(),
            "{kind:?}: {lo:?}..{hi:?}"
        );
        report.insert(
            format!("{kind:?}"),
            serde_json::json!({"samples":samples,"min_m":lo,"max_m":hi}),
        );
    }
    if let Some(path) = output {
        std::fs::create_dir_all(&path).unwrap();
        image
            .unwrap()
            .save(path.join("storage-metric.png"))
            .unwrap();
        std::fs::write(
            path.join("storage-metric.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
}

#[test]
fn storage_programs_survive_real_room_admission() {
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, IndoorManifest},
        validation,
    };
    let mut counts = BTreeMap::<String, usize>::new();
    let mut items = Vec::new();
    for profile in [
        IndoorLayout::Reception,
        IndoorLayout::Workshop,
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
    ] {
        for seed in 2..34 {
            let scene = IndoorManifest::generate_with_humans(seed, profile, 0.65, 0, 0.).unwrap();
            validation::validate_layout(&scene)
                .unwrap_or_else(|e| panic!("{profile:?}/{seed}: {e}"));
            for o in scene.objects.iter().filter(|o| {
                !o.neighbor
                    && matches!(
                        o.kind,
                        ObjectKind::StorageBox | ObjectKind::TrashCan | ObjectKind::CoatRack
                    )
            }) {
                let a = build_object(o);
                audit::check(o, &a).unwrap();
                assert!(a.bounds().0.y.abs() < 0.0001);
                assert!(a.bounds().1.y <= o.size.y + 0.0005);
                *counts.entry(format!("{:?}", o.kind)).or_default() += 1;
                items.push(serde_json::json!({"layout":profile,"room_seed":seed,"kind":o.kind,"seed":o.seed,"size":o.size,"position":o.position,"yaw":o.yaw,"support":o.support,"program":audit::program(o),"mesh_bounds":a.bounds()}));
            }
        }
    }
    assert_eq!(counts.len(), 3, "missing admitted category: {counts:?}");
    assert!(
        counts.values().all(|v| *v >= 4),
        "too few admitted cases: {counts:?}"
    );
    println!("storage accepted room audit: {counts:?}");
    if let Some(path) = std::env::var_os("ZEROVERSE_OBJECT_REPORT").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("storage-admission.json"),serde_json::to_vec_pretty(&serde_json::json!({"rooms":128,"profiles":["Reception","Workshop","Coworking","OpenOffice"],"seeds":"2..34","density":0.65,"cameras":0,"humans":0,"layout_and_changed_meshes_validated":true,"counts":counts,"items":items})).unwrap()).unwrap();
    }
}
