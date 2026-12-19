use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    layout::{IndoorLayout, IndoorManifest},
    objects::{audit, build_object},
    validation::{validate_geometry, validate_layout},
};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn mesh_hit(a: &Assembly, origin: Vec3, ray: Vec3) -> Option<f32> {
    a.parts
        .values()
        .flat_map(|g| {
            g.indices.as_chunks::<3>().0.iter().filter_map(move |tri| {
                ray_triangle(
                    origin,
                    ray,
                    tri.map(|i| Vec3::from_array(g.positions[i as usize])),
                )
            })
        })
        .min_by(f32::total_cmp)
}

#[test]
fn garden_stock_has_bearing_at_every_slat_and_open_joints_in_mesh_and_coverage() {
    let mut families = [0; 3];
    let mut decks = std::collections::BTreeSet::new();
    let mut max_triangles = 0;
    for seed in 0..108 {
        let mut table = audit::fixture(ObjectKind::Table, seed);
        table.size = Vec3::new(1.3 + (seed % 15) as f32 * 0.10, 0.75, 0.81);
        table.variant = VARIANT;
        table.finish_seed = Some(seed);
        let product = GardenFurniture::for_object(&table).unwrap();
        families[product.base as usize] += 1;
        decks.insert(product.deck as usize);
        for is_bench in [false, true] {
            let mut o = table.clone();
            if is_bench {
                o.kind = ObjectKind::Bench;
                o.size *= Vec3::new(0.88, 0.59, 0.48);
                o.seed ^= 331;
            }
            let p = GardenFurniture::for_object(&o).unwrap();
            assert_eq!(
                (p.base, p.deck, p.frame, p.gap_m),
                (product.base, product.deck, product.frame, product.gap_m)
            );
            let a = build_object(&o);
            let stats = audit::check(&o, &a).unwrap();
            max_triangles = max_triangles.max(stats.triangles);
            assert!(stats.batches <= 2 && stats.triangles < 2400);
            let (lo, hi) = a.bounds();
            assert!(lo.abs_diff_eq(Vec3::new(-o.size.x * 0.5, 0., -o.size.z * 0.5), 1e-5));
            assert!(hi.abs_diff_eq(Vec3::new(o.size.x * 0.5, o.size.y, o.size.z * 0.5), 1e-5));
            let mut boxes = Vec::new();
            p.view_boxes(o.size, |center, half| {
                boxes.push((center - half, center + half))
            });
            let slats = &boxes[..p.slats];
            for &(low, high) in slats {
                assert_eq!(
                    boxes[p.slats..]
                        .iter()
                        .filter(|&&(a, b)| (b.y - low.y).abs() < 1e-5
                            && b.z > low.z
                            && a.z < high.z)
                        .count(),
                    p.stations
                );
            }
            // Beyond the end trestle only the planks interrupt a vertical ray.
            let x = o.size.x * 0.46;
            for pair in slats.windows(2) {
                let z = (pair[0].1.z + pair[1].0.z) * 0.5;
                assert!((pair[1].0.z - pair[0].1.z - p.gap_m).abs() < 1e-5);
                assert!(!boxes
                    .iter()
                    .any(|&(a, b)| a.x < x && b.x > x && a.z < z && b.z > z));
                assert!(mesh_hit(&a, Vec3::new(x, 1.2, z), Vec3::NEG_Y).is_none());
                if !is_bench {
                    assert!(!supports(
                        &o,
                        Vec2::new(-0.02, z - 0.001),
                        Vec2::new(0.02, z + 0.001),
                        0.
                    ));
                    assert!(supports(
                        &o,
                        Vec2::new(-0.03, z - 0.03),
                        Vec2::new(0.03, z + 0.03),
                        0.
                    ));
                }
                let solid = Vec3::new(x, 1.2, (pair[0].1.z + pair[0].0.z) * 0.5);
                assert!(
                    (mesh_hit(&a, solid, Vec3::NEG_Y).unwrap() - (1.2 - o.size.y)).abs() < 1e-5
                );
            }
            if !is_bench {
                let p = parameters(&o);
                assert!(p.garden.is_some() && sheet_cut(&o, &p).is_none());
                assert!(supports(&o, Vec2::splat(-0.1), Vec2::splat(0.1), 0.));
                let clear = Clearance::new(&o);
                assert!(!clear.hits_box(
                    Vec3::new(x - 0.02, 0.31, -0.02),
                    Vec3::new(x + 0.02, 0.36, 0.02),
                    0.
                ));
            }
        }
    }
    assert!(families.iter().all(|&n| n >= 10) && decks.len() == 3);
    eprintln!("108 matched garden sets, base counts {families:?}, {} deck materials, maximum {max_triangles} triangles per item", decks.len());
}

#[test]
fn garden_tables_link_separate_benches_and_preserve_clear_entrances() {
    let mut table_rooms = 0;
    let mut counts = [0; 3];
    let mut sites = [0; 2];
    let mut props = 0;
    let mut seats = 0;
    let mut occupied = 0;
    let mut oblique = 0;
    let mut full_checks = 0;
    let mut sizes = (f32::INFINITY, 0_f32);
    let mut first = Vec::new();
    for seed in 620..692 {
        let density = [0.05, 0.55, 0.94][seed as usize % 3];
        let room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, density, 0, 0.35)
                .unwrap();
        validate_layout(&room).unwrap_or_else(|why| panic!("{seed}: {why}"));
        let tables: Vec<_> = room
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Table && o.variant == VARIANT)
            .collect();
        if tables.is_empty() {
            continue;
        }
        let p = &room.functional_programs()[0];
        assert_eq!(p.realized_capacity(&room.objects), p.accepted_capacity);
        assert!(p.accepted_capacity <= p.requested_capacity);
        let cafes = room
            .objects
            .iter()
            .filter(|o| super::super::bistro::applies(o))
            .count();
        let low_tables = room.objects.iter().filter(|o| low_table(o)).count();
        assert_eq!(p.reservations.len(), 3 + tables.len() + cafes + low_tables);
        for human in room.humans.iter().filter(|h| h.waiting_seat().is_some()) {
            let bench = &room.objects[human.chair.unwrap()];
            assert_eq!(bench.kind, ObjectKind::Bench);
            if bench.variant != VARIANT {
                use crate::scene::procedural_indoor::objects::services::bench as stock;
                assert!(matches!(bench.variant, stock::OUTDOOR | stock::CLUB));
                continue;
            }
            let support = human.waiting_seat().unwrap();
            assert!((support.seat_height_m - bench.size.y).abs() < 1e-5);
            assert!(crate::scene::procedural_indoor::humans::placement_clear(
                &room, human
            ));
            let (lo, hi) = human.bounds();
            assert!(p.reservations.iter().all(|r| !r.overlaps(lo, hi)));
            occupied += 1;
        }
        let roof = room.envelope.as_ref().unwrap().courtyard.unwrap();
        table_rooms += 1;
        if first.len() < 6 {
            first.push(seed);
        }
        for table in &tables {
            sizes.0 = sizes.0.min(table.size.x);
            sizes.1 = sizes.1.max(table.size.x);
            sites[usize::from(roof.contains(table.position.xz()))] += 1;
            let mut sides = [false; 2];
            for bench in room
                .objects
                .iter()
                .filter(|b| b.interaction_target == Some(table.id) && b.kind == ObjectKind::Bench)
            {
                let rel = table.transform().rotation.inverse() * (bench.position - table.position);
                let gap = rel.z.abs() - (bench.size.z + table.size.z) * 0.5;
                assert!(
                    p.members.contains(&bench.id)
                        && bench.finish_seed == table.finish_seed
                        && bench.variant == VARIANT
                );
                assert!(GardenFurniture::paired(bench, table) && (0.10..0.39).contains(&gap));
                let facing = (bench.yaw - table.yaw).cos() * rel.z.signum();
                assert!(facing < -0.975);
                oblique += usize::from(facing > -0.996);
                let side = usize::from(rel.z > 0.);
                assert!(!sides[side]);
                sides[side] = true;
                seats += 1;
            }
            let n = sides.into_iter().filter(|v| *v).count();
            assert!(n >= 1);
            counts[n] += 1;
            for o in room.objects.iter().filter(|o| o.support == Some(table.id)) {
                props += 1;
                assert!(
                    p.members.contains(&o.id)
                        && room.clutter.active(table.seed)
                        && o.finish_seed.is_none()
                );
                assert!((o.position.y - table.position.y - table.size.y).abs() < 0.001);
            }
        }
        if full_checks < 4 {
            let with_rig = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::Courtyard,
                density,
                3,
                0.35,
            )
            .unwrap();
            assert_eq!(room.objects, with_rig.objects);
            validate_layout(&with_rig).unwrap();
            validate_geometry(&with_rig).unwrap();
            let replay: IndoorManifest =
                serde_json::from_slice(&serde_json::to_vec(&with_rig).unwrap()).unwrap();
            assert_eq!(with_rig, replay);
            let mut bad_link = with_rig.clone();
            let member = bad_link
                .objects
                .iter_mut()
                .find(|o| o.kind == ObjectKind::Bench && o.variant == VARIANT)
                .unwrap();
            member.yaw += PI;
            assert!(validate_layout(&bad_link).is_err());
            let mut invalid = with_rig;
            invalid.assembly_diagnostics.programs[0].reservations.pop();
            assert!(validate_layout(&invalid).is_err());
            full_checks += 1;
        }
    }
    eprintln!("72 courtyards: {table_rooms} dining, group counts by bench count {counts:?}, covered/open {sites:?}, {seats} benches ({oblique} past five degrees), {occupied} seated people, {props} props, length {sizes:?}, first seeds {first:?}");
    assert!(
        (14..59).contains(&table_rooms)
            && counts[1] > 2
            && counts[2] > 2
            && sites.iter().all(|&n| n >= 2)
    );
    assert!(
        oblique > 1 && occupied >= 1 && props >= 6 && sizes.1 - sizes.0 > 0.9 && full_checks == 4
    );
}

#[test]
fn courtyard_clutter_controls_belongings_independently_of_furniture_and_plants() {
    use crate::scene::procedural_indoor::items::distribution::ClutterSettings;
    let mut furnished = 0;
    for seed in 620..641 {
        let sample = |probability| {
            IndoorManifest::generate_with_clutter(
                seed,
                IndoorLayout::Courtyard,
                0.65,
                0,
                0.,
                ClutterSettings {
                    probability,
                    minimum: 1.,
                    maximum: 1.,
                    ..default()
                },
            )
            .unwrap()
        };
        let empty = sample(0.);
        let tables: Vec<_> = empty
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Table && o.variant == VARIANT)
            .collect();
        if tables.is_empty() {
            continue;
        }
        assert!(!empty
            .objects
            .iter()
            .any(|o| tables.iter().any(|table| o.support == Some(table.id))));
        let busy = sample(1.);
        let geometry = |s: &IndoorManifest| {
            s.objects
                .iter()
                .filter(|o| {
                    !o.neighbor
                        && (o.variant == VARIANT
                            || matches!(o.kind, ObjectKind::Plant | ObjectKind::PlantingBed))
                })
                .map(|o| {
                    (
                        o.kind,
                        o.seed,
                        o.variant,
                        o.finish_seed,
                        o.position,
                        o.yaw,
                        o.size,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(geometry(&empty), geometry(&busy));
        if busy.objects.iter().any(|o| {
            o.support
                .is_some_and(|id| busy.objects[id].variant == VARIANT)
        }) {
            furnished += 1;
        }
    }
    assert!(furnished >= 4);
}

#[test]
fn garden_batched_stock_matches_individually_cut_frame_and_deck_members() {
    for seed in 0..54 {
        let mut o = audit::fixture(ObjectKind::Table, seed);
        o.variant = VARIANT;
        o.size = Vec3::new(1.55 + (seed % 7) as f32 * 0.18, 0.76, 0.795);
        let g = GardenFurniture::for_object(&o).unwrap();
        let mut reference = Assembly::default();
        let mut cuts = TimberCuts::new(o.seed, 0);
        for center in g.slat_centers(o.size) {
            reference.board(
                &mut cuts,
                (g.deck, o.kind.class_name()),
                center,
                g.slat_size(o.size),
                0.0025,
                GrainAxis::X,
            );
        }
        g.frame(&mut reference, &o);
        let mut batch = Assembly::default();
        g.build(&mut batch, &o);
        assert_eq!(reference.parts.len(), batch.parts.len());
        for (key, ra) in reference.parts {
            let rb = &batch.parts[&key];
            assert_eq!(ra.indices, rb.indices);
            assert_eq!(ra.normals, rb.normals);
            assert_eq!(ra.positions, rb.positions);
            for (u, v) in ra.uvs.iter().zip(&rb.uvs) {
                assert!(Vec2::from(*u).abs_diff_eq(Vec2::from(*v), 1e-6));
            }
        }
    }
}
