use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{audit, build_object},
    validation::{validate_geometry, validate_layout},
};

fn mesh_hit(a: &Assembly, from: Vec3, dir: Vec3) -> bool {
    a.parts.values().any(|g| {
        g.indices.as_chunks::<3>().0.iter().any(|tri| {
            ray_triangle(
                from,
                dir,
                tri.map(|i| Vec3::from_array(g.positions[i as usize])),
            )
            .is_some()
        })
    })
}

#[test]
fn courtyard_parasols_leave_clear_headroom_and_keep_the_socket_free() {
    let mut fabrics = std::collections::BTreeSet::new();
    let mut ribs = std::collections::BTreeSet::new();
    let mut posts = std::collections::BTreeSet::new();
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::Table, seed);
        o.size = Vec3::new(0.67 + 0.035 * (seed % 11) as f32, 0.74, 0.75);
        o.position = Vec3::new(-3.5, 0., 4.);
        o.yaw = seed as f32 * 0.192;
        o.variant = PLAIN;
        o.finish_seed = Some(seed);
        let top = Vec2::splat(0.033);
        let edge = Vec2::new(0.19, 0.07);
        assert!(supports(&o, -top, top, 0.005));
        let contour = outline(&o);
        o.variant = SHADED;
        assert_eq!(contour, outline(&o));
        assert!(!supports(&o, -top, top, 0.005));
        assert!(supports(&o, edge - top, edge + top, 0.005));
        let shade = Shade::stock(&o);
        let mut mesh = Assembly::default();
        shade.install(&mut mesh, &o);
        ribs.insert(shade.ribs);
        let bounds = shade.obstacles(&o);
        posts.insert((shade.mast * 10000.).round() as u32);
        assert!(shade.mast + 0.013 < SOCKET_RADIUS);
        assert!(((bounds[1].1 - bounds[1].0).x - 2. * shade.mast).abs() < 1e-6);
        for (factor, expected) in [(0.96, true), (1.01, false)] {
            let ray = o.position + 1.4 * Vec3::Y - Vec3::X + Vec3::Z * shade.mast * factor;
            assert_eq!(mesh_hit(&mesh, ray, Vec3::X), expected);
        }
        assert!(bounds[2].0.y > 2.0 && bounds[2].1.y < 2.91);
        assert!(mesh_hit(
            &mesh,
            o.position + 1.2 * Vec3::Y - Vec3::X,
            Vec3::X
        ));
        assert!(!mesh_hit(
            &mesh,
            o.position + 1.7 * Vec3::Y - Vec3::X + Vec3::Z * 0.20,
            Vec3::X
        ));
        assert!(mesh_hit(&mesh, o.position + Vec3::X * 0.62, Vec3::Y));
        for ((surface, label), g) in &mesh.parts {
            if *surface == Surface::FabricAlt {
                fabrics.insert(label.clone());
            }
            for p in &g.positions {
                let point = Vec3::from_array(*p);
                assert!(
                    bounds
                        .iter()
                        .any(|&(lo, hi)| point.cmpge(lo - 1e-5).all()
                            && point.cmple(hi + 1e-5).all()),
                    "seed {seed}, {point}"
                );
            }
        }
        assert!(mesh.parts.len() <= 3);
        assert!(!build_object(&o).parts.is_empty());
    }
    assert_eq!(ribs.len(), 4);
    assert!(posts.len() >= 55, "{posts:?}");
    assert!(fabrics.len() >= 6);
}

#[test]
fn courtyard_bistro_orders_fit_a_walkable_patio_and_support_people() {
    let (mut served, mut occupied, mut shaded, mut seats, mut bare, mut props) = (0, 0, 0, 0, 0, 0);
    let mut counts = [0; 5];
    let mut top_shapes = [0; 2];
    let mut products = std::collections::BTreeSet::new();
    let mut examples = Vec::new();
    for seed in 120..216 {
        let density = [0., 0.36, 0.68, 1.][seed as usize % 4];
        let s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, density, 0, 0.72)
                .unwrap();
        let tables = s.objects.iter().filter(|o| applies(o)).collect::<Vec<_>>();
        if tables.is_empty() {
            continue;
        }
        validate_layout(&s).unwrap_or_else(|e| panic!("courtyard {seed} {e}"));
        served += 1;
        let roof = s.envelope.as_ref().unwrap().courtyard.unwrap();
        let program = &s.functional_programs()[0];
        assert!(program.accepted_capacity <= program.requested_capacity);
        let picnic = s
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Table && o.variant == super::super::garden::VARIANT)
            .count();
        let low_tables = s
            .objects
            .iter()
            .filter(|o| super::super::garden::low_table(o))
            .count();
        assert_eq!(
            program.reservations.len(),
            3 + tables.len() + picnic + low_tables
        );
        for &table in &tables {
            let p = parameters(table);
            assert_eq!(p.support, 2);
            assert_eq!(p.frame_surface, Surface::Metal);
            products.insert(p.top_surface as usize);
            top_shapes[usize::from(p.outline_exponent > 4.)] += 1;
            let chairs = s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
                .collect::<Vec<_>>();
            assert!((2..=4).contains(&chairs.len()));
            counts[chairs.len()] += 1;
            for seat in chairs {
                seats += 1;
                assert!(matches!(seat.variant, 3 | 4));
                assert!(program.members.contains(&seat.id));
                bare += usize::from(super::super::super::chairs::bare_seat(seat));
                let delta = table.position - seat.position;
                let to_table = seat.transform().rotation.inverse() * delta;
                assert!(to_table.z < -0.20 && to_table.z > -1.5, "{seed} {to_table}");
                if s.humans.iter().any(|h| h.chair == Some(seat.id)) {
                    occupied += 1;
                }
            }
            for item in s.objects.iter().filter(|o| o.support == Some(table.id)) {
                assert!(s.clutter.active(table.seed) && item.finish_seed.is_none());
                props += 1;
            }
        }
        let obstacles = s.camera_obstacles();
        for (table, shade) in installations(&s) {
            shaded += 1;
            let [shoe, pole, canopy] = shade.obstacles(table);
            assert!(
                obstacles.contains(&shoe)
                    && obstacles.contains(&pole)
                    && obstacles.contains(&canopy)
            );
            assert!(canopy.0.xz().cmpge(roof.min).all() && canopy.1.xz().cmple(roof.max).all());
            assert!(!s.camera_clear(table.position + 1.45 * Vec3::Y));
            if examples.len() < 4 && examples.last() != Some(&seed) {
                examples.push(seed);
                let rig = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Courtyard,
                    density,
                    3,
                    0.72,
                )
                .unwrap();
                assert_eq!(s.objects, rig.objects);
                assert_eq!(s.humans, rig.humans);
                validate_geometry(&rig).unwrap();
                let replay: IndoorManifest =
                    serde_json::from_slice(&serde_json::to_vec(&rig).unwrap()).unwrap();
                assert_eq!(rig, replay);
                let mut broken = rig;
                broken.assembly_diagnostics.programs[0].reservations.pop();
                assert!(validate_layout(&broken).is_err());
            }
        }
    }
    eprintln!("96 courtyards: service {served} orders {counts:?} surfaces {products:?} shapes {top_shapes:?} parasols {shaded} seats {seats} unpadded {bare} occupied {occupied} items {props} shaded seeds {examples:?}");
    assert!((20..70).contains(&served) && counts[2..].iter().all(|n| *n >= 3));
    assert!(top_shapes.iter().all(|n| *n > 3) && products.len() >= 3);
    assert!(occupied >= 4 && props >= 8 && seats > 60 && bare * 4 > seats * 3);
    assert!(shaded > 7 && examples.len() == 4);
}
