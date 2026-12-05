use super::*;
use crate::scene::procedural_indoor::{materials, objects::audit};

#[test]
fn film_is_visible_only_in_compatible_bins_and_fits_the_actual_cavity() {
    let mut over = 0;
    let mut tucked = 0;
    let mut bare = 0;
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::TrashCan, seed);
        o.size = dimensions(&mut stream(seed, 3015));
        for role in [0, WASTE_STATION, WASTE_STATION | RECYCLING] {
            o.variant = role;
            let p = parameters(&o);
            assert_eq!(p, parameters(&o));
            let Some(film) = p.liner else {
                bare += 1;
                continue;
            };
            assert!(matches!(p.lid, 0 | 4 | 5));
            let mut g = Geometry::default();
            film.build(&mut g, &p);
            assert!(g.indices.len() / 3 <= 416);
            assert!(materials::finish_slot(Surface::Plastic, film.finish.label()).is_some());
            let mut upper = 0_f32;
            for xyz in &g.positions {
                let v = Vec3::from_array(*xyz);
                upper = upper.max(v.y);
                assert!(v.x.abs() <= o.size.x * 0.5 && v.z.abs() <= o.size.z * 0.5);
                assert!((p.floor..=o.size.y + 1e-6).contains(&v.y));
                if v.y <= p.body.y - p.rim_height {
                    let uv = v.xz().abs() / p.cavity_half(v.y);
                    let exterior = v.xz().abs() / (p.body.xz() * 0.5 * 1.015);
                    let outside_hem = film.mount == LinerMount::OverRim
                        && v.y >= p.body.y - film.hem_drop_m - 1e-6
                        && exterior.x.powf(p.squareness) + exterior.y.powf(p.squareness) > 1.;
                    assert!(
                        uv.x.powf(p.squareness) + uv.y.powf(p.squareness) < 1. || outside_hem,
                        "{seed}: fold protrudes through housing"
                    );
                }
            }
            for normal in &g.normals {
                assert!((Vec3::from_array(*normal).length() - 1.).abs() < 3e-5);
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let n = (b - a).cross(c - a);
                assert!(n.length_squared() > 1e-16);
                for &i in tri {
                    assert!(
                        n.dot(Vec3::from_array(g.normals[i as usize])) > 0.,
                        "{seed}: inverted film"
                    );
                }
            }
            if film.mount == LinerMount::OverRim {
                over += 1;
                assert_eq!(p.lid, 0);
                assert!((upper - o.size.y).abs() < 1e-6);
            } else {
                tucked += 1;
                assert!(upper < p.body.y);
            }
        }
    }
    assert!(over > 12 && tucked > 120 && bare > 150);
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn loose_contents_fit_the_inlet_rest_on_the_floor_and_replay() {
    use crate::scene::procedural_indoor::{envelope::ray_triangle, objects::part_label};
    let mut counts = [0_usize; 3];
    let mut occupancy = [0_usize; 6];
    let mut lined = 0;
    let mut closed = 0;
    let mut max_triangles = 0;
    let mut with = 0;
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::TrashCan, seed);
        o.size = dimensions(&mut stream(seed, 3015));
        for role in [0, WASTE_STATION, WASTE_STATION | RECYCLING] {
            o.variant = role;
            let p = parameters(&o);
            assert_eq!(p, parameters(&o));
            let mut prev = parameters_at_version(&o, CONTENTS_VERSION - 1);
            assert!(prev.contents.is_empty());
            prev.contents.clone_from(&p.contents);
            assert_eq!(p, prev, "shell or liner changed");
            let n = p.contents.len();
            occupancy[n] += 1;
            if matches!(p.lid, 1 | 2) {
                closed += 1;
                assert_eq!(n, 0);
            }
            let mut old = Assembly::default();
            super::build(&mut old, &o, CONTENTS_VERSION - 1);
            let mut current = Assembly::default();
            super::build(&mut current, &o, CONTENTS_VERSION);
            for (key, g) in &old.parts {
                let h = &current.parts[key];
                assert_eq!(g.positions, h.positions);
                assert_eq!(g.normals, h.normals);
                assert_eq!(g.uvs, h.uvs);
                assert_eq!(g.indices, h.indices);
            }
            assert_eq!(old.bounds(), current.bounds());
            if n == 0 {
                assert_eq!(old.parts.len(), current.parts.len());
                continue;
            }
            with += 1;
            let mut bag = Geometry::default();
            let foot = p.liner.map(|film| film.build(&mut bag, &p));
            let mut triangles = 0;
            for (index, &item) in p.contents.iter().enumerate() {
                let class = if item.kind == DiscardKind::CrushedCan {
                    "drink_container"
                } else {
                    "paper"
                };
                counts[item.kind as usize] += 1;
                assert!(p.contents[..index]
                    .iter()
                    .all(|other| other.center_xz_m.distance(item.center_xz_m)
                        > other.radius() + item.radius()));
                if let Some(inlet) = p.inlet {
                    assert!(item.passes(inlet));
                    match inlet.kind {
                        InletKind::Paper => assert_eq!(item.kind, DiscardKind::FoldedPaper),
                        InletKind::BottlesAndCans => assert_eq!(item.kind, DiscardKind::CrushedCan),
                        _ => (),
                    }
                }
                let mut isolated = p.clone();
                isolated.contents = vec![item];
                let mut a = Assembly::default();
                contents::build(&mut a, &isolated, foot.as_ref());
                let mut gap = f32::INFINITY;
                for ((_, label), g) in &a.parts {
                    assert_eq!(part_label(label), class);
                    for v in g.positions.iter().copied().map(Vec3::from_array) {
                        let bed = contents::floor_at(&p, foot.as_ref(), v.xz());
                        gap = gap.min(v.y - bed);
                        let inset = p.liner.map_or(0., |f| f.roll_m + 1.2 * f.gather_m);
                        assert!((v.xz() / (p.cavity_half(v.y) - inset)).length_squared() < 1.);
                        assert!(v.y < p.body.y - p.rim_height);
                        if p.lid == 3 {
                            assert!((v.x - 0.5 * p.body.x * p.divider_x).abs() > p.wall * 0.5);
                        }
                    }
                    for tri in g.indices.as_chunks::<3>().0 {
                        let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                        let normal = (b - a).cross(c - a).normalize();
                        for i in tri {
                            assert!(
                                normal.dot(Vec3::from_array(g.normals[*i as usize])) > 0.92,
                                "{seed} {item:?}: invalid shading or degenerate triangle"
                            );
                        }
                    }
                    triangles += g.indices.len() / 3;
                }
                assert!(gap.abs() < 2e-6, "{seed} floating or sunk {item:?} {gap}");
                if foot.is_some() {
                    // Independent triangle intersection on the rendered liner.
                    let q = item.center_xz_m;
                    let eye = Vec3::new(q.x, p.body.y, q.y);
                    let d = bag
                        .indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .filter_map(|tri| {
                            ray_triangle(
                                eye,
                                Vec3::NEG_Y,
                                tri.map(|i| Vec3::from_array(bag.positions[i as usize])),
                            )
                        })
                        .min_by(f32::total_cmp)
                        .unwrap();
                    assert!((eye.y - d - contents::floor_at(&p, foot.as_ref(), q)).abs() < 1e-5);
                    lined += 1;
                }
            }
            max_triangles = max_triangles.max(triangles);
        }
    }
    assert!(counts.iter().all(|&v| v > 65) && occupancy.iter().all(|&v| v > 1));
    assert!(with > 210 && with < 520 && lined > 200 && closed > 65);
    assert!(max_triangles <= 5 * 565);
    eprintln!("768 bin products: empty..five pieces {occupancy:?}, closed={closed}, paper wads/folded sheets/cans {counts:?}, liner contacts {lined}, max added triangles {max_triangles}");
}

#[test]
fn bins_in_furnished_rooms_keep_their_placements_and_render_occupancy() {
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, IndoorManifest},
        validation,
    };
    let mut bins = 0;
    let mut populated = 0;
    let mut pairs = 0;
    for layout in [
        IndoorLayout::OpenOffice,
        IndoorLayout::Cafeteria,
        IndoorLayout::Reception,
        IndoorLayout::Workshop,
    ] {
        for seed in 8040..8072 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.30).unwrap();
            validation::validate_layout(&room).unwrap();
            for o in room
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::TrashCan && !o.neighbor)
            {
                let p = parameters(o);
                bins += 1;
                populated += usize::from(!p.contents.is_empty());
                pairs += usize::from(p.waste_stream == WasteStream::Recycling);
                let a = crate::scene::procedural_indoor::objects::build_manifest_object(&room, o);
                audit::check(o, &a).unwrap();
                assert_eq!(
                    a.parts.keys().any(|(_, l)| matches!(
                        crate::scene::procedural_indoor::objects::part_label(l),
                        "paper" | "drink_container"
                    )),
                    !p.contents.is_empty()
                );
            }
        }
    }
    assert!(populated > 15 && bins > populated && pairs > 8);
    eprintln!("128 furnished rooms: {bins} main-room bins, {populated} populated, {pairs} paired recycling units");
}
