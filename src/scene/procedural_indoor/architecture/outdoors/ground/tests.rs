use super::super::qualification::check;
use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

fn scene(seed: u64) -> IndoorManifest {
    IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap()
}

#[test]
fn patio_and_courtyard_grade_reaches_the_sky_along_both_lot_axes() {
    for layout in [IndoorLayout::Mixed, IndoorLayout::Courtyard] {
        let mut aspects = [false; 2];
        for seed in 0..32 {
            let s = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            let d = District::sample(seed);
            let mut a = Assembly::default();
            grade(&mut a, &s, &window_openings(&s), &d);
            aspects[usize::from(s.room_size.x > s.room_size.z)] = true;
            let radius = crate::scene::procedural_indoor::architecture::background::radius(&s);
            for i in 0..80 {
                let dir = Vec2::from_angle(i as f32 * std::f32::consts::TAU / 80.);
                let p = dir * (radius - 0.01);
                assert!(
                    hits(&a, p).iter().any(|&(y, _)| (y - GRADE).abs() < 0.0001),
                    "seed {seed}, grade stops before {p}"
                );
            }
        }
        assert_eq!(aspects, [true, true]);
    }
}

#[test]
fn terrace_ground_shares_every_internal_mesh_edge_including_paving_returns() {
    use crate::scene::procedural_indoor::geometry::Geometry;
    let mut paved = 0;
    let mut stepped = 0;
    let mut triangles = [0; 2];
    // An apron corner in 3568 and a missing return to the building
    // step in 415 both exposed sky beneath the paving.
    for seed in [3568, 415].into_iter().chain(0..192) {
        let s = scene(seed);
        let mut plots = Vec::new();
        surrounds(&s, &window_openings(&s), &District::sample(seed), |r, c| {
            plots.push((r, c))
        });
        let mut skin = Geometry::default();
        skin::append(&mut skin, &plots);
        stepped += usize::from(plots.len() > 4);
        let mut area = 0.;
        let mut perimeter = 0.;
        for &(rect, c) in &plots {
            area += rect.size().element_product();
            perimeter += 2. * rect.size().element_sum();
            if c.is_some() {
                paved += 1;
                triangles[0] += 28;
            } else {
                triangles[0] += 12;
            }
            for &(other, _) in &plots {
                for k in 0..2 {
                    if rect.lo[k] == other.hi[k] {
                        let overlap = rect.hi.min(other.hi) - rect.lo.max(other.lo);
                        perimeter -= 2. * overlap[1 - k].max(0.);
                    }
                }
            }
        }
        let mut edges = std::collections::BTreeSet::new();
        let mut projected = 0.;
        for &[a, b, c] in skin.indices.as_chunks::<3>().0 {
            triangles[1] += 1;
            let [a, b, c] = [a, b, c].map(|i| Vec3::from_array(skin.positions[i as usize]));
            let up = (b - a).cross(c - a).y;
            assert!(up >= 0.);
            projected += up * 0.5;
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let [u, v] = [a, b].map(|p| p.to_array().map(f32::to_bits));
                assert!(edges.remove(&(v, u)) || edges.insert((u, v)));
            }
        }
        // The only unmatched edges must trace the actual site and house
        // perimeters. A T junction leaves extra length even at equal area.
        let mut boundary = 0.;
        for (u, v) in edges {
            let [a, b] = [u, v].map(|v| Vec3::from_array(v.map(f32::from_bits)));
            assert_eq!(a.y, b.y);
            let horizon = crate::scene::procedural_indoor::architecture::background::radius(&s);
            let far = a.xz().midpoint(b.xz()).abs().max_element() >= horizon;
            assert_eq!(
                a.y,
                if far {
                    GRADE
                } else {
                    crate::scene::procedural_indoor::envelope::construction::EXTERIOR_APRON_Y
                }
            );
            boundary += a.distance(b);
        }
        assert!(
            (boundary - perimeter).abs() < 0.001,
            "seed {seed}: {boundary} vs {perimeter}"
        );
        assert!(
            (area - projected).abs() < 0.003,
            "seed {seed}: {area} vs {projected}"
        );
    }
    eprintln!("grade mesh: {paved} aprons, {stepped} stepped sites, triangles {triangles:?}");
    assert!(paved > 100 && stepped > 0 && triangles[1] < triangles[0]);
}

// A downward geometry ray restricted to ground finishes. Return all front-facing
// surfaces, including visible bedding and hidden material below a paving slab.
fn hits(a: &Assembly, point: Vec2) -> Vec<(f32, Surface)> {
    let mut hits = Vec::new();
    for ((surface, label), g) in &a.parts {
        if label.split('#').next() != Some("floor") {
            continue;
        }
        for &[a, b, c] in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = [a, b, c].map(|i| Vec3::from_array(g.positions[i as usize]));
            let u = (b - a).xz();
            let v = (c - a).xz();
            let det = u.perp_dot(v);
            if det >= -1e-9 {
                continue;
            }
            let p = point - a.xz();
            let x = p.perp_dot(v) / det;
            let z = u.perp_dot(p) / det;
            if x >= 0. && z >= 0. && x + z <= 1. {
                hits.push((a.y + x * (b.y - a.y) + z * (c.y - a.y), *surface));
            }
        }
    }
    hits.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    hits
}

#[test]
fn clipped_courses_keep_metric_winding_materials_and_joint_support() {
    let frame = Frame::new(Vec2::ZERO, 0.);
    let rect = Rect {
        lo: Vec2::new(-2.103, -1.672),
        hi: Vec2::new(2.103, 1.672),
    };
    let soil = Rect {
        lo: Vec2::new(-0.481, -0.773),
        hi: Vec2::new(0.654, 0.201),
    };
    let mut bonds = std::collections::BTreeSet::new();
    let mut r = stream(12, 13);
    for seed in 0..24 {
        let program = Paving::sample(seed, rect);
        bonds.insert(program.bond as u32);
        let mut a = Assembly::default();
        frame.base(
            a.part(Surface::Concrete, "floor"),
            rect,
            -0.08,
            PATIO - program.relief,
            Some(soil),
        );
        program.lay(
            frame,
            a.part(program.surface, &label(program.surface, "floor", seed)),
            rect,
            PATIO,
            Some(soil),
        );
        frame.top(a.part(Surface::Soil, "floor"), soil, -0.014, Vec2::ZERO);
        let tris = check(&a);
        assert!(tris < 1_200);
        assert!(program.panel_count() <= 96);
        if program.surface == Surface::Terracotta {
            assert!(program.module(rect).max_element() <= 0.60);
        }
        let mut panels = Vec::new();
        program.panels(rect, |r, _| panels.push(r));
        assert_eq!(program.panel_count(), panels.len());
        let points = (0..60)
            .map(|_| rect.lo + rect.size() * Vec2::new(r.random(), r.random()))
            .chain(
                panels
                    .iter()
                    .map(|p| Vec2::new(p.lo.x - program.joint * 0.25, (p.lo.y + p.hi.y) * 0.5)),
            );
        for point in points {
            let inside = |r: Rect| point.cmpge(r.lo).all() && point.cmple(r.hi).all();
            let found = hits(&a, point);
            let (height, finish) = found[0];
            let expected = if inside(soil) {
                assert_eq!(finish, Surface::Soil);
                assert_eq!(found.len(), 1, "hidden paving through root bed");
                -0.014
            } else if panels.iter().any(|r| inside(*r)) {
                PATIO
            } else {
                PATIO - program.relief
            };
            assert!(
                (height - expected).abs() < 1e-5,
                "{seed}, {point:?}: {found:?}"
            );
            if found.len() > 1 {
                assert!(height - found[1].0 > 0.001, "coincident surface {found:?}");
            }
        }
    }
    assert_eq!(bonds.len(), 3);
}

#[test]
fn every_rotated_courtyard_root_terminates_in_soil_and_bench_feet_on_paving() {
    let scene = scene(58106);
    let mut tested_benches = 0;
    for seed in 0..48 {
        let p = Parcel {
            center: Vec2::new(8.3, -4.6),
            size: Vec2::new(2.3 + 0.071 * seed as f32, 2.5 + 0.051 * seed as f32),
            yaw: seed as f32 * 0.21,
            kind: 2,
            seed,
        };
        let p = seating::patio_frame(&p, scene.generator_version);
        let frame = Frame::new(p.center, p.yaw);
        let mut plants = garden_plants(&scene, &p);
        let bed = Bed::fit(&p, frame, &plants, scene.generator_version).unwrap();
        let mut a = Assembly::default();
        let opening = patio(&mut a, &p, &mut plants, scene.generator_version);
        check(&a);
        for plant in &plants {
            let mut crown = Assembly::default();
            garden(
                &mut crown,
                &p,
                std::slice::from_ref(plant),
                scene.generator_version,
                None,
            );
            assert!(check(&crown) > 0);
            assert!(crown.parts.keys().all(|(_, label)| label == "plant"));
            assert_eq!(hits(&a, plant.position.xz())[0].1, Surface::Soil);
            // A tilted stem can cross grade between vertices. Test the actual
            // triangle section against the rendered soil, including green stems.
            let mut found = false;
            let soil = bevy::math::Rect::from_corners(bed.soil.lo, bed.soil.hi);
            for g in crown.parts.values() {
                for tri in g.indices.as_chunks::<3>().0 {
                    let v = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                    for (from, to) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                        let root = if (from.y - bed.elevation).abs() < 1e-5 {
                            from.xz()
                        } else if (from.y < bed.elevation) != (to.y < bed.elevation) {
                            from.lerp(to, (bed.elevation - from.y) / (to.y - from.y))
                                .xz()
                        } else {
                            continue;
                        };
                        assert!(
                            soil.contains(frame.local(root)),
                            "seed {seed}, species {}",
                            plant.variant
                        );
                        if !found {
                            let (height, surface) = hits(&a, root)[0];
                            assert_eq!(surface, Surface::Soil);
                            assert!((height - bed.elevation).abs() < 1e-5);
                            found = true;
                        }
                    }
                }
            }
            assert!(found, "ungrounded species {} in {seed}", plant.variant);
        }
        assert_eq!(opening, Some(bed.bounds()));
        for seat in seating::plan(&p, opening, &plants).into_iter().flatten() {
            let mut built = Assembly::default();
            seat.build(&mut built, scene.generator_version);
            let mut feet: Vec<_> = built
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .filter(|v| (v[1] - PATIO).abs() < 1e-5)
                .map(|v| Vec2::new(v[0], v[2]))
                .collect();
            feet.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
            feet.dedup();
            assert!(feet.len() >= 4);
            for foot in feet {
                let (height, s) = hits(&a, foot)[0];
                assert!(matches!(s, Surface::Concrete | Surface::Terracotta));
                assert!((PATIO - 0.015..=PATIO + 1e-5).contains(&height));
            }
            tested_benches += 1;
        }
    }
    assert!(tested_benches > 12, "{tested_benches} supported benches");
}

#[test]
fn forecourts_follow_openings_and_leave_prior_manifests_untouched() {
    let mut covered = 0;
    let mut without = 0;
    for seed in 58100..58228 {
        let mut s = scene(seed);
        let d = District::sample(seed);
        let w = window_openings(&s);
        let mut count = 0;
        surrounds(&s, &w, &d, |r, c| {
            if let Some(c) = c {
                assert!((c.rect.lo - r.lo).min_element() > 0.025);
                assert!((r.hi - c.rect.hi).min_element() > 0.025);
                assert!(c.paving.panel_count() <= 96);
                count += 1;
            }
        });
        if count > 0 {
            covered += 1;
        } else {
            without += 1;
        }
        surrounds(&s, &[], &d, |_, c| assert!(c.is_none()));
        s.generator_version = FIRST_VERSION - 1;
        surrounds(&s, &w, &d, |_, c| assert!(c.is_none()));
    }
    assert!(
        covered > 80 && (6..46).contains(&without),
        "{covered} rooms with paving, {without} open grounds"
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn planted_soft_edges_stay_in_the_parcel_and_support_all_roots() {
    let scene = scene(491);
    let mut profiles = std::collections::BTreeSet::new();
    let mut roots = 0;
    for seed in 0..128 {
        let p = Parcel {
            center: Vec2::new(-8.2, 5.),
            size: Vec2::new(2.8 + seed as f32 * 0.035, 3.5),
            yaw: seed as f32 * 0.11,
            kind: 1,
            seed,
        };
        let plants = garden_plants(&scene, &p);
        let mut a = Assembly::default();
        planting_bed::build(&mut a, &p, &plants);
        let triangles = check(&a);
        profiles.insert(triangles);
        let frame = Frame::new(p.center, p.yaw);
        for g in a.parts.values() {
            for v in &g.positions {
                let pt = Vec3::from_array(*v);
                assert!((frame.local(pt.xz()).abs() - p.size * 0.5).max_element() < 1e-4);
                assert!(pt.y >= GRADE - 0.012 && pt.y <= PATIO + 1e-5);
            }
        }
        for plant in plants {
            for delta in [
                Vec2::ZERO,
                Vec2::X * 0.04,
                Vec2::Y * 0.04,
                -Vec2::X * 0.04,
                -Vec2::Y * 0.04,
            ] {
                let h = hits(&a, plant.position.xz() + delta);
                assert!(
                    h.first().is_some_and(
                        |(y, s)| *s == Surface::Soil && (y - plant.position.y).abs() < 1e-4
                    ),
                    "seed {seed}, {h:?}"
                );
            }
            roots += 1;
        }
    }
    assert_eq!(profiles.len(), 2);
    assert!(roots > 150);
}

#[test]
fn site_grade_has_a_continuous_metric_chart_and_distinct_legacy_finish() {
    let mut scene = scene(618);
    let district = District::sample(scene.seed);
    let cover = Cover::site(scene.seed, district.building_fraction);
    let key = (cover.surface(), cover.label("floor"));
    let mut a = Assembly::default();
    grade(&mut a, &scene, &[], &district);
    let g = &a.parts[&key];
    let mut caps = 0;
    for ((p, n), uv) in g.positions.iter().zip(&g.normals).zip(&g.uvs) {
        if n[1] > 0.99 {
            assert_eq!(*uv, [p[0], -p[2]]);
            caps += 1;
        }
    }
    assert!(caps >= 16);
    scene.generator_version = OPEN_EDGE_VERSION - 1;
    let mut blocks = Assembly::default();
    grade(&mut blocks, &scene, &[], &district);
    assert!(check(&a) < check(&blocks));
    scene.generator_version = VERSION - 1;
    let mut legacy = Assembly::default();
    grade(&mut legacy, &scene, &[], &district);
    assert!(!legacy.parts.contains_key(&key));
    assert_eq!(check(&legacy), check(&blocks));
}
