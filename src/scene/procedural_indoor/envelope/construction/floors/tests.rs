use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, layout::IndoorLayout};

#[test]
fn courtyard_inlays_share_each_paving_edge_across_material_batches() {
    use crate::scene::procedural_indoor::envelope::courtyard::ground::GardenField;
    let mut cases = 0;
    let mut edging = 0;
    let mut soft = 0;
    let mut peak = 0;
    // These oblique views previously returned sky 4-10 m below the floor
    // through isolated samples on a path or field T-junction.
    for seed in [118, 279, 190, 23, 480, 12].into_iter().chain(512..768) {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let roof = s.envelope.as_ref().unwrap().courtyard.unwrap();
        let Some(field) = GardenField::sample(&s, &roof) else {
            continue;
        };
        let mut a = Assembly::default();
        garden_top(&mut a, &s, &field);
        if !field.cover.is_paving() {
            soft += 1;
            edging += usize::from(a.parts.len() == 3);
        }
        seams::assert_closed_top(&a, s.room_size);
        let mut area = 0.;
        let mut n = 0;
        for g in a.parts.values() {
            for (&uv, &[x, y, z]) in g.uvs.iter().zip(&g.positions) {
                assert_eq!(y, 0.);
                assert!((Vec2::from(uv) - Vec2::new(x, -z)).length() < 1e-4);
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]).as_dvec3());
                let cross = (b - a).cross(c - a).y;
                assert!(cross > 0., "seed {seed}: {a} {b} {c}");
                area += cross * 0.5;
                n += 1;
            }
        }
        assert!((area - s.room_size.xz().as_dvec2().element_product()).abs() < 0.0005);
        peak = peak.max(n);
        cases += 1;
    }
    eprintln!(
        "courtyard closed tops: {cases} cases, peak {peak} triangles, edging {edging}/{soft}"
    );
    assert!(cases > 150 && peak < 1000);
    assert!(edging > 20 && edging + 12 < soft);
}

#[test]
fn recessed_stair_and_solid_returns_agree_with_floor_rays_and_materials() {
    // Exercise an actual narrow flight, including the partial junction where
    // one side of a wide landing meets both a tread and the upper floor.
    let mut room = (30020..30090)
        .map(|seed| {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap()
        })
        .find(|room| {
            let e = room.envelope.as_ref().unwrap();
            let Some(s) = &e.step_installation else {
                return false;
            };
            let bay = &e.floor_patches[0];
            let edge = s.walk_edges.last().unwrap();
            let across = 1 - s.run_axis.index();
            bay.height < 0.
                && bay.max[across] - bay.min[across] > edge.span_m.y - edge.span_m.x + 0.40
        })
        .expect("recess with a narrow stair");
    let e = room.envelope.as_mut().unwrap();
    let s = e.step_installation.as_mut().unwrap();
    s.riser_surface = Surface::Wood;
    s.retaining_surface = Some(Surface::Concrete);
    s.nosing = StepNosing::MetalWithInsert;
    let k = s.run_axis.index();
    let edge = *s.walk_edges.last().unwrap();
    let e = room.envelope.as_ref().unwrap();
    let bay = &e.floor_patches[0];
    let mut assembly = Assembly::default();
    build(&mut assembly, e, &room);
    let faces: Vec<_> = assembly
        .parts
        .iter()
        .flat_map(|((surface, label), part)| {
            part.indices.as_chunks::<3>().0.iter().map(|v| {
                (
                    v.map(|i| Vec3::from_array(part.positions[i as usize])),
                    *surface,
                    label.as_str(),
                )
            })
        })
        .collect();
    let hit = |origin, ray| {
        let (distance, material, mesh_class) = faces
            .iter()
            .filter_map(|(v, m, label)| Some((ray_triangle(origin, ray, *v)?, *m, *label)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let (oracle, class) = e
            .ray_hit(room.room_size, room.door_x, 1., 2., origin, ray)
            .unwrap();
        assert_eq!(class, "floor");
        assert_eq!(mesh_class, class);
        assert!((distance - oracle).abs() < 5e-5);
        (distance, material)
    };
    let mut uphill = Vec2::ZERO;
    uphill[k] = (edge.coordinate_m - (bay.min[k] + bay.max[k]) * 0.5).signum();
    let shoulder = if edge.span_m.x - bay.min[1 - k] > 0.30 {
        (edge.span_m.x + bay.min[1 - k]) * 0.5
    } else {
        (edge.span_m.y + bay.max[1 - k]) * 0.5
    };
    let middle = edge.span_m.x.lerp(edge.span_m.y, 0.43);
    for (across, face) in [(shoulder, Surface::Concrete), (middle, Surface::Wood)] {
        let mut at = Vec2::ZERO;
        at[1 - k] = across;
        at[k] = edge.coordinate_m;
        // Lower side looks at the actual vertical face below the edge trim.
        let origin = (at - uphill * 0.13).extend(bay.height + 0.035).xzy();
        assert_eq!(hit(origin, uphill.extend(0.).xzy()).1, face);
        for point in [-0.12, 0.018, 0.13, 0.46, 0.83].map(|run| at + uphill * run) {
            let origin = point.extend(1.8).xzy();
            let (d, _) = hit(origin, Vec3::NEG_Y);
            assert!((origin.y - d - e.floor_height(point)).abs() < 5e-5);
        }
        let above = at + uphill * 0.13;
        assert_eq!(e.floor_height(above) == 0., across == shoulder);
        // A low optical path can pass above the tread, but cannot enter the
        // solid return at the same elevation. Furniture cannot bridge either lip.
        let eye = (at - uphill * 0.21).extend(-0.05).xzy();
        assert_eq!(
            e.segment_clear(room.room_size, eye, above.extend(eye.y).xzy(), 0.03),
            across == middle
        );
        let pad = Vec2::splat(0.08);
        assert!(!e.support_clear(
            (at - pad).extend(bay.height).xzy(),
            (at + pad).extend(0.7).xzy()
        ));
    }
}

#[test]
fn exterior_apron_leaves_the_sunken_landing_and_flight_open() {
    // Measured outline from workshop 75153. The former apron extruded a
    // diagonal between the far-right wall and the notch through this flight.
    let footprint = [
        [-3.4389687, -2.8461258],
        [3.3975334, -2.8461258],
        [3.5502717, 2.8461258],
        [-3.5502717, 2.8461258],
        [-3.5315988, 1.8911521],
        [-2.8979707, 1.6437134],
        [-2.851679, -0.72373456],
        [-3.4751499, -0.995754],
    ]
    .map(Vec2::from_array);
    let half = Vec2::new(3.5502717, 2.8461258) + Vec2::splat(0.25);
    let mut g = Geometry::default();
    exterior_apron(&mut g, &footprint, half, true);

    let mut areas = [0.; 3]; // top, underside, vertical returns
    for ids in g.indices.as_chunks::<3>().0 {
        let v = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
        // Clip the projected triangle, including edge-on faces. An area-only
        // check misses a vertical sheet several metres long.
        assert!(
            polygon::clip_box(
                &v.map(|p| p.xz()),
                Vec2::new(-1.32, -1.87),
                Vec2::new(2.47, 0.24),
            )
            .is_empty(),
            "exterior face inside the floor cutout: {v:?}"
        );
        let cross = (v[1] - v[0]).cross(v[2] - v[0]);
        let side = if cross.y > 0. {
            0
        } else if cross.y < 0. {
            1
        } else {
            2
        };
        areas[side] += f64::from(cross.length()) * 0.5;
    }
    let cap = f64::from(4. * half.x * half.y - polygon::area(&footprint));
    let perimeter = polygon::edges(&footprint)
        .map(|(a, b)| a.distance(b))
        .sum::<f32>();
    let sides = 0.16 * f64::from(perimeter + 4. * half.element_sum());
    for (built, expected) in areas.into_iter().zip([cap, cap, sides]) {
        assert!((built - expected).abs() < 1e-5, "{built} != {expected}");
    }
}

#[test]
fn foundation_meets_grade_around_the_occupied_adjoining_footprint() {
    use crate::scene::procedural_indoor::layout::{
        AdjoiningAlcove, AdjoiningReturn, AdjoiningSpace,
    };
    let mut room =
        IndoorManifest::generate_with_humans(491, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap();
    let half = room.room_size.xz() * 0.5;
    for kind in 0..4 {
        room.adjoining = Some(AdjoiningSpace {
            depth_m: 2.7,
            side_return: (kind == 1 || kind == 2).then_some(AdjoiningReturn {
                split_x_m: 0.4,
                positive_x: kind == 2,
                extra_depth_m: 1.3,
            }),
            alcove: (kind == 3).then_some(AdjoiningAlcove {
                min_x_m: -0.8,
                max_x_m: 1.2,
                extra_depth_m: 1.7,
            }),
            ..default()
        });
        let bay = room.adjoining_space();
        let mut g = Geometry::default();
        adjoining_apron(&mut g, &room, 0.5);
        for i in 0..27 {
            let frac = (i as f32 + 0.38) / 27.;
            let x = (-half.x - 0.5).lerp(half.x + 0.5, frac);
            for j in 0..18 {
                let z = half.y + 0.5 + (j as f32 + 0.39) / 18. * bay.max_depth();
                let at = Vec3::new(x, 1., z);
                let hits = g
                    .indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|ids| {
                        ray_triangle(
                            at,
                            Vec3::NEG_Y,
                            ids.map(|k| Vec3::from_array(g.positions[k as usize])),
                        )
                        .is_some()
                    })
                    .count();
                let side = x.abs() > half.x && z < half.y + bay.depth_over(x, x);
                let (left, right) = bay.step_limits();
                let end = z > half.y + bay.max_depth()
                    && x > left.unwrap_or(-half.x - 0.5)
                    && x < right.unwrap_or(half.x + 0.5);
                assert_eq!(hits, usize::from(side || end), "{kind} at {at}");
            }
        }
    }
}

#[test]
fn courtyard_fields_partition_the_floor_once_and_keep_walks_and_diners_on_paving() {
    use crate::scene::procedural_indoor::envelope::courtyard::{
        ground::GardenField, TERRACE_VERSION,
    };
    use crate::scene::procedural_indoor::layout::ObjectKind;
    use std::collections::BTreeMap;
    let mut schemes = BTreeMap::new();
    let mut most_tiles = 0;
    for seed in 0..96 {
        let room = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            [0., 0.65, 1.][seed as usize % 3],
            0,
            0.,
        )
        .unwrap();
        let e = room.envelope.as_ref().unwrap();
        let roof = e.courtyard.as_ref().unwrap();
        let mut prior = room.clone();
        prior.generator_version = TERRACE_VERSION - 1;
        assert!(GardenField::sample(&prior, roof).is_none());
        let Some(field) = GardenField::sample(&room, roof) else {
            *schemes.entry("Paving".to_string()).or_insert(0) += 1;
            continue;
        };
        let mut pieces: Vec<([Vec2; 4], Rect, bool)> = Vec::new();
        let program = &room.functional_programs()[0];
        field.tiles(&room, |poly, is_field| {
            // Upward world-space winding is clockwise in the X/Z plane.
            let area = -polygon::area(&poly);
            assert!(area > 0., "seed {seed} degenerate patch {poly:?}");
            let bounds = Rect::from_corners(
                poly.into_iter().reduce(Vec2::min).unwrap(),
                poly.into_iter().reduce(Vec2::max).unwrap(),
            );
            for &(other, box2, _) in &pieces {
                if bounds.intersect(box2).is_empty() {
                    continue;
                }
                let mut overlap = poly.to_vec();
                for (a, b) in polygon::edges(&other) {
                    let n = (a - b).perp();
                    if n != Vec2::ZERO {
                        overlap = polygon::clip(&overlap, n, n.dot(a));
                    }
                }
                assert!(
                    polygon::area(&overlap).abs() < 0.00003,
                    "seed {seed}, overlapping ground patches"
                );
            }
            if is_field && !field.cover.is_paving() {
                let clear =
                    |lo, hi| polygon::area(&polygon::clip_box(&poly, lo, hi)).abs() < 0.00001;
                for r in &program.reservations {
                    assert!(clear(r.min, r.max));
                }
                for &id in &program.members {
                    let o = &room.objects[id];
                    if o.kind == ObjectKind::Table
                        || (matches!(o.kind, ObjectKind::Bench | ObjectKind::Chair)
                            && o.interaction_target.is_some())
                    {
                        let (lo, hi) = o.bounds();
                        assert!(clear(lo.xz(), hi.xz()));
                    }
                }
            }
            pieces.push((poly, bounds, is_field));
        });
        most_tiles = most_tiles.max(pieces.len());
        let area: f32 = pieces.iter().map(|(p, _, _)| -polygon::area(p)).sum();
        assert!((area - room.room_size.x * room.room_size.z).abs() < 0.001);
        let field_area: f32 = pieces
            .iter()
            .filter(|(_, _, field)| *field)
            .map(|(p, _, _)| -polygon::area(p))
            .sum();
        let mut a = Assembly::default();
        build(&mut a, e, &room);
        let mut top_area = 0.;
        let mut actual_field = 0.;
        let mut rim_area = 0.;
        for ((surface, label), g) in &a.parts {
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let normal = (b - a).cross(c - a);
                if normal.y <= 0. || [a.y, b.y, c.y] != [0.; 3] {
                    continue;
                }
                let area = normal.y * 0.5;
                top_area += area;
                if *label == field.cover.label("floor") {
                    assert_eq!(*surface, field.cover.surface());
                    actual_field += area;
                } else if label != "floor" {
                    use crate::scene::procedural_indoor::materials::{exterior, finish_slot};
                    assert!(!field.cover.is_paving() && label.starts_with("floor#"));
                    assert!(exterior::supports(
                        *surface,
                        finish_slot(*surface, label).unwrap()
                    ));
                    rim_area += area;
                }
            }
        }
        assert!((top_area - area).abs() < 0.001);
        assert!((actual_field + rim_area - field_area).abs() < 0.001);
        assert!(rim_area == 0. || rim_area < actual_field, "seed {seed}");
        let mut legacy = room.clone();
        legacy.generator_version = TERRACE_VERSION;
        let old = GardenField::sample(&legacy, roof).unwrap();
        assert_eq!(old.cover, field.cover);
        old.tiles(&legacy, |p, _| {
            assert!(p[0].y == p[1].y && p[1].x == p[2].x && p[2].y == p[3].y && p[3].x == p[0].x)
        });
        let name = if field_area > 0. {
            format!("{:?}", field.cover)
        } else {
            "Paving".into()
        };
        *schemes.entry(name).or_insert(0) += 1;
    }
    eprintln!("96 courtyard ground finishes {schemes:?}, maximum {most_tiles} flat tiles");
    assert_eq!(schemes.len(), 6);
    assert!(
        most_tiles <= 240,
        "excessive field tessellation: {most_tiles}"
    );
}

#[test]
fn workshop_floor_replaces_carpet_once_inside_the_working_bay() {
    use crate::scene::procedural_indoor::materials::flooring::refit::finish_workshop_floors;
    let mut scene = [
        910115, 910118, 910143, 910201, 910287, 910346, 910401, 910442,
    ]
    .into_iter()
    .map(|s| IndoorManifest::generate(s, IndoorLayout::Mixed, 0.65, 0).unwrap())
    .find(|s| {
        !s.program.as_ref().unwrap().workshop_floor_zones.is_empty()
            && s.envelope.as_ref().unwrap().floor_patches.is_empty()
    })
    .unwrap();
    let zones = scene.program.as_ref().unwrap().workshop_floor_zones.clone();
    finish_workshop_floors(&mut scene);
    let program = scene.program.as_ref().unwrap();
    assert_eq!(program.workshop_floor_zones, zones);
    assert_eq!(scene.floor_style, 1);
    let topology = scene.room_topology();
    let design_area: f32 = zones
        .iter()
        .map(|id| {
            topology
                .regions
                .iter()
                .find(|r| r.zone == *id)
                .unwrap()
                .area_m2
        })
        .sum();
    let built = super::super::build(&scene);
    let area = |g: &Geometry| {
        g.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = |i| Vec3::from_array(g.positions[t[i] as usize]);
                ((p(1) - p(0)).cross(p(2) - p(0)).y * 0.5).max(0.)
            })
            .sum::<f32>()
    };
    let hard = &built.parts[&(Surface::Concrete, "floor".into())];
    assert!((area(hard) - design_area).abs() < 0.005);
    for triangle in hard.indices.as_chunks::<3>().0 {
        let center = triangle
            .iter()
            .map(|&i| Vec3::from_array(hard.positions[i as usize]))
            .sum::<Vec3>()
            / 3.;
        assert!(zones.iter().any(|&i| {
            let z = &program.zones[i];
            center.xz().cmpge(z.min - 1e-5).all() && center.xz().cmple(z.max + 1e-5).all()
        }));
        assert!((center.y - scene.floor_height(center.xz())).abs() < 1e-5);
    }
    let mut original = scene.clone();
    original
        .program
        .as_mut()
        .unwrap()
        .workshop_floor_zones
        .clear();
    let original = super::super::build(&original);
    let key = (Surface::Floor, "floor".to_string());
    assert!((area(&original.parts[&key]) - area(&built.parts[&key]) - area(hard)).abs() < 0.005);
}

#[test]
fn enclosed_floor_refit_replaces_exactly_its_region_at_the_original_elevation() {
    use crate::scene::procedural_indoor::{
        layout::IndoorLayout, materials::flooring::refit::FloorRefit, objects::part_label,
    };
    for seed in [910004, 910005, 910011] {
        let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 0).unwrap();
        let program = scene.program.as_ref().unwrap();
        let fit = program.floor_refit.unwrap();
        let zone = &program.zones[fit.zone];
        let mut original = scene.clone();
        original.program.as_mut().unwrap().floor_refit = None;
        let floor_area = |g: &Geometry| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| {
                    let p = |i| Vec3::from_array(g.positions[tri[i] as usize]);
                    if (0..3).any(|i| p(i).y.abs() > 0.00001) {
                        return 0.;
                    }
                    ((p(1) - p(0)).cross(p(2) - p(0)).y * 0.5).max(0.)
                })
                .sum::<f32>()
        };
        let bare = super::super::build(&original);
        let base_area = floor_area(&bare.parts[&(Surface::Floor, "floor".into())]);
        let built = super::super::build(&scene);
        let patch = &built.parts[&(fit.surface, FloorRefit::LABEL.into())];
        let retained = &built.parts[&(Surface::Floor, "floor".into())];
        let area = floor_area(patch);
        assert_eq!(part_label(FloorRefit::LABEL), "floor");
        assert!(area > 1. && (area + floor_area(retained) - base_area).abs() < 0.003);
        for (xyz, uv) in patch.positions.iter().zip(&patch.uvs) {
            let p = Vec3::from_array(*xyz);
            assert!(
                p.y.abs() < 1e-5
                    && p.xz().cmpge(zone.min - 0.0001).all()
                    && p.xz().cmple(zone.max + 0.0001).all()
            );
            assert!(Vec2::from_array(*uv)
                .abs_diff_eq(fit.mapping().transform_point2(Vec2::new(p.x, -p.z)), 0.0001));
        }
        let json = serde_json::to_value(&original).unwrap();
        assert!(json["program"].get("floor_refit").is_none());
        let mut invalid = scene.clone();
        invalid
            .program
            .as_mut()
            .unwrap()
            .floor_refit
            .as_mut()
            .unwrap()
            .zone = usize::MAX;
        assert!(invalid
            .program
            .as_ref()
            .unwrap()
            .validate(&invalid)
            .is_err());
    }
}

#[test]
fn courtyard_corner_at_a_path_crossing_is_one_vertex_without_losing_area() {
    let mut room =
        IndoorManifest::generate_with_humans(467257, IndoorLayout::Courtyard, 0.32, 0, 0.25)
            .unwrap();
    let check = |scene: &IndoorManifest| {
        let mut a = Assembly::default();
        build(&mut a, scene.envelope.as_ref().unwrap(), scene);
        let mut area = 0_f64;
        let mut collapsed = 0;
        for g in a.parts.values() {
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                if [a.y, b.y, c.y] != [0.; 3] {
                    continue;
                }
                let n = (b - a).cross(c - a);
                collapsed += usize::from(n.length_squared() < 1e-20);
                area += 0.5 * f64::from(n.y.max(0.));
            }
        }
        (area, collapsed)
    };
    let (area, collapsed) = check(&room);
    assert_eq!(collapsed, 0);
    assert!((area - f64::from(room.room_size.x * room.room_size.z)).abs() < 0.0001);
    // Recreate the numerical regression independently of today's site
    // dimensions and furniture. The third entrance strip cuts through the
    // border exactly at a station of the oval in the original 467257 lot.
    use crate::scene::procedural_indoor::envelope::courtyard::CourtyardRoof;
    room.room_size = Vec3::new(10.821331, 3.7383657, 16.320765);
    room.generator_version = 467;
    let roof = CourtyardRoof::sample(room.seed, room.room_size, room.generator_version);
    room.envelope.as_mut().unwrap().courtyard = Some(roof);
    let p = &mut room.assembly_diagnostics.programs[0];
    p.members.clear();
    p.reservations.truncate(3);
    for (path, (a, b)) in p.reservations.iter_mut().zip([
        (Vec2::new(2.142457, 6.760382), Vec2::new(3.142457, 8.070382)),
        (
            Vec2::new(0.22413605, 6.760382),
            Vec2::new(3.142457, 7.760382),
        ),
        (
            Vec2::new(0.22413605, -1.5274878),
            Vec2::new(1.2241361, 7.760382),
        ),
    ]) {
        path.min = a;
        path.max = b;
    }
    let (area, collapsed) = check(&room);
    assert_eq!(collapsed, 0);
    assert!((area - f64::from(room.room_size.x * room.room_size.z)).abs() < 0.0001);
    room.generator_version = 466;
    let (previous, prior_defects) = check(&room);
    assert_eq!(prior_defects, 1);
    assert!((area - previous).abs() < 0.00001);
}
