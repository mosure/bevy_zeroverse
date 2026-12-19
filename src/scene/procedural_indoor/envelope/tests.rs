use super::*;
use crate::scene::procedural_indoor::{layout::IndoorLayout, validation};

#[test]
fn furniture_ceiling_minimum_includes_soffits_between_point_samples() {
    let scene = IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let mut envelope = scene.envelope.unwrap();
    let size = Vec3::new(8., 4., 10.);
    let lo = Vec2::splat(-1.);
    let hi = Vec2::ONE;
    envelope.ceiling_drop = Vec2::ZERO;
    // Cross the middle; miss both corners and centre; fit wholly inside the
    // footprint; touch its boundary; miss it; lie above the structural roof.
    for (min, max, height, expected) in [
        (Vec2::new(-0.08, -2.), Vec2::new(0.08, 2.), 2.6, 2.6),
        (Vec2::new(0.3, -2.), Vec2::new(0.5, 2.), 2.6, 2.6),
        (Vec2::splat(0.1), Vec2::splat(0.2), 2.3, 2.3),
        (Vec2::new(1., -0.5), Vec2::new(1.2, 0.5), 2.7, 2.7),
        (Vec2::splat(2.), Vec2::splat(3.), 2.3, 4.),
        (Vec2::splat(-2.), Vec2::splat(2.), 5., 4.),
    ] {
        envelope.soffits = vec![FloorPatch { min, max, height }];
        assert_eq!(envelope.minimum_ceiling_height(size, lo, hi), expected);
    }
    envelope.soffits.clear();
    envelope.ceiling_drop = Vec2::new(1., -0.5);
    let minimum = envelope.minimum_ceiling_height(size, Vec2::new(-1., 2.), Vec2::new(2., 3.));
    assert!((minimum - 3.1).abs() < 1e-6, "{minimum}");
}

#[test]
fn thin_polygons_preserve_area_at_different_scales_and_windings() {
    // The former 1e-7/1e-6 predicates disagree on the h=2^-23 rectangle.
    // Include concave slivers, not just a convex fan-triangulation shortcut.
    for exponent in -25..=5 {
        let h = 2_f32.powi(exponent);
        for (outline, expected) in [
            (vec![(0., 0.), (4., 0.), (4., h), (0., h)], 4. * h as f64),
            (
                vec![
                    (0., 0.),
                    (4., 0.),
                    (4., 2. * h),
                    (3., 2. * h),
                    (3., h),
                    (1., h),
                    (1., 2. * h),
                    (0., 2. * h),
                ],
                6. * h as f64,
            ),
        ] {
            for scale in [1. / 256., 1., 256.] {
                for reversed in [false, true] {
                    for start in 0..outline.len() {
                        let mut p: Vec<_> = outline
                            .iter()
                            .map(|&(x, y)| Vec2::new(x - 5., y + h * 8.) * scale)
                            .collect();
                        p.rotate_left(start);
                        if reversed {
                            p.reverse();
                        }
                        let triangles = polygon::triangles(&p);
                        assert_eq!(triangles.len(), p.len() - 2, "{p:?}");
                        let mut total = 0.;
                        for t in triangles {
                            let [a, b, c] = t.map(|p| p.as_dvec2());
                            let area = (b - a).perp_dot(c - a) * 0.5;
                            assert!(area > 0., "non-positive triangle {t:?}");
                            total += area;
                        }
                        let expected = expected * (scale as f64).powi(2);
                        assert!(
                            (total - expected).abs() <= expected * 1e-12,
                            "{p:?}: {total} != {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn triangulation_handles_closing_duplicates_collinear_runs_and_degeneracy() {
    let p = [
        Vec2::ZERO,
        Vec2::X,
        Vec2::X * 2.,
        Vec2::new(2., 1.),
        Vec2::Y,
        Vec2::ZERO,
    ];
    let triangles = polygon::triangles(&p);
    assert_eq!(triangles.len(), 2);
    assert!((triangles.iter().map(|t| polygon::area(t)).sum::<f32>() - 2.).abs() < 1e-6);
    for p in [
        vec![],
        vec![Vec2::ZERO; 4],
        vec![Vec2::ZERO, Vec2::X, Vec2::X * 2.],
        vec![Vec2::ZERO, Vec2::X, Vec2::splat(f32::NAN)],
    ] {
        assert!(polygon::triangles(&p).is_empty());
    }
}

#[test]
fn convex_clipping_preserves_submicrometre_widths() {
    let h = 2_f32.powi(-24);
    let p = [
        Vec2::new(-2., 0.),
        Vec2::new(2., 0.),
        Vec2::new(2., h),
        Vec2::new(-2., h),
    ];
    let clipped = polygon::clip(&p, Vec2::Y, h * 0.5);
    assert_eq!(clipped.len(), 4);
    let triangles = polygon::triangles(&clipped);
    assert_eq!(triangles.len(), 2);
    assert_eq!(
        triangles.iter().map(|t| polygon::area(t)).sum::<f32>(),
        h * 2.
    );
}

#[test]
fn seed_202_constructs_complete_valid_geometry() {
    let scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
    let geometry = validation::validate_geometry(&scene).unwrap();
    assert!(geometry.triangles > 0);
    assert!(geometry.semantic_triangles["floor"] > 0);
}

#[test]
fn seed_1013005_constructs_valid_clipped_glazing() {
    let scene = IndoorManifest::generate_with_humans(1_013_005, IndoorLayout::Mixed, 0.65, 0, 0.25)
        .unwrap();
    let geometry = validation::validate_geometry(&scene).unwrap();
    assert!(geometry.semantic_triangles["window"] > 0);
}

#[test]
fn shaped_columns_match_the_collision_radius_and_sloping_roof() {
    let mut scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    for seed in 0..64 {
        let profile = ColumnProfile::sample(seed, 0);
        profile.validate().unwrap();
        let e = scene.envelope.as_mut().unwrap();
        e.pillars = vec![Pillar {
            center: Vec2::ZERO,
            radius: 0.22,
            sides: 24,
            profile: Some(profile),
        }];
        e.ceiling_drop = Vec2::new(0.7, -0.5);
        let a = construction::build(&scene);
        for ((_, label), g) in &a.parts {
            if label != "other_structure" {
                continue;
            }
            for v in &g.positions {
                let v = Vec3::from_array(*v);
                assert!(v.xz().length() <= 0.245 + 1e-5, "collision radius: {v:?}");
                assert!(
                    v.y <= scene
                        .envelope
                        .as_ref()
                        .unwrap()
                        .ceiling_height(scene.room_size, v.xz())
                        + 1e-5
                );
            }
        }
        validation::validate_geometry(&scene).unwrap();
        let replay: EnvelopeProgram =
            serde_json::from_str(&serde_json::to_string(scene.envelope.as_ref().unwrap()).unwrap())
                .unwrap();
        assert_eq!(&replay, scene.envelope.as_ref().unwrap());
    }
    let old: Pillar =
        serde_json::from_str(r#"{"center":[0.0,0.0],"radius":0.2,"sides":4}"#).unwrap();
    assert!(old.profile.is_none());
    let mut invalid = ColumnProfile::sample(0, 0);
    invalid.aspect = f32::NAN;
    assert!(invalid.validate().is_err());
}

#[test]
fn bracket_anchors_meet_rendered_tapered_column_skin_including_recessed_joints() {
    let mut scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    for (seed, sides) in (0..8).flat_map(|seed| [4, 24, 32].map(|sides| (seed, sides))) {
        let e = scene.envelope.as_mut().unwrap();
        e.ceiling_drop = Vec2::new(0.7, -0.5);
        e.pillars = vec![Pillar {
            center: Vec2::ZERO,
            radius: 0.29,
            sides,
            profile: Some(ColumnProfile::sample(seed, 0)),
        }];
        let assembly = construction::build(&scene);
        let e = scene.envelope.as_ref().unwrap();
        let p = &e.pillars[0];
        for y in [1.36, 1.97, 2.48] {
            for side in 0..4 {
                let (face, normal) = p.mounting_face(e, scene.room_size, side, y).unwrap();
                let n = Vec3::new(normal.x, 0., normal.y);
                // Offset sideways from the shared polygon vertex to hit a face interior.
                let origin = Vec3::new(face.x, y, face.y) + n * 0.02 + n.cross(Vec3::Y) * 0.0005;
                let hit = assembly
                    .parts
                    .iter()
                    .filter(|((_, label), _)| label == "other_structure")
                    .flat_map(|(_, g)| {
                        g.indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(move |indices| {
                                ray_triangle(
                                    origin,
                                    -n,
                                    indices.map(|i| Vec3::from_array(g.positions[i as usize])),
                                )
                            })
                    })
                    .min_by(f32::total_cmp)
                    .unwrap();
                assert!(
                    (0.0195..0.026).contains(&hit),
                    "stock {seed}, {sides} sides, face {side}, height {y}: {hit}"
                );
            }
        }
    }
}

#[test]
fn roof_clipping_keeps_bevel_intersections_inside_the_source_triangle_bounds() {
    use crate::scene::procedural_indoor::{
        geometry::Geometry, materials::Surface, objects::Assembly,
    };
    // The second roof intersection used to round left of ALL source vertices,
    // creating an inverted fan triangle instead of a collapsed float32 edge.
    let positions = [
        Vec3::new(-4.7753034, 0.6803348, 2.1882942),
        Vec3::new(-4.775596, 0.6803348, 2.1890013),
        Vec3::new(-4.775596, 3.7681258, 2.1890013),
    ];
    let normals = [Vec3::new(-0.7071022, 0., -0.70711136), -Vec3::X, -Vec3::X];
    let uvs = [
        [0., 3.088791],
        [0.0010000002, 3.088791],
        [0.0010000002, 0.0010000467],
    ];
    for scale in [1. / 64., 1., 32.] {
        let size = Vec3::new(13.436966, 4.199328, 14.30445) * scale;
        let envelope = EnvelopeProgram {
            courtyard: None,
            wall_thickness_m: None,
            soffits: vec![],
            step_installation: None,
            tier_guard: None,
            ceiling_drop: Vec2::new(0.819709, 0.47927946) * scale,
            footprint: vec![],
            floor_patches: vec![],
            pillars: vec![],
            mezzanine: None,
            walls: vec![],
        };
        let points = positions.map(|p| p * scale);
        let lo = points
            .into_iter()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min);
        let hi = points
            .into_iter()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
        let mut reference_vertices = None;
        for reverse in [false, true] {
            for start in 0..3 {
                let mut order = [0_u32, 1, 2];
                order.rotate_left(start);
                if reverse {
                    order.reverse();
                }
                let mut assembly = Assembly::default();
                *assembly.part(Surface::GlassInterior, "window") = Geometry {
                    positions: points.map(|p| p.to_array()).to_vec(),
                    normals: normals
                        .map(|n| (if reverse { -n } else { n }).to_array())
                        .to_vec(),
                    uvs: uvs.to_vec(),
                    indices: order.to_vec(),
                };
                construction::clip_roof(&mut assembly, &envelope, size);
                let g = &assembly.parts[&(Surface::GlassInterior, "window".into())];
                assert!(!g.indices.is_empty());
                for p in &g.positions {
                    let p = Vec3::from(*p);
                    assert!(
                        p.cmpge(lo).all() && p.cmple(hi).all(),
                        "intersection escaped source: {p:?}"
                    );
                    assert!(p.y <= envelope.ceiling_height(size, p.xz()) + 1e-6 * scale);
                }
                assert!(g
                    .normals
                    .iter()
                    .all(|&n| (Vec3::from(n).length() - 1.).abs() < 1e-6));
                assert!(g.uvs.iter().all(|&uv| (0.0..=uvs[1][0]).contains(&uv[0])
                    && (uvs[2][1]..=uvs[0][1]).contains(&uv[1])));
                let mut area = 0.;
                for tri in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]).as_dvec3());
                    let n = (b - a).cross(c - a);
                    let shading = tri
                        .iter()
                        .map(|&i| Vec3::from(g.normals[i as usize]).as_dvec3())
                        .sum::<bevy::math::DVec3>();
                    assert!(n.dot(shading) > 0., "inverted clipped bevel");
                    area += n.length() * 0.5;
                }
                let [a, b, c] = points.map(|p| p.as_dvec3());
                let distances = points
                    .map(|p| f64::from(envelope.ceiling_height(size, p.xz())) - f64::from(p.y));
                let removed_fraction = distances[2].powi(2)
                    / ((distances[0] - distances[2]) * (distances[1] - distances[2]));
                let expected = (b - a).cross(c - a).length() * 0.5 * (1. - removed_fraction);
                assert!(
                    (area - expected).abs() < expected * 0.002,
                    "clipped surface coverage changed"
                );
                let vertices = g
                    .positions
                    .iter()
                    .map(|p| p.map(f32::to_bits))
                    .collect::<std::collections::BTreeSet<_>>();
                if let Some(reference) = &reference_vertices {
                    assert_eq!(
                        &vertices, reference,
                        "edge direction changed intersection bits"
                    );
                } else {
                    reference_vertices = Some(vertices);
                }
            }
        }
    }
}

#[test]
fn consecutive_envelopes_and_clipped_exteriors_have_complete_triangulations() {
    for seed in (0..512).chain(1_012_750..1_013_262) {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
        let e = scene.envelope.as_ref().unwrap();
        let exterior = polygon::outside(
            &e.footprint,
            -scene.room_size.xz() * 0.5 - Vec2::splat(0.25),
            scene.room_size.xz() * 0.5 + Vec2::splat(0.25),
        );
        let box_area = (scene.room_size.x as f64 + 0.5) * (scene.room_size.z as f64 + 0.5);
        let exterior_area: f64 = exterior.iter().map(|p| polygon::area(p) as f64).sum();
        assert!(
            (exterior_area + polygon::area(&e.footprint) as f64 - box_area).abs() < box_area * 1e-6,
            "outside coverage seed {seed}"
        );
        for p in std::iter::once(&e.footprint).chain(exterior.iter()) {
            let triangles = polygon::triangles(p);
            let area: f64 = triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|p| p.as_dvec2());
                    let area = (b - a).perp_dot(c - a) * 0.5;
                    assert!(area > 0., "seed {seed}: {t:?}");
                    area
                })
                .sum();
            let origin = p[0].as_dvec2();
            let expected: f64 = polygon::edges(p)
                .map(|(a, b)| (a.as_dvec2() - origin).perp_dot(b.as_dvec2() - origin) * 0.5)
                .sum();
            // Triangles may use different origins than the polygon area sum.
            // Bound cancellation by the polygon's size and operation count,
            // not its tiny final area or just one choice of origin's products.
            let magnitude = p
                .iter()
                .map(|v| (v.as_dvec2() - origin).length_squared())
                .fold(0., f64::max)
                * p.len() as f64;
            assert!(
                (area - expected).abs() <= 64. * f64::EPSILON * magnitude + expected.abs() * 1e-12,
                "seed {seed}: {area} != {expected}, {p:?}"
            );
        }
        let built = construction::build(&scene);
        assert!(!built.parts.is_empty(), "seed {seed}");
        for (_, mesh) in built.parts {
            assert!(
                mesh.positions.iter().flatten().all(|v| v.is_finite()),
                "seed {seed}"
            );
            assert!(
                mesh.normals
                    .iter()
                    .all(|n| (Vec3::from(*n).length() - 1.).abs() < 0.005),
                "seed {seed}"
            );
            assert!(
                mesh.indices
                    .iter()
                    .all(|&i| (i as usize) < mesh.positions.len()),
                "seed {seed}"
            );
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(mesh.positions[i as usize]));
                let normals: Vec3 = tri
                    .iter()
                    .map(|&i| Vec3::from(mesh.normals[i as usize]))
                    .sum();
                assert!(
                    (b - a).cross(c - a).dot(normals) >= -1e-6,
                    "inverted architecture triangle in seed {seed}: {a:?} {b:?} {c:?}"
                );
            }
        }
    }
}

#[test]
fn concave_notch_is_empty_and_sweeps_cannot_bridge_it() {
    let p = vec![
        Vec2::new(-4., -4.),
        Vec2::new(-1., -4.),
        Vec2::new(-1., -1.),
        Vec2::new(1., -1.),
        Vec2::new(1., -4.),
        Vec2::new(4., -4.),
        Vec2::new(4., 4.),
        Vec2::new(-4., 4.),
    ];
    polygon::validate(&p).unwrap();
    assert!(!polygon::contains(&p, Vec2::new(0., -2.), 0.));
    assert!(!polygon::segment_inside(
        &p,
        Vec2::new(-2., -2.),
        Vec2::new(2., -2.),
        0.1
    ));
    assert!(polygon::segment_inside(&p, Vec2::ZERO, Vec2::ZERO, 0.1));
    assert!(
        (polygon::triangles(&p)
            .iter()
            .map(|p| polygon::area(p))
            .sum::<f32>()
            - 58.)
            .abs()
            < 1e-4
    );
    let outside = polygon::outside(&p, Vec2::splat(-4.), Vec2::splat(4.));
    assert!((outside.iter().map(|p| polygon::area(p)).sum::<f32>() - 6.).abs() < 1e-4);
}

#[test]
fn architecture_program_replays_and_validates_consecutive_seeds() {
    let mut counts = [0usize; 6];
    // Mixed includes level service rooms and public programs with dedicated
    // floors. Exercise the less frequent recessed bays in the replay cohort too.
    for seed in 0..512 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
        let e = scene.envelope.as_ref().unwrap();
        e.validate(&scene)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        validation::validate_layout(&scene).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        assert_eq!(
            *e,
            serde_json::from_str::<EnvelopeProgram>(&serde_json::to_string(e).unwrap()).unwrap()
        );
        let other =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
        assert_eq!(e, other.envelope.as_ref().unwrap());
        counts[0] += usize::from(e.footprint.len() > 4);
        counts[1] += usize::from(e.ceiling_drop.length() > 0.01);
        counts[2] += usize::from(!e.pillars.is_empty());
        counts[3] += usize::from(e.floor_patches.iter().any(|p| p.height > 0.01));
        counts[4] += usize::from(e.minimum_floor() < -0.01);
        counts[5] += usize::from(e.mezzanine.is_some());
    }
    assert!(
        counts.iter().all(|&n| n >= 3),
        "feature coverage {counts:?}"
    );
}

pub(crate) fn ray_triangle(origin: Vec3, ray: Vec3, p: [Vec3; 3]) -> Option<f32> {
    // Independent double-precision oracle for clipped/thin triangles. In f32,
    // subtracting large world coordinates dominated submillimetre distances.
    let origin = origin.as_dvec3();
    let ray = ray.as_dvec3();
    let p = p.map(|p| p.as_dvec3());
    let e = p[1] - p[0];
    let f = p[2] - p[0];
    let h = ray.cross(f);
    let determinant = e.dot(h);
    if determinant.abs() < 1e-8 {
        return None;
    }
    let s = origin - p[0];
    let u = s.dot(h) / determinant;
    let q = s.cross(e);
    let v = ray.dot(q) / determinant;
    let t = f.dot(q) / determinant;
    (u >= -1e-8 && v >= -1e-8 && u + v <= 1.00000001 && t > 0.).then_some(t as f32)
}

#[test]
fn built_surfaces_match_floor_support_roof_and_apertures() {
    use crate::scene::procedural_indoor::{architecture, materials::Surface};
    let mut mezzanines = 0;
    for seed in 0..96 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let e = scene.envelope.as_ref().unwrap();
        e.validate(&scene).unwrap();
        let assembly = architecture::architecture(&scene);
        validation::validate_geometry(&scene).unwrap();
        let structural_boxes = e.structural_boxes(scene.room_size);
        for ((_, label), geometry) in &assembly.parts {
            if label == "other_structure" {
                for &v in &geometry.positions {
                    let v = Vec3::from(v);
                    assert!(
                        structural_boxes
                            .iter()
                            .any(|(lo, hi)| v.cmpge(*lo - Vec3::splat(1e-5)).all()
                                && v.cmple(*hi + Vec3::splat(1e-5)).all()),
                        "unbounded structural detail seed {seed}: {v:?}"
                    );
                }
            }
        }
        let raycast = |origin, direction, floor_only: bool| {
            assembly
                .parts
                .iter()
                .filter(|((_, label), _)| {
                    !label.ends_with("#exterior") && (!floor_only || label == "floor")
                })
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                        ray_triangle(
                            origin,
                            direction,
                            [t[0], t[1], t[2]].map(|i| Vec3::from(g.positions[i as usize])),
                        )
                    })
                })
                .min_by(f32::total_cmp)
        };
        for patch in &e.floor_patches {
            let p = (patch.min + patch.max) * 0.5;
            let hit = raycast(Vec3::new(p.x, patch.height + 0.05, p.y), Vec3::NEG_Y, true).unwrap();
            assert!((hit - 0.05).abs() < 1e-4, "floor seed {seed}: {hit}");
        }
        // A roof sample in each triangulated footprint piece must hit its real
        // underside, including the concave bays and oblique edges.
        for t in polygon::triangles(&e.footprint) {
            let p = (t[0] + t[1] + t[2]) / 3.;
            let h = if let Some(grid) = architecture::ceiling::CeilingGrid::for_scene(&scene) {
                // The structural shell follows the support faces and turns into
                // equipment pockets. Lamps and blades can lie below this shell.
                let socket = grid
                    .air_terminals
                    .iter()
                    .map(|v| v.cell)
                    .chain(grid.troffers.iter().map(|v| v.cell))
                    .any(|cell| {
                        let (lo, hi) = grid.cell_bounds(scene.room_size.xz(), cell);
                        p.cmpgt(lo + grid.tile.flange_width_m * 0.5).all()
                            && p.cmplt(hi - grid.tile.flange_width_m * 0.5).all()
                    });
                if socket {
                    scene.room_size.y + 0.095
                } else {
                    grid.mount_height(&scene, p)
                }
            } else {
                e.ceiling_height(scene.room_size, p)
            };
            // At narrow re-entrant corners a footprint triangle's centroid may
            // lie within a wall's thickness. Test the ceiling support surface
            // itself; an intervening wall cap is not the roof oracle. Exposed
            // ribs now occupy the 3 cm below the roof, so locate the roof hit
            // among intersections rather than assuming it is the first hit.
            let hit = assembly
                .parts
                .iter()
                .filter(|((_, label), _)| {
                    crate::scene::procedural_indoor::objects::part_label(label) == "ceiling"
                })
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                        ray_triangle(
                            Vec3::new(p.x, h - 0.03, p.y),
                            Vec3::Y,
                            [t[0], t[1], t[2]].map(|i| Vec3::from(g.positions[i as usize])),
                        )
                    })
                })
                .min_by(|a, b| (a - 0.03).abs().total_cmp(&(b - 0.03).abs()));
            if e.courtyard.is_some_and(|roof| roof.contains(p)) {
                assert!(
                    hit.is_none(),
                    "roof filled open courtyard at {p:?} for seed {seed}"
                );
                continue;
            }
            let hit = hit.expect("covered point must have a roof");
            assert!(
                (hit - 0.03).abs() < 1e-4,
                "roof seed {seed}: {hit}, p={p:?}, h={h}"
            );
        }
        for ((_, label), g) in &assembly.parts {
            if label != "floor" {
                continue;
            }
            for t in g.indices.as_chunks::<3>().0.iter() {
                let v = [t[0], t[1], t[2]].map(|i| Vec3::from(g.positions[i as usize]));
                if (v[1] - v[0]).cross(v[2] - v[0]).normalize_or_zero().y.abs() < 0.9 {
                    continue;
                }
                let p = (Vec3::from(g.positions[t[0] as usize])
                    + Vec3::from(g.positions[t[1] as usize])
                    + Vec3::from(g.positions[t[2] as usize]))
                    / 3.;
                assert!(
                    p.z >= scene.room_size.z * 0.5 - 1e-4
                        || polygon::contains(&e.footprint, p.xz(), 0.),
                    "floor filled courtyard at seed {seed}: {p:?}"
                );
            }
        }
        // Strip optional shades for this structural opening test. Rays through
        // actual panes must encounter glass, never an uncut wall behind it.
        let mut clear = scene.clone();
        for w in &mut clear.envelope.as_mut().unwrap().walls {
            if let Some(f) = &mut w.facade {
                f.shade = architecture::facade::Shade::None;
                for opening in &mut f.openings {
                    if let Some(program) = &mut opening.glazing {
                        program.treatment = 0;
                        program.opening = 0.;
                    }
                }
            }
        }
        // Isolate exterior construction: a perpendicular interior partition
        // can legitimately occlude part of a pane from a particular view.
        let mut shell = crate::scene::procedural_indoor::objects::Assembly::default();
        let clear_e = clear.envelope.as_ref().unwrap();
        for w in &clear_e.walls {
            construction::wall(
                &mut shell,
                &clear,
                w.edge,
                w.facade.as_ref().map_or(&[][..], |f| f.openings.as_slice()),
                architecture::trim::TrimProgram::for_scene(&clear),
                Surface::Paint,
            );
            if let Some(f) = &w.facade {
                architecture::facade::glazing_at(&mut shell, clear_e.wall_transform(w.edge), f);
            }
        }
        for wall in &e.walls {
            let Some(f) = &wall.facade else {
                continue;
            };
            let tf = e.wall_transform(wall.edge);
            for o in &f.openings {
                let (lo, hi) = f.pane_rectangles(o)[0];
                let Vec2 { x, y } = (lo + hi) * 0.5;
                let origin = tf.transform_point(Vec3::new(x, y, 0.24));
                let direction = tf.rotation * Vec3::NEG_Z;
                let mut glass = false;
                for ((surface, label), g) in &shell.parts {
                    let hit = g
                        .indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .filter_map(|t| {
                            ray_triangle(
                                origin,
                                direction,
                                [t[0], t[1], t[2]].map(|i| Vec3::from(g.positions[i as usize])),
                            )
                        })
                        .any(|t| t < e.wall_thickness() + 0.25);
                    if *surface == Surface::Glass {
                        glass |= hit;
                    } else {
                        assert!(
                            !hit,
                            "blocked aperture seed {seed} edge {} {label}/{surface:?} origin={origin:?} opening={o:?} distances={:?}",
                            wall.edge, g.indices.as_chunks::<3>().0.iter().filter_map(|t| ray_triangle(origin, direction, [t[0],t[1],t[2]].map(|i| Vec3::from(g.positions[i as usize])))).filter(|&t|t<e.wall_thickness()+0.25).collect::<Vec<_>>()
                        );
                    }
                }
                assert!(glass, "missing glazing seed {seed} edge {}", wall.edge);
            }
        }
        if let Some(m) = &e.mezzanine {
            mezzanines += 1;
            let p = (m.deck.min + m.deck.max) * 0.5;
            let hit =
                raycast(Vec3::new(p.x, m.deck.height + 0.05, p.y), Vec3::NEG_Y, true).unwrap();
            assert!((hit - 0.05).abs() < 1e-4);
            for (lo, hi) in m.stair_boxes() {
                let p = (lo + hi) * 0.5;
                let hit = raycast(Vec3::new(p.x, hi.y + 0.05, p.z), Vec3::NEG_Y, true).unwrap();
                assert!((hit - 0.05).abs() < 1e-4);
            }
        }
    }
    assert!(mezzanines > 0, "mezzanine geometry was not tested");
}

#[test]
fn adjoining_shell_rays_match_clear_floor_rear_walls_and_roof() {
    use super::super::{
        layout::{AdjoiningFloor, AdjoiningReturn, AdjoiningSpace},
        materials::Surface,
    };
    let alcove = super::super::layout::AdjoiningAlcove {
        min_x_m: -1.2,
        max_x_m: 1.35,
        extra_depth_m: 2.1,
    };
    for (side, inset, floor) in [
        (Some(false), None, AdjoiningFloor::Concrete),
        (Some(true), None, AdjoiningFloor::Continuous),
        (None, Some(alcove), AdjoiningFloor::Concrete),
    ] {
        let mut scene =
            IndoorManifest::generate_with_humans(42003, IndoorLayout::Conference, 0.6, 0, 0.)
                .unwrap();
        // Exercise uninterrupted perimeter walls at each distinct depth.
        scene.adjoining_elevation = None;
        scene.adjoining = Some(AdjoiningSpace {
            depth_m: 2.6,
            side_return: side.map(|positive_x| AdjoiningReturn {
                split_x_m: 0.35,
                positive_x,
                extra_depth_m: 2.1,
            }),
            alcove: inset,
            floor,
        });
        let bay = scene.adjoining_space();
        let assembly = super::construction::build(&scene);
        let raycast = |origin, ray, surface, label: &str| {
            assembly
                .parts
                .iter()
                .filter(|((s, l), _)| *s == surface && l == label)
                .flat_map(|(_, g)| {
                    g.indices.as_chunks::<3>().0.iter().filter_map(move |tri| {
                        ray_triangle(
                            origin,
                            ray,
                            tri.map(|i| Vec3::from(g.positions[i as usize])),
                        )
                    })
                })
                .min_by(f32::total_cmp)
        };
        let hz = scene.room_size.z / 2.;
        let material = if floor == AdjoiningFloor::Concrete {
            Surface::Concrete
        } else {
            Surface::Floor
        };
        for x in [-0.30, 0., 0.30].map(|f| f * scene.room_size.x) {
            let depth = bay.depth_over(x, x);
            let at = Vec3::new(x, 1., hz + 0.4);
            assert!(
                (raycast(at, Vec3::Z, Surface::Paint, "wall").unwrap() - (depth - 0.4)).abs()
                    < 0.001
            );
            let at = Vec3::new(x, 1., hz + depth - 0.25);
            assert!((raycast(at, Vec3::NEG_Y, material, "floor").unwrap() - 1.).abs() < 0.001);
            assert!(
                (raycast(at, Vec3::Y, Surface::Ceiling, "ceiling").unwrap()
                    - (scene.ceiling_height(at.xz()) - 1.))
                    .abs()
                    < 0.001
            );
            assert!(!scene.in_primary_room(at, 0.));
        }
        for (lo, hi) in bay.recesses(scene.room_size) {
            let missing = (lo + hi) * 0.5;
            assert!(raycast(
                Vec3::new(missing.x, 1., missing.y),
                Vec3::NEG_Y,
                material,
                "floor"
            )
            .is_none());
        }
    }
}

#[test]
fn raised_offices_include_intermediate_heights_and_partitioned_lofts_with_clear_stairs() {
    let mut heights = [0; 3];
    let mut tall = [0; 2];
    let mut split_decks = 0;
    for seed in 0..128 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        let h = scene.room_size.y;
        heights[usize::from(h > 4.8) + usize::from(h > 5.8)] += 1;
        if h <= 5.8 {
            continue;
        }
        let split = scene.program.as_ref().unwrap().zones.len() > 1;
        tall[usize::from(split)] += 1;
        let envelope = scene.envelope.as_ref().unwrap();
        if let Some(m) = &envelope.mezzanine {
            m.validate(envelope, scene.room_size).unwrap();
            assert!(envelope.ground_feature_clear(&scene, m.stair_min, m.stair_max, 0.25));
            assert!(envelope.ground_feature_clear(&scene, m.deck.min, m.deck.max, 0.30));
            split_decks += usize::from(split);
        }
    }
    assert!(heights.into_iter().all(|n| n > 1), "{heights:?}");
    assert!(
        tall.into_iter().all(|n| n > 1) && split_decks > 0,
        "{tall:?} {split_decks}"
    );
}
