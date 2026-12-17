use super::*;
use crate::scene::procedural_indoor::{envelope::polygon, materials::program};
use bevy::math::{Vec3, Vec3Swizzles};

// At an acute corner even a tiny probe along the correct normal can cross
// the next wall. Check the finite segment and its inward normal directly.
// Footprints are counterclockwise in XZ. Allow for world transform rounding.
fn on_room_side(vertices: [Vec3; 3], normal: Vec3, a: Vec2, b: Vec2) -> bool {
    let inward = (b - a).normalize().perp();
    let tolerance = 8. * f32::EPSILON * (a.length() + b.length()).max(1.);
    normal.y.abs() < 1e-5
        && normal.xz().abs_diff_eq(inward, 1e-5)
        && vertices
            .iter()
            .all(|p| polygon::point_segment(p.xz(), a, b) <= tolerance)
}

#[test]
fn covering_at_an_acute_corner_rejects_back_faces_and_overhangs() {
    // The clipped roof of seed 2 leaves a ten-micrometre strip along this edge.
    let a = Vec2::new(-4.613572, 3.7560248);
    let b = Vec2::new(-4.5651817, -3.2702363);
    let points = [
        Vec3::new(-4.613572, 4.619498, 3.7560253),
        Vec3::new(-4.613572, 4.8231096, 3.7560148),
        Vec3::new(-4.613572, 4.8231096, 3.7560253),
    ];
    let normal = Vec3::new(0.9999763, 0., 0.0068869293);
    assert!(on_room_side(points, normal, a, b));
    assert!(!on_room_side(points, -normal, a, b));
    assert!(!on_room_side(
        points.map(|p| p - normal * 0.002),
        normal,
        a,
        b
    ));
    let mut overhang = points;
    overhang[2].z += 0.001;
    assert!(!on_room_side(overhang, normal, a, b));
}

#[test]
fn linings_cannot_spend_an_accent_on_a_covered_wall() {
    use crate::scene::procedural_indoor::{
        envelope::lining::WallLining,
        layout::{IndoorLayout, IndoorManifest},
    };
    let mut seen = 0;
    for seed in 0..48 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        room.generator_version = 497;
        let old = feature_edges(&room);
        if old.is_empty() {
            continue;
        }
        let e = room.envelope.as_mut().unwrap();
        let stock: Option<WallLining> = e.walls.iter().find_map(|w| w.lining);
        let Some(mut stock) = stock else {
            continue;
        };
        stock.height_m = room.room_size.y * 2.;
        for w in &mut e.walls {
            w.lining = Some(stock);
        }
        room.generator_version = 498;
        let area = feature_edges(&room);
        assert!(area.is_empty(), "covered wall selected {seed}: {area:?}");
        room.generator_version = 497;
        assert_eq!(
            old,
            feature_edges(&room),
            "archived placements must ignore linings"
        );
        seen += 1;
    }
    assert!(seen > 5);
}

#[test]
fn patterned_coverings_are_not_bound_to_ceiling_services_or_fittings() {
    use crate::scene::procedural_indoor::{
        architecture,
        layout::{IndoorLayout, IndoorManifest},
        objects::part_label,
    };
    let mut wall_parts = 0;
    // Include the other narrow end triangles from the 512-room sweep.
    for seed in (0..32).chain([163, 164, 369, 418, 491]) {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let a = architecture::architecture(&scene);
        let edges = feature_edges(&scene);
        assert!(edges.len() <= 2);
        assert_eq!(edges, feature_edges(&scene));
        if seed < 8 {
            // Changing the coating only partitions existing triangles by
            // material. Their labels, vertices, normals and UVs stay identical.
            let mut plain = scene.clone();
            plain.program.as_mut().unwrap().materials[Surface::Accent as usize]
                .coating
                .as_mut()
                .unwrap()
                .wall = None;
            let signature = |a: &crate::scene::procedural_indoor::objects::Assembly| {
                let mut triangles = Vec::new();
                for ((_, label), g) in &a.parts {
                    for t in g.indices.as_chunks::<3>().0 {
                        let attrs = t.map(|i| {
                            let i = i as usize;
                            [
                                g.positions[i][0],
                                g.positions[i][1],
                                g.positions[i][2],
                                g.normals[i][0],
                                g.normals[i][1],
                                g.normals[i][2],
                                g.uvs[i][0],
                                g.uvs[i][1],
                            ]
                            .map(f32::to_bits)
                        });
                        triangles.push((label.clone(), attrs));
                    }
                }
                triangles.sort_unstable();
                triangles
            };
            assert_eq!(
                signature(&a),
                signature(&architecture::architecture(&plain)),
                "coating moved geometry, seed {seed}"
            );
        }
        for (surface, label) in a.parts.keys() {
            if *surface == Surface::Accent {
                assert_eq!(
                    part_label(label),
                    "wall",
                    "covering on {label}, seed {seed}"
                );
                wall_parts += 1;
                if let Some(envelope) = &scene.envelope {
                    let g = &a.parts[&(*surface, label.clone())];
                    for t in g.indices.as_chunks::<3>().0 {
                        let points = t.map(|i| Vec3::from(g.positions[i as usize]));
                        let normal = Vec3::from(g.normals[t[0] as usize]);
                        let outline = &envelope.footprint;
                        assert!(
                            edges.iter().any(|&i|on_room_side(points,normal,outline[i],outline[(i+1)%outline.len()])),
                            "covering outside selected wall faces, seed {seed}, {label}, normal {normal}, points {points:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(wall_parts > 8);
}

#[test]
fn wall_coverings_are_seeded_tileable_and_use_all_component_fields() {
    let mut dominant = [0; 4];
    let mut quiet = 0;
    for seed in 0..256 {
        let recipes = program::sample(seed);
        for surface in [Surface::Paint, Surface::Accent, Surface::Ceiling] {
            let r = &recipes[surface as usize];
            r.validate().unwrap();
            let c = r.coating.as_ref().unwrap();
            let Some(w) = &c.wall else {
                quiet += usize::from(surface == Surface::Paint);
                continue;
            };
            assert_ne!(surface, Surface::Ceiling);
            if surface == Surface::Paint {
                assert_eq!(&w.weights[2..], &[0., 0.]);
            }
            let base = program::sample_base(seed);
            assert_eq!(
                base[surface as usize].coating.as_ref().unwrap().wall,
                WallFinish::sample(r.seed, surface)
            );
            let replay = program::sample(seed);
            assert_eq!(
                Some(w.clone()),
                replay[surface as usize].coating.as_ref().unwrap().wall
            );
            let biggest = (0..4)
                .max_by(|&a, &b| w.weights[a].total_cmp(&w.weights[b]))
                .unwrap();
            dominant[biggest] += 1;
            for t in [0., 0.13, 0.57, 0.91] {
                for (a, b) in [([0., t], [1., t]), ([t, 0.], [t, 1.])] {
                    let a = w.evaluate(r, a);
                    let b = w.evaluate(r, b);
                    for (a, b) in a
                        .gain
                        .into_iter()
                        .chain([a.height, a.roughness])
                        .zip(b.gain.into_iter().chain([b.height, b.roughness]))
                    {
                        assert!(a.is_finite() && (a - b).abs() < 2e-6);
                    }
                }
            }
        }
    }
    assert!(dominant.into_iter().all(|n| n > 30), "{dominant:?}");
    assert!(quiet > 80 && quiet < 180);
}

#[test]
fn covering_maps_replay_prepared_scalar_channels_and_detail_interventions() {
    for seed in 0..6 {
        let mut r = program::sample(seed)[Surface::Accent as usize].clone();
        let Some(w) = r.coating.as_mut().unwrap().wall.as_mut() else {
            continue;
        };
        w.weights = [0.; 4];
        w.weights[seed as usize % 4] = 1.;
        let prepared = r.prepare_texels(0).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                let u = x as f32 / 64.;
                let v = y as f32 / 64.;
                program::replay_helpers::same_bits(
                    &r.texel(u, v, 0),
                    &r.texel_prepared(u, v, 0, Some(&prepared)),
                );
            }
        }
        r.detail_scale = Some(0.);
        r.relief_m = 0.;
        assert_eq!(r.texel(0.34, 0.72, 0).height, 0.);
        assert_eq!(
            r.coating
                .as_ref()
                .unwrap()
                .wall
                .as_ref()
                .unwrap()
                .evaluate(&r, [0.34, 0.72])
                .gain,
            [1.; 3]
        );
        let mut json = serde_json::to_value(&r).unwrap();
        json["coating"].as_object_mut().unwrap().remove("wall");
        let legacy: program::MaterialRecipe = serde_json::from_value(json).unwrap();
        assert!(legacy.coating.unwrap().wall.is_none());
    }
}

#[test]
fn wallpaper_motifs_are_distinct_and_share_the_gpu_recipe_contract() {
    let mut styles = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let Some(w) = WallFinish::sample(seed, Surface::Accent) else {
            continue;
        };
        styles.insert(w.print_style);
        w.validate().unwrap();
    }
    assert_eq!(styles.len(), 5);
    let mut r = program::sample(7)[Surface::Accent as usize].clone();
    let mut w = (0..64)
        .find_map(|s| WallFinish::sample(s, Surface::Accent))
        .unwrap();
    w.weights = [0., 0., 0., 1.];
    w.pigment = 0.8;
    let mut signatures = std::collections::BTreeSet::new();
    for style in 0..5 {
        w.print_style = style;
        r.coating.as_mut().unwrap().wall = Some(w.clone());
        let signature: Vec<_> = (0..16)
            .flat_map(|y| (0..16).map(move |x| (x, y)))
            .map(|(x, y)| {
                (w.evaluate(&r, [(x as f32 + 0.5) / 16., (y as f32 + 0.5) / 16.])
                    .gain[0]
                    * 255.) as u8
            })
            .collect();
        signatures.insert(signature);
    }
    assert_eq!(signatures.len(), 5);
}

#[test]
fn rubbed_binder_varies_specular_response_in_surface_coordinates() {
    let r = program::sample(9)[Surface::Paint as usize].clone();
    let mut worn = (0..100)
        .find_map(|seed| WallFinish::sample(seed, Surface::Paint))
        .unwrap();
    worn.rubbed_finish = 1.;
    let mut pristine = worn.clone();
    pristine.rubbed_finish = 0.;
    let mut roughness_range = [1.0_f32, 0.0_f32];
    for x in 0..32 {
        for y in 0..32 {
            let uv = [x as f32 / 32., y as f32 / 32.];
            let base = pristine.evaluate(&r, uv);
            let aged = worn.evaluate(&r, uv);
            let delta = base.roughness - aged.roughness;
            roughness_range = [roughness_range[0].min(delta), roughness_range[1].max(delta)];
            assert!(
                delta >= 0.
                    && aged.gain[0] <= base.gain[0]
                    && aged.height.abs() <= base.height.abs()
            );
        }
    }
    assert!(roughness_range[0] < 0.001 && roughness_range[1] > 0.13);
}
