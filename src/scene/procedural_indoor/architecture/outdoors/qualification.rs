//! CPU-only correctness and bounded population receipts, safe beside training.
use super::*;
use crate::scene::procedural_indoor::{
    geometry::preview, layout::IndoorLayout, materials, validation,
};
use image::{Rgb, RgbImage};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, time::Instant};

pub(super) fn check(a: &Assembly) -> usize {
    let mut triangles = 0;
    for ((surface, label), g) in &a.parts {
        let class = label.split('#').next().unwrap();
        assert!(
            crate::render::semantic::SemanticLabel::from_label(class).is_some(),
            "{label}"
        );
        if let Some(slot) = materials::finish_slot(*surface, label) {
            assert!(
                materials::registered_finish(*surface, slot),
                "{surface:?} {label}"
            );
        }
        assert_eq!(g.positions.len(), g.normals.len());
        assert_eq!(g.positions.len(), g.uvs.len());
        for (p, n) in g.positions.iter().zip(&g.normals) {
            assert!(Vec3::from_array(*p).is_finite());
            assert!((Vec3::from_array(*n).length() - 1.).abs() < 1e-3);
        }
        assert!(g.uvs.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(g.indices.len() % 3, 0);
        for t in g.indices.as_chunks::<3>().0 {
            let [v0, v1, v2] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
            let cross = (v1 - v0).cross(v2 - v0);
            // A sub-millimetre petiole has a smaller cross-section than a
            // masonry edge. Check its aspect ratio as well as the generator's
            // absolute degeneracy floor for the squared cross product.
            let min_cross_squared = if class == "plant" {
                let longest_squared = (v1 - v0)
                    .length_squared()
                    .max((v2 - v1).length_squared())
                    .max((v0 - v2).length_squared());
                1e-20_f32.max(1e-10 * longest_squared * longest_squared)
            } else {
                1e-14
            };
            assert!(
                cross.length_squared() > min_cross_squared,
                "degenerate {label}"
            );
            let normal: Vec3 = t
                .iter()
                .map(|&i| Vec3::from_array(g.normals[i as usize]))
                .sum();
            assert!(
                cross.dot(normal) > 0.,
                "winding {surface:?} {label} at {v0}, {v1}, {v2}"
            );
            triangles += 1;
        }
    }
    triangles
}

fn fingerprint(a: &Assembly) -> String {
    let mut hash = Sha256::new();
    for ((surface, label), g) in &a.parts {
        hash.update((*surface as u32).to_le_bytes());
        hash.update(label.as_bytes());
        for v in g
            .positions
            .iter()
            .chain(&g.normals)
            .flatten()
            .chain(g.uvs.iter().flatten())
        {
            hash.update(v.to_le_bytes());
        }
        for i in &g.indices {
            hash.update(i.to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

#[test]
fn building_programs_are_bounded_replayable_and_structurally_varied() {
    let mut roofs = BTreeSet::new();
    let mut finishes = BTreeSet::new();
    let mut hashes = BTreeSet::new();
    let mut wings = 0;
    for seed in 0..256 {
        let p = Parcel {
            center: Vec2::new(11., -9.),
            size: Vec2::new(
                2.4 + (seed % 19) as f32 * 0.35,
                2.3 + (seed % 13) as f32 * 0.40,
            ),
            yaw: seed as f32 * 0.41,
            kind: 0,
            seed,
        };
        let b = Building::sample(&p, 30., bevy_zeroverse_capture::GENERATOR_VERSION);
        let mut a = Assembly::default();
        let viewed = (seed % 5 != 0).then_some((seed % 4) as usize);
        buildings::build(&mut a, &p, &b, viewed);
        let n = check(&a);
        assert!(n < 12_000, "unbounded exterior facade {n}");
        let inverse = Transform::from_translation(Vec3::new(p.center.x, 0., p.center.y))
            .with_rotation(Quat::from_rotation_y(p.yaw))
            .compute_affine()
            .inverse();
        for v in a.parts.values().flat_map(|g| &g.positions) {
            let world = Vec3::from_array(*v);
            let local = inverse.transform_point3(world);
            assert!(world.length() < 30.);
            assert!(
                local.x.abs() <= p.size.x * 0.5 + 0.30 && local.z.abs() <= p.size.y * 0.5 + 0.30
            );
        }
        let mut replay = Assembly::default();
        buildings::build(
            &mut replay,
            &p,
            &Building::sample(&p, 30., bevy_zeroverse_capture::GENERATOR_VERSION),
            viewed,
        );
        assert_eq!(fingerprint(&a), fingerprint(&replay));
        hashes.insert(fingerprint(&a));
        roofs.insert(b.roof);
        finishes.insert(b.wall);
        wings += usize::from(b.split < 1.);
    }
    assert_eq!(roofs.len(), 3);
    assert_eq!(finishes.len(), 5);
    assert_eq!(hashes.len(), 256);
    assert!((20..120).contains(&wings), "realized wings {wings}");
}

#[test]
fn pergola_planters_replay_the_same_versioned_geometry_as_indoor_plants() {
    let p = Parcel {
        center: Vec2::ZERO,
        size: Vec2::splat(3.),
        yaw: 0.,
        kind: 3,
        seed: 9,
    };
    let mut plant = (0..100)
        .map(|seed| {
            crate::scene::procedural_indoor::objects::audit::fixture(ObjectKind::Plant, seed)
        })
        .find(|o| plants::soil::Medium::sample(o) != plants::soil::Medium::Loam)
        .unwrap();
    plant.variant = 3;
    plant.position = Vec3::ZERO;
    plant.yaw = 0.;
    for version in [
        206,
        207,
        plants::soil::INTRODUCED - 1,
        plants::soil::INTRODUCED,
        plants::pots::FORMED - 1,
        plants::pots::FORMED,
    ] {
        let mut outside = Assembly::default();
        let mut inside = Assembly::default();
        garden(
            &mut outside,
            &p,
            std::slice::from_ref(&plant),
            version,
            None,
        );
        plants::build_at_version(&mut inside, &plant, version);
        assert_eq!(inside.parts.len(), outside.parts.len());
        assert_eq!(
            outside.parts.keys().any(|(_, s)| s.contains("#finish")),
            version >= plants::soil::INTRODUCED
        );
        let mut rooted = Assembly::default();
        plants::build_in_ground(&mut rooted, &plant, version);
        assert!(rooted.parts.keys().all(|(s, _)| matches!(
            s,
            Surface::Bark
                | Surface::Leaf
                | Surface::LeafLight
                | Surface::LeafVariegated
                | Surface::Succulent
        )));
        for (key @ (surface, label), original) in &inside.parts {
            let tag = if label == "other_prop" {
                "plant"
            } else {
                label
            };
            let actual = &outside.parts[&(*surface, tag.to_owned())];
            assert_eq!(original.positions, actual.positions);
            assert_eq!(original.normals, actual.normals);
            assert_eq!(original.uvs, actual.uvs);
            assert_eq!(original.indices, actual.indices);
            // The pre-landscape renderer stripped a pot and translated the
            // remaining plant. Modern in-ground plants grow from grade.
            if version >= plants::LANDSCAPE_VERSION {
                continue;
            }
            if let Some(g) = rooted.parts.get(key) {
                assert_eq!(
                    (&g.positions, &g.normals, &g.uvs, &g.indices),
                    (
                        &original.positions,
                        &original.normals,
                        &original.uvs,
                        &original.indices
                    )
                );
            } else {
                assert!(!matches!(
                    surface,
                    Surface::Bark
                        | Surface::Leaf
                        | Surface::LeafLight
                        | Surface::LeafVariegated
                        | Surface::Succulent
                ));
            }
        }
    }
}

#[test]
fn exterior_planting_is_independent_of_indoor_furniture() {
    let mut scene =
        IndoorManifest::generate_with_humans(58106, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let mut site = Parcel {
        center: Vec2::new(6., 9.),
        size: Vec2::new(3.8, 4.4),
        yaw: -0.72,
        kind: 1,
        seed: 346,
    };
    let furnished = (1..=3)
        .map(|kind| {
            site.kind = kind;
            garden_plants(&scene, &site)
        })
        .collect::<Vec<_>>();
    scene.objects.clear();
    for (kind, expected) in (1..=3).zip(furnished) {
        site.kind = kind;
        assert!(!expected.is_empty());
        assert_eq!(garden_plants(&scene, &site), expected);
        scene.generator_version = plants::LANDSCAPE_VERSION - 1;
        assert!(garden_plants(&scene, &site).is_empty());
        scene.generator_version = plants::LANDSCAPE_VERSION;
    }
}

#[test]
fn parapets_and_grounded_plants_have_continuous_support() {
    let scene = IndoorManifest::generate_with_humans(6, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    for seed in 0..32 {
        let p = Parcel {
            center: Vec2::ZERO,
            size: Vec2::new(6., 4.),
            yaw: 0.,
            kind: 1,
            seed,
        };
        let mut b = Building::sample(&p, 30., bevy_zeroverse_capture::GENERATOR_VERSION);
        b.roof = 0;
        b.split = 1.;
        b.terrace_level = b.levels;
        let mut a = Assembly::default();
        buildings::build(&mut a, &p, &b, None);
        // Sweep a vertical line through a parapet and every slab beneath it.
        // Signed events union overlapping closed components, exposing real air
        // gaps without mistaking deliberately embedded supports for collisions.
        // The corner pier supports the parapet through every storey. A line
        // through a window reveal may legitimately cross air below its lintel.
        let point = p.size * 0.5 - Vec2::new(0.0317, 0.0329);
        let mut events = Vec::new();
        for g in a.parts.values() {
            for tri in g.indices.as_chunks::<3>().0 {
                let [v0, v1, v2] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let (u, v, q) = ((v1 - v0).xz(), (v2 - v0).xz(), point - v0.xz());
                let det = u.perp_dot(v);
                if det.abs() < 1e-9 {
                    continue;
                }
                let (x, z) = (q.perp_dot(v) / det, u.perp_dot(q) / det);
                if x < 0. || z < 0. || x + z > 1. {
                    continue;
                }
                let height = v0.y + x * (v1.y - v0.y) + z * (v2.y - v0.y);
                events.push((height, if det > 0. { 1 } else { -1 }));
            }
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        for pair in events.windows(2) {
            winding += pair[0].1;
            assert!(
                winding > 0 || pair[1].0 - pair[0].0 < 1e-5,
                "seed {seed}: unsupported parapet/slab interval {pair:?}"
            );
        }
        assert_eq!(winding + events.last().unwrap().1, 0);
        let soil = Parcel { kind: 1, ..p };
        for plant in garden_plants(&scene, &soil) {
            let mut crown = Assembly::default();
            garden(
                &mut crown,
                &soil,
                std::slice::from_ref(&plant),
                scene.generator_version,
                None,
            );
            let lowest = crown
                .parts
                .values()
                .flat_map(|g| &g.positions)
                .map(|v| v[1])
                .fold(f32::INFINITY, f32::min);
            assert!(
                lowest <= ground::PATIO + 1e-5,
                "floating species {} at {lowest}",
                plant.variant
            );
        }
    }
}

#[test]
#[ignore = "64-room exterior mesh/distribution audit and CPU previews; writes out/exterior_diversity"]
fn exterior_population_qualification() {
    let dir = std::env::var_os("ZEROVERSE_EXTERIOR_AUDIT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "out/exterior_diversity".into());
    std::fs::create_dir_all(&dir).unwrap();
    let mut samples = Vec::new();
    let mut hashes = BTreeSet::new();
    let mut sheet = RgbImage::from_pixel(1600, 1600, Rgb([241, 243, 246]));
    let mut building_sheet = sheet.clone();
    for seed in 0..64 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 3, 0.25).unwrap();
        validation::validate_layout(&scene).unwrap();
        let start = Instant::now();
        let mut a = Assembly::default();
        build(&mut a, &scene);
        let build_ms = start.elapsed().as_secs_f64() * 1000.;
        let triangles = check(&a);
        let hash = fingerprint(&a);
        hashes.insert(hash.clone());
        let ExteriorPlan { windows, sites, .. } =
            ExteriorPlan::new(&scene, &District::sample(&scene));
        let mut programs = Vec::new();
        for p in sites.iter().filter(|p| p.kind == 0) {
            programs.push(json!({"parcel":p,"program":Building::in_scene(&scene,p)}));
        }
        let image = preview::orthographic(
            &a,
            Vec3::Y * 3.,
            super::super::background::radius(&scene) * 1.8,
            200,
            Vec3::new(0.6, 0.9, 1.),
        );
        image::imageops::replace(
            &mut sheet,
            &image,
            (seed % 8) as i64 * 200,
            (seed / 8) as i64 * 200,
        );
        // Fixed metric footprint strips away size and neighborhood variation.
        let p = Parcel {
            center: Vec2::ZERO,
            size: Vec2::new(7.5, 5.8),
            yaw: 0.,
            kind: 0,
            seed,
        };
        let b = Building::sample(&p, 30., bevy_zeroverse_capture::GENERATOR_VERSION);
        let mut sample = Assembly::default();
        buildings::build(&mut sample, &p, &b, Some(0));
        let height = b.levels as f32 * b.pitch + b.roof_rise;
        let image = preview::orthographic(
            &sample,
            Vec3::Y * height * 0.5,
            20.,
            200,
            Vec3::new(0.65, 0.4, 1.),
        );
        image::imageops::replace(
            &mut building_sheet,
            &image,
            (seed % 8) as i64 * 200,
            (seed / 8) as i64 * 200,
        );
        let full = validation::validate_geometry(&scene).unwrap();
        assert_eq!(full.degenerate_triangles, 0);
        let tagged = super::super::architecture(&scene);
        assert!(tagged.parts.keys().any(|(_, l)| l == "sky#exterior"));
        for (s, label) in a.parts.keys() {
            assert!(tagged
                .parts
                .contains_key(&(*s, format!("{label}#exterior"))));
        }
        samples.push(json!({"seed":seed,"layout":scene.layout,"district":District::sample(&scene),
            "parcel_counts":counts(&sites),"window_normal_context_fraction":window_context_fraction(&windows, &sites),
            "construction_ms":build_ms,"triangles":triangles,"batches":a.parts.len(),"mesh_sha256":hash,
            "building_programs":programs,"measurements":measurements(&scene),"validated_total_triangles":full.triangles}));
    }
    assert_eq!(hashes.len(), 64);
    sheet.save(dir.join("neighborhoods.png")).unwrap();
    building_sheet.save(dir.join("buildings.png")).unwrap();
    std::fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&json!({
        "generator_revision":super::super::super::layout::GENERATOR_VERSION,
        "qualification":"CPU geometry, replay, annotation ownership, distribution and flat shaded previews; no GPU/PBR render or training evaluation",
        "samples":samples,"unique_meshes":hashes.len()
    })).unwrap()).unwrap();
}
