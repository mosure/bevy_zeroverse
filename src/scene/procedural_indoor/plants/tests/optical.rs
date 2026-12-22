//! Use the same installation and visibility checks in the CPU and optical fixtures.
use super::*;
use crate::{
    render::semantic::SemanticLabel,
    sample::View,
    scene::procedural_indoor::{
        layout::IndoorManifest, motion::capture_tests::labeled_depth_errors,
        objects::build_manifest_object,
    },
};

pub(crate) fn installed(
    scene: &IndoorManifest,
    species: u32,
    support: Option<ObjectKind>,
) -> &IndoorObject {
    scene
        .objects
        .iter()
        .find(|o| {
            !o.neighbor
                && o.kind == ObjectKind::Plant
                && o.variant % SPECIES == species
                && match (o.support, support) {
                    (None, None) => true,
                    (Some(id), Some(kind)) => {
                        scene.objects.iter().any(|p| p.id == id && p.kind == kind)
                    }
                    _ => false,
                }
        })
        .unwrap_or_else(|| {
            panic!(
                "room {} needs {} with support {support:?}",
                scene.seed,
                species_name(species)
            )
        })
}

/// Vessels, stems and leaves share a class. Check the nearest surface of
/// the entire plant and independently require visible foliage in both views.
pub(crate) fn verify(room: &IndoorManifest, plant: &IndoorObject, pair: &[View], tolerance: f32) {
    assert_eq!(pair.len(), 2);
    let mesh = build_manifest_object(room, plant);
    let tf = plant.transform();
    let mut triangles = Vec::new();
    let mut leaves = Vec::new();
    for ((material, _), part) in &mesh.parts {
        for ids in part.indices.as_chunks::<3>().0 {
            let face =
                ids.map(|i| tf.transform_point(Vec3::from_array(part.positions[i as usize])));
            triangles.push(face);
            if matches!(
                material,
                Surface::Leaf | Surface::LeafLight | Surface::LeafVariegated
            ) {
                leaves.push(face);
            }
        }
    }
    let label = SemanticLabel::Plant.color().to_linear().to_f32_array();
    for (i, view) in pair.iter().enumerate() {
        let errors = labeled_depth_errors(view, &triangles, label);
        let visible = labeled_depth_errors(view, &leaves, label).partition_point(|&e| e < 0.001);
        assert!(
            errors.len() > 100 && visible > 50,
            "room {} plant {} view {i} has {} interior hits and {visible} visible leaf samples",
            room.seed,
            plant.id,
            errors.len()
        );
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!(
            "room {} plant {} view {i}: {} interior hits, {visible} leaf hits, p95 depth error {p95:.8} m",
            room.seed, plant.id, errors.len()
        );
        assert!(p95 < tolerance);
    }
}
