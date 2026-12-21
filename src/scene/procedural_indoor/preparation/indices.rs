//! Lossless final storage for raster triangle lists. Construction, deformation
//! bindings, tangent generation and vertex sharing still use the authoring IDs.
use bevy::mesh::{Indices, Mesh, PrimitiveTopology};

// Native Solari shares these assets with its BLAS builder, including when
// the preview is enabled after a room has already loaded.
pub(super) const NARROW: bool = !cfg!(all(feature = "solari", not(target_arch = "wasm32")));

pub(super) fn pack(mesh: &mut Mesh) {
    if !NARROW || mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return;
    }
    let Some(indices) = mesh.indices_mut() else {
        return;
    };
    let Indices::U32(values) = indices else {
        return;
    };
    // Test actual IDs. A large unreferenced tail is fine. Never turn a high
    // ID into an unrelated corner, even on malformed input.
    if values
        .iter()
        .copied()
        .max()
        .is_some_and(|max| max <= u16::MAX as u32)
    {
        *indices = Indices::U16(values.iter().map(|&i| i as u16).collect());
    }
}

/// Index uploads occupy four-byte copy slots, including an odd final triangle.
pub(super) fn upload_bytes(mesh: &Mesh) -> u64 {
    mesh.get_index_buffer_bytes()
        .map_or(0, |bytes| (bytes.len() as u64).next_multiple_of(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(topology: PrimitiveTopology, values: Vec<u32>) -> Mesh {
        Mesh::new(topology, Default::default()).with_inserted_indices(Indices::U32(values))
    }

    #[test]
    fn every_triangle_id_survives_and_odd_lengths_round_up() {
        let mut m = mesh(
            PrimitiveTopology::TriangleList,
            vec![65535, 7, 0, 4, 7, 0, 1, 1, 3],
        );
        let original = m.indices().unwrap().iter().collect::<Vec<_>>();
        assert_eq!(upload_bytes(&m), 36);
        pack(&mut m);
        pack(&mut m);
        let indices = m.indices().unwrap();
        assert_eq!(indices.iter().collect::<Vec<_>>(), original);
        if cfg!(all(feature = "solari", not(target_arch = "wasm32"))) {
            assert!(matches!(indices, Indices::U32(_)));
            assert_eq!(upload_bytes(&m), 36);
        } else {
            assert!(matches!(indices, Indices::U16(_)));
            assert_eq!(upload_bytes(&m), 20);
        }
    }

    #[test]
    fn wider_meshes_restart_indices_and_external_storage_are_untouched() {
        let mut empty = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
        pack(&mut empty);
        assert!(empty.indices().is_none());
        assert_eq!(upload_bytes(&empty), 0);
        for mut m in [
            mesh(PrimitiveTopology::TriangleList, vec![4, 5, 65536]),
            mesh(PrimitiveTopology::TriangleList, vec![u32::MAX, 2, 3]),
            mesh(PrimitiveTopology::TriangleStrip, vec![0, 1, 2, 65535]),
            mesh(PrimitiveTopology::TriangleList, vec![]),
            Mesh::new(PrimitiveTopology::TriangleList, Default::default())
                .with_inserted_indices(Indices::U16(vec![0, 1, 2])),
        ] {
            let before = m.indices().cloned();
            pack(&mut m);
            assert_eq!(m.indices(), before.as_ref());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "native seeded render-mesh payload census"]
    fn final_group_index_payload() {
        use crate::scene::procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            preparation::{group_plan, SceneGeometry, StagedAssets},
        };
        let mut totals = [0u64; 5];
        for i in 0..12 {
            let scene = IndoorManifest::generate_with_humans(
                467000 + i as u64,
                IndoorLayout::Mixed,
                [0.32, 0.65, 0.9][i % 3],
                0,
                [0., 0.25, 0.6, 0.85][i % 4],
            )
            .unwrap();
            let (geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            let assets = bevy::asset::Assets::default();
            let mut meshes = StagedAssets::new(&assets);
            let groups = bevy::tasks::block_on(group_plan::realize(
                &scene,
                geometry,
                &mut meshes,
                &mut Default::default(),
            ))
            .unwrap()
            .groups;
            let mut row = [0u64; 5];
            assert!(!groups.is_empty());
            for (_, mesh) in meshes.entries.values() {
                let indices = mesh.indices().unwrap();
                let max = indices.iter().max().unwrap();
                assert!(max < mesh.count_vertices());
                let packed = matches!(indices, Indices::U16(_));
                assert_eq!(packed, NARROW && max <= u16::MAX as usize);
                row[0] += 1;
                row[1] += u64::from(packed);
                row[2] += mesh.get_vertex_buffer_size() as u64;
                row[3] += 4 * indices.len() as u64;
                row[4] += upload_bytes(mesh);
            }
            println!(
                "room {} meshes, packed, vertex bytes, old and new index bytes {row:?}",
                scene.seed
            );
            for (sum, n) in totals.iter_mut().zip(row) {
                *sum += n;
            }
        }
        println!("mesh payload totals {totals:?}");
        assert!(totals[0] > 0 && totals[3] > 0);
        if NARROW {
            assert!(totals[1] > 0 && totals[4] < totals[3]);
        } else {
            assert_eq!(totals[3], totals[4]);
        }
    }
}
