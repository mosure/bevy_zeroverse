use super::*;
use crate::scene::procedural_indoor::{
    geometry::Geometry,
    humans::build_human,
    layout::{IndoorLayout, IndoorManifest},
};

/// Compare exact shader inputs in draw order, including tangent handedness.
pub(in crate::scene::procedural_indoor::humans) fn assert_same_triangles(a: &Mesh, b: &Mesh) {
    let (Some(Indices::U32(before)), Some(Indices::U32(after))) = (a.indices(), b.indices()) else {
        panic!("expected fitted triangle lists")
    };
    assert_eq!(before.len(), after.len());
    assert_eq!(a.attributes().count(), b.attributes().count());
    for (attr, column) in a.attributes() {
        let original = column.get_bytes();
        let packed = b.attribute(attr.id).unwrap().get_bytes();
        let stride = attr.format.size() as usize;
        for (&i, &j) in before.iter().zip(after) {
            let u = i as usize * stride;
            let v = j as usize * stride;
            assert_eq!(&original[u..u + stride], &packed[v..v + stride], "{attr:?}");
        }
    }
}

#[test]
fn keep_normal_uv_tangent_and_motion_splits_and_unused_extrema() {
    let mut g = Geometry {
        positions: vec![[0., 0., 1.]; 256],
        uvs: vec![[0., 0.]; 256],
        normals: vec![[0., 0., 1.]; 256],
        indices: (0..255).rev().collect(),
    };
    let mut tangents = vec![[1., 0., 0., 1.]; 256];
    let mut ids = vec![1u16; 256];
    g.positions[255][0] = 15.; // unused, but affects the bounding box
    g.positions[3][1] = -0.;
    g.uvs[5][0] = 1.;
    g.normals[7][2] = -1.;
    tangents[9][3] = -1.;
    tangents[11][0] = -1.;
    ids[13] = 2;
    let src = g
        .into_mesh_base()
        .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
    let mut reuse = VertexReuse::default();
    let mut mesh = src.clone();
    let mut packed = ids.clone();
    reuse.compact(HumanSurface::Skin, &mut mesh, Some(&mut packed));
    assert_same_triangles(&src, &mesh);
    assert!((8..20).contains(&mesh.count_vertices()));
    assert_eq!(packed.len(), mesh.count_vertices());
    for (i, j) in src
        .indices()
        .unwrap()
        .iter()
        .zip(mesh.indices().unwrap().iter())
    {
        assert_eq!(ids[i], packed[j]);
    }
    assert!(mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
        .contains(&[15., 0., 1.]));

    for surface in [HumanSurface::Hair, HumanSurface::Seam] {
        let mut strip = src.clone();
        reuse.compact(surface, &mut strip, None);
        assert_eq!(strip.count_vertices(), 256);
        let mut weights = ids.clone();
        reuse.compact(surface, &mut strip, Some(&mut weights));
        assert_same_triangles(&src, &strip);
        assert_eq!(weights, packed);
    }

    // Vertex-indexed eye motion and unrecognized extra columns cannot be welded.
    let mut eye = src.clone();
    reuse.compact(HumanSurface::Eye, &mut eye, None);
    assert_eq!(eye.count_vertices(), 256);
    let mut extended = src.with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.; 4]; 256]);
    reuse.compact(HumanSurface::Skin, &mut extended, None);
    assert_eq!(extended.count_vertices(), 256);
}

fn fitted_panel(limit: usize) {
    let mut reuse = VertexReuse::default();
    let (mut people, mut before, mut after, mut corners) = (0, 0, 0, 0);
    'rooms: for i in 0..132 {
        let room = IndoorManifest::generate_with_humans(
            467000 + i as u64,
            IndoorLayout::Mixed,
            [0.32, 0.65, 0.9][(i + i / 33) % 3],
            0,
            [0., 0.25, 0.6, 0.85][i % 4],
        )
        .unwrap();
        for h in &room.humans {
            for (surface, g) in build_human(h).parts {
                if g.indices.is_empty() {
                    continue;
                }
                corners += g.indices.len();
                let mesh = g.into_mesh();
                let mut packed = mesh.clone();
                reuse.compact(surface, &mut packed, None);
                assert_same_triangles(&mesh, &packed);
                before += mesh.count_vertices();
                after += packed.count_vertices();
            }
            people += 1;
            if people == limit {
                break 'rooms;
            }
        }
    }
    eprintln!("FITTED people={people} vertices={before}->{after} indexed_corners={corners}");
    assert_eq!(people, limit);
    assert!(after > 0 && after * 4 < before * 3);
}

#[test]
fn fitted_people_preserve_rendered_triangles() {
    fitted_panel(2);
}

#[test]
#[ignore = "seeded full vertex and index census across 48 dressed people"]
fn fitted_people_vertex_census() {
    fitted_panel(48);
}
