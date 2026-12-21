//! Interleave a posed surface in one sequential pass. Bevy's general mesh
//! writer walks the entire destination again for each attribute.
use bevy::{mesh::VertexAttributeValues, prelude::Mesh};

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

fn lit_vertices(mesh: &Mesh) -> Option<impl Iterator<Item = Vertex> + '_> {
    use VertexAttributeValues::{Float32x2, Float32x3, Float32x4};
    let mut attributes = mesh.attributes();
    let (position, Float32x3(positions)) = attributes.next()? else {
        return None;
    };
    let (normal, Float32x3(normals)) = attributes.next()? else {
        return None;
    };
    let (uv, Float32x2(uvs)) = attributes.next()? else {
        return None;
    };
    let (tangent, Float32x4(tangents)) = attributes.next()? else {
        return None;
    };
    if *position != Mesh::ATTRIBUTE_POSITION
        || *normal != Mesh::ATTRIBUTE_NORMAL
        || *uv != Mesh::ATTRIBUTE_UV_0
        || *tangent != Mesh::ATTRIBUTE_TANGENT
        || attributes.next().is_some()
    {
        return None;
    }
    // Like Mesh::count_vertices, zip truncates to the shortest attribute.
    Some(positions.iter().zip(normals).zip(uvs).zip(tangents).map(
        |(((&position, &normal), &uv), &tangent)| Vertex {
            position,
            normal,
            uv,
            tangent,
        },
    ))
}

pub(super) fn pack(mesh: &Mesh, destination: wgpu::WriteOnly<'_, [u8]>) {
    let Some(vertices) = lit_vertices(mesh) else {
        mesh.write_packed_vertex_buffer_data(destination);
        return;
    };
    let (out, tail) = destination.into_chunks::<{ size_of::<Vertex>() }>();
    debug_assert!(tail.is_empty());
    for (dst, vertex) in out.into_iter().zip(vertices) {
        dst.write(bytemuck::cast(vertex));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{mesh::PrimitiveTopology, prelude::default};

    fn compare(mesh: &Mesh, lit: bool) {
        assert_eq!(lit_vertices(mesh).is_some(), lit);
        let reference = mesh.create_packed_vertex_buffer_data();
        let mut bytes = vec![91u8; reference.len() + 6];
        pack(mesh, (&mut bytes[3..3 + reference.len()]).into());
        assert_eq!(&bytes[3..3 + reference.len()], &reference);
        assert_eq!(&bytes[..3], &[91; 3]);
        assert_eq!(&bytes[3 + reference.len()..], &[91; 3]);
    }

    #[test]
    fn matches_bevy_on_lit_short_and_nonstandard_arrays() {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[1., 2., 3.], [4., 5., 6.]])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.1, 0.2], [0.3, 0.4]])
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[-0., 1., 0.]; 2]);
        compare(&mesh, false);
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[0., 1., -0.3, -1.]; 2]);
        compare(&mesh, true);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[1., 0., -0.]]);
        compare(&mesh, true);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.2, 0.4, 0.5, 1.]]);
        compare(&mesh, false);
        mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
        compare(&mesh, false);
    }
}
