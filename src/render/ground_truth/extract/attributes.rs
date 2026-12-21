//! Validated CPU mesh inputs for one geometric annotation pass.
use super::*;

pub(super) struct Vertices<'a> {
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
}

fn valid_triangles(vertices: usize, source: Option<&Indices>) -> bool {
    // Check whole index slices in their native type. Changing the width or
    // visiting each index through the enum prevents vectorized reductions.
    match source {
        None => vertices.is_multiple_of(3),
        Some(Indices::U16(v)) => {
            v.len().is_multiple_of(3)
                && v.iter()
                    .copied()
                    .max()
                    .is_none_or(|i| usize::from(i) < vertices)
        }
        Some(Indices::U32(v)) => {
            v.len().is_multiple_of(3)
                && v.iter()
                    .copied()
                    .max()
                    .is_none_or(|i| (i as usize) < vertices)
        }
    }
}

fn bad_normal(n: &[f32; 3]) -> bool {
    let n = Vec3::from_array(*n);
    !n.is_finite() || n.length_squared() < 1e-12
}

impl<'a> Vertices<'a> {
    pub fn read(mesh: &'a Mesh, entity: Entity) -> Result<Self, String> {
        if mesh.morph_targets().is_some() {
            return Err(format!(
                "ground truth requires baked geometry; morph deformation on {entity:?} is unsupported"
            ));
        }
        if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
            return Err(format!(
                "ground truth mesh {entity:?} is not a triangle list"
            ));
        }
        let (
            Some(VertexAttributeValues::Float32x3(positions)),
            Some(VertexAttributeValues::Float32x3(normals)),
        ) = (
            mesh.attribute(Mesh::ATTRIBUTE_POSITION),
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL),
        )
        else {
            return Err(format!(
                "ground truth mesh {entity:?} lacks Float32 positions/normals"
            ));
        };
        if positions.len() != normals.len() {
            return Err("ground truth mesh has inconsistent or excessive vertex attributes".into());
        }
        let bad_position = |p: &[f32; 3]| !Vec3::from_array(*p).is_finite();
        if positions.iter().any(bad_position)
            || normals.iter().any(bad_normal)
            || !valid_triangles(positions.len(), mesh.indices())
        {
            return Err(format!(
                "ground truth mesh {entity:?} has invalid geometry: positions={}, normals={}, bad_position={:?}, bad_normal={:?}, indices={:?}",
                positions.len(), normals.len(), positions.iter().position(bad_position),
                normals.iter().position(bad_normal), mesh.indices().map(Indices::len)
            ));
        }
        Ok(Self { positions, normals })
    }
}

/// Borrow indices until the sorted batches can be written into the final
/// buffer. Preserve the original vertex order within every instance.
pub(super) struct IndexSpan<'a> {
    pub source: Option<&'a Indices>,
    pub vertices: Range<u32>,
}

impl IndexSpan<'_> {
    pub fn append_to(self, indices: &mut Vec<u32>) {
        let base = self.vertices.start;
        match self.source {
            Some(Indices::U16(v)) => indices.extend(v.iter().map(|&i| base + u32::from(i))),
            Some(Indices::U32(v)) => indices.extend(v.iter().map(|&i| base + i)),
            None => indices.extend(self.vertices),
        }
    }
}
