//! Share identical fitted vertices only in the final render mesh. The source
//! assembly keeps its per-corner indices for fitting, contact, GI and skinning.
use super::HumanSurface;
use bevy::mesh::{Indices, Mesh, VertexAttributeValues as Values};

// Nearby triangles tend to reuse a corner. A collision just evicts the older
// candidate. No hash result alone can weld a seam.
const SLOTS: usize = 8192;

#[derive(Default)]
pub(in crate::scene::procedural_indoor) struct VertexReuse {
    slots: Vec<u32>,
    remap: Vec<u32>,
    kept: Vec<usize>,
}

impl VertexReuse {
    pub(in crate::scene::procedural_indoor) fn compact(
        &mut self,
        surface: HumanSurface,
        mesh: &mut Mesh,
        bindings: Option<&mut Vec<u16>>,
    ) {
        // Target surfaces emitted as triangle corners or overlapping strips.
        // In particular, gaze has an independent vertex-indexed eye rig.
        if !matches!(
            surface,
            HumanSurface::Skin
                | HumanSurface::Lip
                | HumanSurface::Top
                | HumanSurface::Shirt
                | HumanSurface::Trousers
                | HumanSurface::Seam
                | HumanSurface::Socks
                | HumanSurface::Hair
                | HumanSurface::FacialHair
        ) {
            return;
        }
        // Most hair and trim already share strip vertices. Only repack them
        // when pose updates can amortize the extra scan over repeated uploads.
        if bindings.is_none() && matches!(surface, HumanSurface::Hair | HumanSurface::Seam) {
            return;
        }
        // MikkTSpace can split otherwise identical vertices on UV mirrors.
        // Wait for its final repaired frame, including the handedness sign.
        let (
            Some(Values::Float32x3(positions)),
            Some(Values::Float32x3(normals)),
            Some(Values::Float32x2(uvs)),
            Some(Values::Float32x4(tangents)),
            Some(Indices::U32(_)),
        ) = (
            mesh.attribute(Mesh::ATTRIBUTE_POSITION),
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL),
            mesh.attribute(Mesh::ATTRIBUTE_UV_0),
            mesh.attribute(Mesh::ATTRIBUTE_TANGENT),
            mesh.indices(),
        )
        else {
            return;
        };
        let n = positions.len();
        if n < 128
            || mesh.attributes().count() != 4
            || normals.len() != n
            || uvs.len() != n
            || tangents.len() != n
            || bindings.as_ref().is_some_and(|ids| ids.len() != n)
        {
            return;
        }
        let positions: &[[u32; 3]] = bytemuck::cast_slice(positions);
        let normals: &[[u32; 3]] = bytemuck::cast_slice(normals);
        let uvs: &[[u32; 2]] = bytemuck::cast_slice(uvs);
        let tangents: &[[u32; 4]] = bytemuck::cast_slice(tangents);
        self.slots.clear();
        self.slots.resize(SLOTS, u32::MAX);
        self.remap.clear();
        self.kept.clear();
        self.remap.reserve(n);
        // Preserve the first occurrence order and include unreferenced vertices
        // in the scan: even those can contribute to a surface's motion bounds.
        for (i, &[x, y, z]) in positions.iter().enumerate() {
            let hash = (x ^ y.rotate_left(11) ^ z.rotate_left(22)).wrapping_mul(0x9e37_79b9);
            let slot = &mut self.slots[(hash >> (32 - SLOTS.ilog2())) as usize];
            let j = *slot as usize;
            if j < i
                && positions[i] == positions[j]
                && normals[i] == normals[j]
                && uvs[i] == uvs[j]
                && tangents[i] == tangents[j]
                && bindings.as_ref().is_none_or(|ids| ids[i] == ids[j])
            {
                self.remap.push(self.remap[j]);
            } else {
                *slot = i as u32;
                self.remap.push(self.kept.len() as u32);
                self.kept.push(i);
            }
        }
        if self.kept.len() == n {
            return;
        }
        for (_, values) in mesh.attributes_mut() {
            match values {
                Values::Float32x2(v) => self.gather(v),
                Values::Float32x3(v) => self.gather(v),
                Values::Float32x4(v) => self.gather(v),
                _ => unreachable!("checked fitted vertex layout"),
            }
        }
        if let Some(ids) = bindings {
            self.gather(ids);
        }
        let Some(Indices::U32(indices)) = mesh.indices_mut() else {
            unreachable!("checked fitted index layout")
        };
        for index in indices {
            *index = self.remap[*index as usize];
        }
    }

    fn gather<T: Copy>(&self, values: &mut Vec<T>) {
        for (dst, &src) in self.kept.iter().enumerate() {
            values[dst] = values[src];
        }
        values.truncate(self.kept.len());
        values.shrink_to_fit();
    }
}

#[cfg(test)]
pub(super) mod tests;
