//! Count references to each mesh, including repeated instances. Growing the
//! flattened scene by one mesh at a time doubles a large buffer at an arbitrary
//! room boundary. Keep the high-water capacity, without that extra doubling.
use super::*;

#[derive(Default)]
pub(super) struct Counts {
    pub vertices: usize,
    pub indices: usize,
    pub instances: usize,
}

impl Counts {
    pub fn for_meshes<'a>(meshes: impl Iterator<Item = &'a Mesh>) -> Result<Self, String> {
        let mut size = Self::default();
        for mesh in meshes {
            // Keep ordinary per-object validation, including the valid prefix
            // and diagnostic for a missing or malformed attribute.
            let Some(VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            size.add(
                positions.len(),
                mesh.indices().map_or(positions.len(), Indices::len),
            )?;
        }
        Ok(size)
    }

    fn add(&mut self, vertices: usize, indices: usize) -> Result<(), String> {
        if vertices > u32::MAX as usize - self.vertices
            || indices > u32::MAX as usize - self.indices
            || self.instances == u32::MAX as usize
        {
            return Err("ground truth geometry exceeds 32-bit draw ranges".into());
        }
        self.vertices += vertices;
        self.indices += indices;
        self.instances += 1;
        Ok(())
    }

    pub fn check_raster(&self, limits: &wgpu::Limits) -> Result<(), String> {
        let buffer = limits.max_buffer_size;
        let storage = buffer.min(limits.max_storage_buffer_binding_size);
        for (name, count, stride, limit) in [
            ("vertices", self.vertices, size_of::<Vertex>(), buffer),
            ("indices", self.indices, size_of::<u32>(), buffer),
            ("instances", self.instances, size_of::<Instance>(), storage),
        ] {
            if count as u64 > limit / stride as u64 {
                return Err(format!(
                    "ground truth {name} require {count} × {stride} bytes, device limit {limit}"
                ));
            }
        }
        Ok(())
    }

    pub fn reserve(&self, geometry: &mut ExtractedGeometry) -> Result<(), String> {
        geometry
            .vertices
            .try_reserve_exact(self.vertices)
            .map_err(|e| format!("ground truth vertex allocation failed: {e}"))?;
        geometry
            .indices
            .try_reserve_exact(self.indices)
            .map_err(|e| format!("ground truth index allocation failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattened_counts_reject_index_and_vertex_wrap_before_allocation() {
        for (v, i) in [(u32::MAX as usize, 3), (3, u32::MAX as usize)] {
            let mut counts = Counts::default();
            counts.add(v, i).unwrap();
            assert!(counts.add(3, 3).unwrap_err().contains("32-bit"));
        }
    }

    #[test]
    fn raster_checks_cover_instance_binding_and_each_draw_buffer() {
        let mut counts = Counts::default();
        counts.add(12, 84).unwrap();
        let limits = wgpu::Limits {
            max_buffer_size: 336,
            max_storage_buffer_binding_size: size_of::<Instance>() as u64,
            ..default()
        };
        counts.check_raster(&limits).unwrap();
        counts.indices += 1;
        assert!(counts
            .check_raster(&limits)
            .unwrap_err()
            .contains("indices"));
        counts.indices -= 1;
        counts.vertices += 1;
        assert!(counts
            .check_raster(&limits)
            .unwrap_err()
            .contains("vertices"));
        counts.vertices -= 1;
        counts.instances += 1;
        assert!(counts
            .check_raster(&limits)
            .unwrap_err()
            .contains("instances"));
    }
}
