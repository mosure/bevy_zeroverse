//! Browser mesh work keeps Bevy's per-mesh MikkTSpace groups and scene order.
//! Share a worker round trip between large parts, without copying an entire
//! furnished room into the worker heap. Small parts use the local time slice.
const MIN_INDICES: usize = 6144;
const MAX_MESHES: usize = 24;
const MAX_BYTES: usize = 4 * 1024 * 1024;

fn batch_len(sizes: impl Iterator<Item = (usize, usize)>) -> usize {
    let mut bytes = 0;
    let mut meshes = 0;
    let mut count = 0;
    for (vertices, indices) in sizes {
        if indices >= MIN_INDICES {
            // Position, normal, UV and returned tangent, plus the index buffer.
            let size = vertices * 48 + indices * 4;
            if meshes != 0 && (meshes == MAX_MESHES || bytes + size > MAX_BYTES) {
                break;
            }
            bytes += size;
            meshes += 1;
        }
        count += 1;
    }
    count
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{batch_len, MIN_INDICES};
    use crate::scene::procedural_indoor::{
        geometry::Geometry,
        preparation::{cooperate, pipeline::browser},
    };
    use bevy::prelude::*;
    use wasm_bindgen::prelude::*;
    use web_sys::js_sys::{Array, Float32Array, Uint32Array};

    type Job = (Handle<Mesh>, Geometry);

    pub(in crate::scene::procedural_indoor::preparation) async fn realize(
        jobs: Vec<Job>,
    ) -> Result<Vec<(Handle<Mesh>, Mesh)>, String> {
        let mut ready = Vec::with_capacity(jobs.len());
        let mut jobs = jobs.into_iter();
        while !jobs.as_slice().is_empty() {
            let remaining = jobs.as_slice();
            let count = batch_len(
                remaining
                    .iter()
                    .map(|(_, g)| (g.positions.len(), g.indices.len())),
            );
            let results = prepare(&remaining[..count]).await?;
            let mut slot = 0;
            for (handle, geometry) in jobs.by_ref().take(count) {
                cooperate().await;
                let mesh = match &results {
                    Some(array) if geometry.indices.len() >= MIN_INDICES => {
                        let values =
                            decode(array.get(slot), geometry.positions.len()).ok_or_else(|| {
                                format!("tangents worker returned invalid plane {slot}")
                            })?;
                        slot += 1;
                        geometry
                            .into_mesh_base()
                            .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, values)
                    }
                    _ => geometry.into_mesh(),
                };
                ready.push((handle, mesh));
            }
        }
        Ok(ready)
    }

    async fn prepare(batch: &[Job]) -> Result<Option<Array>, String> {
        if !browser::worker_enabled() {
            return Ok(None);
        }
        let inputs = Array::new();
        for (_, geometry) in batch {
            if geometry.indices.len() < MIN_INDICES {
                continue;
            }
            cooperate().await;
            inputs.push(&Float32Array::from(geometry.positions.as_flattened()));
            inputs.push(&Float32Array::from(geometry.normals.as_flattened()));
            inputs.push(&Float32Array::from(geometry.uvs.as_flattened()));
            inputs.push(&Uint32Array::from(geometry.indices.as_slice()));
        }
        let count = inputs.length() / 4;
        if count == 0 {
            return Ok(None);
        }
        let Some(result) = browser::run("tangents", &inputs).await? else {
            return Ok(None);
        };
        let result = result
            .dyn_into::<Array>()
            .map_err(|_| "tangents worker returned a non-array result")?;
        if result.length() != count {
            return Err("tangents worker returned an unexpected plane count".into());
        }
        Ok(Some(result))
    }

    fn decode(result: JsValue, vertices: usize) -> Option<Vec<[f32; 4]>> {
        let floats = result.dyn_into::<Float32Array>().ok()?;
        if floats.length() as usize != vertices * 4 {
            return None;
        }
        let values = floats.to_vec();
        if values.as_chunks::<4>().0.iter().any(|&[x, y, z, w]| {
            w.abs() != 1. || !(0.99..=1.01).contains(&Vec3::new(x, y, z).length_squared())
        }) {
            return None;
        }
        bytemuck::allocation::try_cast_vec(values).ok()
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) use web::realize;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_batches_preserve_interleaved_local_jobs_and_oversized_parts() {
        let small = (3, 3);
        let mesh = (2048, MIN_INDICES);
        let large = (MAX_BYTES / 48, MIN_INDICES);
        assert_eq!(batch_len([small, mesh, small, mesh].into_iter()), 4);
        assert_eq!(batch_len([small, large, small, mesh].into_iter()), 3);
        assert_eq!(batch_len([large, large].into_iter()), 1);
        assert_eq!(batch_len(std::iter::repeat_n(mesh, 100)), MAX_MESHES);
        assert_eq!(batch_len(std::iter::repeat_n((32_768, MIN_INDICES), 4)), 2);
        assert_eq!(batch_len(std::iter::repeat_n(small, 2500)), 2500);
    }
}
