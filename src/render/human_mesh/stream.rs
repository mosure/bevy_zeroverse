//! Reuse Bevy's resident slices for CPU-posed kiosk actors. The normal 0.20
//! mesh allocator frees and repacks both slabs on every Modified event, even
//! when a pose only changed vertex attributes.
use super::*;
use crate::scene::procedural_indoor::humans::activity::runtime::Participant;
use bevy::{
    mesh::MeshVertexBufferLayouts,
    platform::collections::HashMap,
    render::{mesh::allocator::MeshAllocator, renderer::RenderQueue},
};

const INDEX_BUDGET: usize = 8 * 1024 * 1024;

#[cfg(any(test, target_arch = "wasm32"))]
mod batch;
mod vertices;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[derive(Default, Resource)]
struct Poses {
    live: HashSet<AssetId<Mesh>>,
    // Exact comparison, including for a mesh replaced with the same index count.
    indices: HashMap<AssetId<Mesh>, Box<[u8]>>,
    updated: Vec<(AssetId<Mesh>, Mesh)>,
}

pub(super) fn install(render: &mut SubApp) {
    render
        .init_resource::<Poses>()
        .add_systems(ExtractSchedule, actors)
        .add_systems(
            Render,
            (
                stream.before(allocate_and_free_meshes),
                restore
                    .after(allocate_and_free_meshes)
                    .before(super::prepare),
            )
                .in_set(RenderSystems::PrepareAssets),
        );
}

#[allow(clippy::type_complexity)]
fn actors(
    surfaces: Extract<Query<(&Mesh3d, &ChildOf), With<IndoorHumanSurface>>>,
    participants: Extract<Query<(), With<Participant>>>,
    lighting: Extract<Option<Res<crate::render::lighting::SolariPreviewStatus>>>,
    mut poses: ResMut<Poses>,
) {
    poses.live.clear();
    if lighting.as_ref().is_none_or(|s| !s.active) {
        poses.live.extend(
            surfaces
                .iter()
                .filter(|(_, owner)| participants.contains(owner.parent()))
                .map(|(mesh, _)| mesh.id()),
        );
    }
}

#[cfg_attr(target_arch = "wasm32", allow(clippy::too_many_arguments))]
fn stream(
    mut poses: ResMut<Poses>,
    changed: Res<ChangedSurfaces>,
    mut assets: ResMut<ExtractedAssets<RenderMesh>>,
    resident: Res<RenderAssets<RenderMesh>>,
    allocator: Res<MeshAllocator>,
    mut layouts: ResMut<MeshVertexBufferLayouts>,
    queue: Res<RenderQueue>,
    #[cfg(target_arch = "wasm32")] device: Res<bevy::render::renderer::RenderDevice>,
) {
    let Poses {
        live,
        indices,
        updated,
    } = &mut *poses;
    let ExtractedAssets {
        extracted,
        added,
        modified,
        removed,
    } = &mut *assets;
    indices.retain(|id, _| {
        live.contains(id) && !removed.contains(id) && (!modified.contains(id) || added.contains(id))
    });
    if live.is_empty() {
        return;
    }
    #[cfg(target_arch = "wasm32")]
    let mut targets = Vec::new();
    let mut used = indices.values().map(|data| data.len()).sum::<usize>();
    updated.extend(extracted.extract_if(.., |(id, mesh)| {
        if !live.contains(id) {
            return false;
        }
        let bytes = mesh.get_index_buffer_bytes().unwrap_or_default();
        if indices.get(id).is_none_or(|prev| prev.as_ref() != bytes) {
            if let Some(old) = indices.remove(id) {
                used -= old.len();
            }
            if !bytes.is_empty() && bytes.len() <= INDEX_BUDGET - used {
                indices.insert(*id, bytes.into());
                used += bytes.len();
            }
            return false;
        }
        if !changed.ids.contains(id)
            || !modified.contains(id)
            || !added.contains(id)
            || removed.contains(id)
        {
            return false;
        }
        let Some(slot) = destination(*id, mesh, &resident, &allocator, &mut layouts) else {
            return false;
        };
        #[cfg(not(target_arch = "wasm32"))]
        if slot.write(mesh, &queue).is_none() {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        targets.push(slot);
        // These sets tell Bevy which slab slots to free. Only exclude the
        // mesh during allocation, never during metadata or retry processing.
        added.remove(id);
        modified.remove(id);
        true
    }));
    // Vec::extract_if returns assets in the same order as their destinations.
    #[cfg(target_arch = "wasm32")]
    if batch::upload(&device, &queue, &targets, updated).is_none() {
        // Give the allocator all events back if a write could not be staged.
        restore_events(updated, &mut assets);
    }
}

struct Destination<'a> {
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: wgpu::BufferSize,
}

impl Destination<'_> {
    fn write(&self, mesh: &Mesh, queue: &RenderQueue) -> Option<()> {
        let mut write = queue.write_buffer_with(self.buffer, self.offset, self.size)?;
        vertices::pack(mesh, write.slice(..));
        Some(())
    }
}

fn destination<'a>(
    id: AssetId<Mesh>,
    mesh: &Mesh,
    resident: &RenderAssets<RenderMesh>,
    allocator: &'a MeshAllocator,
    layouts: &mut MeshVertexBufferLayouts,
) -> Option<Destination<'a>> {
    let draw = resident.get(id)?;
    let vertices = allocator.mesh_vertex_slice(&id)?;
    let indices = mesh.indices()?;
    let size = wgpu::BufferSize::new(mesh.get_vertex_buffer_size() as u64)?;
    let offset = u64::from(vertices.range.start) * mesh.get_vertex_size();
    if draw.has_morph_targets()
        || mesh.final_aabb.is_some()
        || mesh.final_uv_ranges.iter().any(Option::is_some)
        || allocator.mesh_metadata_slice(&id).is_some()
        || draw.primitive_topology() != mesh.primitive_topology()
        || draw.vertex_count as usize != mesh.count_vertices()
        || draw.vertex_count as usize != vertices.range.len()
        || draw.index_format() != Some(indices.into())
        || allocator.mesh_index_slice(&id)?.range.len() < indices.len()
        || draw.layout != mesh.get_mesh_vertex_buffer_layout(layouts)
        || !vertices
            .buffer
            .usage()
            .contains(wgpu::BufferUsages::COPY_DST)
        || !(offset | size.get()).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        || offset.checked_add(size.get())? > vertices.buffer.size()
    {
        return None;
    }
    // Same byte layout and queue as Bevy. A subsequent slab growth copy on that
    // queue sees the new pose. Never hold a slice or buffer across frames.
    Some(Destination {
        buffer: vertices.buffer,
        offset,
        size,
    })
}

fn restore(mut poses: ResMut<Poses>, mut assets: ResMut<ExtractedAssets<RenderMesh>>) {
    if !poses.updated.is_empty() {
        trace!(
            meshes = poses.updated.len(),
            index_bytes_reused = poses
                .updated
                .iter()
                .filter_map(|(_, mesh)| mesh.get_index_buffer_bytes())
                .map(<[u8]>::len)
                .sum::<usize>(),
            "Updated posed vertex slices"
        );
    }
    restore_events(&mut poses.updated, &mut assets);
}

fn restore_events(
    updated: &mut Vec<(AssetId<Mesh>, Mesh)>,
    assets: &mut ExtractedAssets<RenderMesh>,
) {
    for (id, mesh) in updated.drain(..) {
        assets.added.insert(id);
        assets.modified.insert(id);
        assets.extracted.push((id, mesh));
    }
}
