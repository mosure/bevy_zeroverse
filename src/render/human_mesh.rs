//! Keep a live person's updated body surfaces drawable under a finite upload budget.
use crate::scene::procedural_indoor::humans::IndoorHumanSurface;
use bevy::{
    ecs::system::StaticSystemParam,
    platform::collections::HashSet,
    prelude::*,
    render::{
        mesh::{allocator::allocate_and_free_meshes, RenderMesh},
        render_asset::{
            prepare_assets, ExtractedAssets, PrepareAssetError, RenderAsset,
            RenderAssetBytesPerFrame, RenderAssets,
        },
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};

#[derive(Resource, Default)]
struct ChangedSurfaces(HashSet<AssetId<Mesh>>);

#[cfg(all(feature = "viewer", not(target_arch = "wasm32")))]
mod stream;

pub(super) fn install(app: &mut App) {
    #[cfg(all(feature = "viewer", not(target_arch = "wasm32")))]
    let kiosk = app.world().contains_resource::<crate::app::KioskPlayback>();
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render
        .init_resource::<ChangedSurfaces>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            prepare
                .in_set(RenderSystems::PrepareAssets)
                .after(allocate_and_free_meshes)
                .before(prepare_assets::<RenderMesh>)
                .run_if(|changed: Res<ChangedSurfaces>| !changed.0.is_empty()),
        );
    #[cfg(all(feature = "viewer", not(target_arch = "wasm32")))]
    if kiosk {
        stream::install(render);
    }
}

#[allow(clippy::type_complexity)]
fn extract(
    budget: Extract<Res<RenderAssetBytesPerFrame>>,
    surfaces: Extract<Query<&Mesh3d, (With<IndoorHumanSurface>, Changed<Mesh3d>)>>,
    mut changed: ResMut<ChangedSurfaces>,
) {
    changed.0.clear();
    if budget.max_bytes.is_some() {
        changed.0.extend(surfaces.iter().map(|mesh| mesh.id()));
    }
}

fn prepare(
    changed: Res<ChangedSurfaces>,
    mut extracted: ResMut<ExtractedAssets<RenderMesh>>,
    mut resident: ResMut<RenderAssets<RenderMesh>>,
    params: StaticSystemParam<<RenderMesh as RenderAsset>::Param>,
) {
    // In Bevy 0.20 the mesh allocator has already uploaded the current vertex
    // and index buffers. Generic preparation removes the old RenderMesh before
    // checking the byte limit. Rewriting a deferred mesh on every pose then
    // discards its retry every frame. Publish the matching draw metadata now.
    // First uploads of unmodified meshes and all textures keep the normal budget.
    let mut params = params.into_inner();
    let mut retries = Vec::new();
    let extracted = &mut *extracted;
    for (id, mesh) in extracted.extracted.extract_if(.., |(id, _)| {
        extracted.modified.contains(id) && changed.0.contains(id) && !extracted.removed.contains(id)
    }) {
        match RenderMesh::prepare_asset(mesh, id, &mut params, resident.get(id)) {
            Ok(draw) => {
                resident.insert(id, draw);
            }
            Err(PrepareAssetError::RetryNextUpdate(mesh)) => retries.push((id, mesh)),
            Err(PrepareAssetError::AsBindGroupError(error)) => {
                resident.remove(id);
                error!("Could not prepare animated human mesh {id:?}: {error}");
            }
        }
    }
    // Keep added/modified IDs intact: stale entries in Bevy's own retry queue
    // must still be invalidated, including when a surface was already deferred.
    extracted.extracted.extend(retries);
}
