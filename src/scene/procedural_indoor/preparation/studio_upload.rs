//! Spread render-world preparation over displayed frames. The prepared room owns
//! all strong handles until promotion or cancellation. No future entities render.
use super::*;
use bevy::platform::time::Instant;
use std::time::Duration;
mod cadence;
mod fence;
use cadence::Cadence;
pub use cadence::StudioUploadPolicy;
pub(in crate::scene::procedural_indoor) use fence::{install, UploadFence};

/// Live stores and upload pacing belong to the Studio, never to a worker
/// or to the public preparation API.
#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::scene::procedural_indoor) struct StudioAssets<'w> {
    images: ResMut<'w, Assets<Image>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    meshes: ResMut<'w, Assets<Mesh>>,
    future: ResMut<'w, residency::FutureAssets>,
    policy: Option<Res<'w, StudioUploadPolicy>>,
    image_policy: Option<Res<'w, IndoorImagePolicy>>,
    adapter: Option<Res<'w, bevy::render::renderer::RenderAdapterInfo>>,
    fence: Option<ResMut<'w, UploadFence>>,
}

impl StudioAssets<'_> {
    pub fn spawn(&self, key: &pipeline::Request) -> pipeline::PreparationJob {
        key.spawn(
            &self.images,
            &self.materials,
            &self.meshes,
            self.image_policy.as_deref().copied().unwrap_or_default(),
        )
    }
    pub fn cancel(&mut self) {
        self.future.material_bakes.clear();
    }

    /// Settle a finished CPU bake before replacing the current root. A
    /// finished Task can still contain a panic. Keep uploads moving while
    /// the bake runs and retain the completed image with the candidate.
    pub fn poll<'a>(
        &mut self,
        job: &'a mut pipeline::PreparationJob,
        #[cfg(not(target_arch = "wasm32"))] wait_for_lighting: bool,
    ) -> Option<Result<&'a mut PreparedIndoor, crate::sample::failure::CaptureError>> {
        let room = match job.poll()? {
            Ok(room) => room,
            Err(error) => return Some(Err(error.clone())),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if wait_for_lighting {
            if let Some(task) = &mut room.cpu_bake {
                match super::super::lighting::poll(room.manifest.seed, task, default()) {
                    Ok(Some(data)) => {
                        room.probes = Some((
                            self.images.add(data.image()),
                            data.transform(),
                            data.statistics,
                        ));
                        room.cpu_bake = None;
                        // Bevy gathers probes before uploading new images in
                        // the render world. Keep the current room for this
                        // extraction so a late bake cannot briefly specialize
                        // every new camera without its irradiance volume.
                        return None;
                    }
                    Ok(None) => {}
                    Err(error) => return Some(Err(error)),
                }
            }
        }
        Some(Ok(room))
    }
}

enum Asset {
    Image(AssetId<Image>),
    Mesh(AssetId<Mesh>),
    Material(AssetId<StandardMaterial>),
}
/// Counters belong to the seed, including any retry on the CPU. Keep
/// them separate from the job and its handles so promotion is lossless.
#[derive(Default)]
pub(in crate::scene::procedural_indoor) struct UploadTotals {
    pub batches: u32,
    pub bytes: u64,
}

pub(in crate::scene::procedural_indoor) struct Uploads {
    finished: bool,
    remaining: Vec<Asset>,
    recipes: usize,
    reflection_recipes: usize,
    cadence: Cadence,
}

impl Uploads {
    pub fn new(room: &PreparedIndoor) -> Self {
        // Publish a bake's own destinations together. An unrelated CPU texture
        // or large mesh must not serialize all uploads ahead of all GPU bakes.
        let bakes = &room.material_set.gpu_bakes;
        let mut seen = std::collections::HashSet::new();
        let destinations: Vec<_> = bakes
            .reflections()
            .iter()
            .flat_map(|r| &r.images)
            .chain(bakes.materials().iter().flat_map(|r| &r.images))
            .map(Handle::id)
            .filter(|id| room.images.entries.contains_key(id) && seen.insert(*id))
            .collect();
        let remaining = room
            .materials
            .entries
            .keys()
            .copied()
            .map(Asset::Material)
            .chain(room.meshes.entries.keys().copied().map(Asset::Mesh))
            .chain(
                room.images
                    .entries
                    .keys()
                    .filter(|id| !seen.contains(*id))
                    .copied()
                    .map(Asset::Image),
            )
            .chain(destinations.into_iter().rev().map(Asset::Image))
            .collect();
        Self {
            finished: false,
            remaining,
            recipes: 0,
            reflection_recipes: 0,
            cadence: Cadence::default(),
        }
    }
    pub fn remaining_assets(&self) -> usize {
        self.remaining.len()
    }
    /// Submit at most one batch per update. A delayed callback is only a
    /// pacing signal. GPU ordering and recipe readiness still gate handoff.
    pub fn stage(
        &mut self,
        room: &mut PreparedIndoor,
        assets: &mut StudioAssets,
        time: &crate::app::StudioTime,
        totals: &mut UploadTotals,
    ) -> bool {
        let delayed = assets.fence.as_ref().is_some_and(|f| !f.ready());
        let now = time.elapsed();
        if self.cadence.waiting(now, delayed) {
            return false;
        }
        if self.finished {
            return true;
        }
        let hardware = if assets.fence.is_some() {
            let policy = assets.policy.as_deref().copied().unwrap_or_default();
            assets
                .adapter
                .as_deref()
                .and_then(|info| policy.hardware(info))
        } else {
            None
        };
        let (limit, bytes_limit, slices) = self.cadence.next(now, time.delta(), hardware, delayed);
        // Check elapsed time after each insertion. Allow up to two ms
        // normally, three for a native hardware batch and at most six
        // when even a single display frame takes several seconds.
        let ticks = if bytes_limit > 12 * 1024 * 1024 {
            slices
        } else {
            slices.min(4)
        };
        let time_limit = Duration::from_micros(500 * ticks as u64);
        let start = Instant::now();
        let mut bytes = 0;
        // The byte budget also limits render-side pressure from a cheap main-world insert.
        // Always admit one asset, including an individual mesh larger than the budget.
        for _ in 0..limit {
            let Some(asset) = self.remaining.pop() else {
                break;
            };
            match asset {
                Asset::Image(id) => {
                    bytes += publish(
                        &mut room.images,
                        &mut assets.images,
                        id,
                        residency::image_upload_bytes,
                    )
                }
                Asset::Mesh(id) => {
                    bytes += publish(&mut room.meshes, &mut assets.meshes, id, |mesh| {
                        mesh.get_vertex_buffer_size() as u64 + indices::upload_bytes(mesh)
                    })
                }
                Asset::Material(id) => {
                    publish(&mut room.materials, &mut assets.materials, id, |_| 0);
                }
            }
            if bytes >= bytes_limit || start.elapsed() >= time_limit {
                break;
            }
        }
        let requested = &room.material_set.gpu_bakes;
        // Supply a small batch per rendered frame. Each recipe shares its original
        // completion flag with the room, so promotion cannot bake it twice.
        let staged = |handle: &Handle<Image>| !room.images.entries.contains_key(&handle.id());
        self.recipes += requested.materials()[self.recipes..]
            .iter()
            .take(slices)
            .take_while(|r| r.images.iter().all(staged))
            .count();
        self.reflection_recipes += usize::from(
            requested
                .reflections()
                .get(self.reflection_recipes)
                .is_some_and(|r| r.images.iter().all(staged)),
        );
        totals.batches += 1;
        totals.bytes += bytes;
        assets.future.material_bakes = requested.prefix(self.recipes, self.reflection_recipes);
        self.finished = self.remaining.is_empty()
            && self.recipes == requested.materials().len()
            && self.reflection_recipes == requested.reflections().len();
        if self.finished {
            debug!(
                seed = room.manifest.seed,
                batches = totals.batches,
                bytes = totals.bytes,
                "Studio finished staging room"
            );
        }
        if let Some(fence) = &mut assets.fence {
            if !delayed {
                fence.issue();
            }
            // The newly published assets still need a render extraction.
            return false;
        }
        self.finished
    }
}

fn publish<A: bevy::asset::Asset>(
    staged: &mut StagedAssets<A>,
    assets: &mut Assets<A>,
    id: AssetId<A>,
    size: impl FnOnce(&A) -> u64,
) -> u64 {
    let (handle, asset) = staged.entries.remove(&id).expect("owned studio upload");
    let bytes = size(&asset);
    assets
        .insert(id, asset)
        .expect("staged asset uses the live allocator");
    staged.resident.push(handle);
    bytes
}
