//! Spread render-world preparation over displayed frames. The prepared room owns
//! all strong handles until promotion or cancellation. No future entities render.
use super::*;
use bevy::platform::time::Instant;
use std::time::Duration;
pub(super) mod fence;
pub(in crate::scene::procedural_indoor) use fence::{install, UploadFence};

enum Asset {
    Image(AssetId<Image>),
    Mesh(AssetId<Mesh>),
    Material(AssetId<StandardMaterial>),
}
pub(in crate::scene::procedural_indoor) struct Uploads {
    pub finished: bool,
    pub last_batch: Option<Duration>,
    remaining: Vec<Asset>,
    recipes: usize,
    reflection_recipes: usize,
    cadence: Cadence,
}

#[derive(Default)]
struct Cadence([Duration; 2]);

impl Cadence {
    /// Assets, nominal bytes and bake slices. The queue fence can separate
    /// batches by several display frames. A single hitch must not cause a
    /// large catch-up burst, so use the fastest of three consecutive batches.
    fn budget(&mut self, frame: Duration) -> (usize, u64, usize) {
        const MIB: u64 = 1024 * 1024;
        let sustained = frame.min(self.0[0]).min(self.0[1]);
        self.0 = [self.0[1], frame];
        if sustained >= Duration::from_millis(48) {
            // Aim for 24 MiB/s even near the 80 ms pacing boundary. A 79/81
            // ms cadence used to alternate 1 MiB and 256 KiB indefinitely.
            // At 6–7 s per draw on software adapters there may be only four
            // full batches between the two small probes and the last fence.
            // Bound even sustained upload credit to two seconds.
            let ms = sustained.as_millis().min(2000) as u64;
            let bytes = 24 * MIB * ms / 1000;
            let assets = (ms * 2 / 5).max(24) as usize;
            let slices = (ms / 40).clamp(1, 8) as usize + ms.saturating_sub(1000) as usize / 250;
            (assets, bytes, slices)
        } else if frame >= Duration::from_millis(80) {
            (8, MIB / 4, 1)
        } else if frame > Duration::from_millis(32) {
            (24, MIB, 1)
        } else {
            (48, 2 * MIB, 2)
        }
    }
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
            last_batch: None,
            remaining,
            recipes: 0,
            reflection_recipes: 0,
            cadence: Cadence::default(),
        }
    }
    pub fn remaining_assets(&self) -> usize {
        self.remaining.len()
    }
    pub fn stage(
        &mut self,
        room: &mut PreparedIndoor,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
        meshes: &mut Assets<Mesh>,
        bakes: &mut materials::gpu::Requests,
        frame: Duration,
    ) -> bool {
        let (limit, bytes_limit, slices) = self.cadence.budget(frame);
        // Preserve the two-millisecond main-world cap at ordinary rates.
        // Even with multi-second frames never block longer than six ms
        // between individual insertions.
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
                    bytes += publish(&mut room.images, images, id, residency::image_upload_bytes)
                }
                Asset::Mesh(id) => {
                    bytes += publish(&mut room.meshes, meshes, id, |mesh| {
                        mesh.get_vertex_buffer_size() as u64
                            + mesh
                                .get_index_buffer_bytes()
                                .map_or(0, |indices| indices.len() as u64)
                    })
                }
                Asset::Material(id) => {
                    publish(&mut room.materials, materials, id, |_| 0);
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
        *bakes = requested.prefix(self.recipes, self.reflection_recipes);
        self.remaining.is_empty()
            && self.recipes == requested.materials().len()
            && self.reflection_recipes == requested.reflections().len()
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

#[cfg(test)]
mod tests {
    use super::Cadence;
    use std::time::Duration;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn slow_or_alternating_frames_keep_progress_without_an_upload_spike() {
        let mut c = Cadence::default();
        let mut budget = |ms| c.budget(Duration::from_millis(ms));
        assert_eq!(budget(16), (48, 2 * MIB, 2));
        assert_eq!(budget(4000), (8, MIB / 4, 1));
        assert_eq!(budget(16), (48, 2 * MIB, 2));
        budget(79);
        budget(81);
        for ms in [79, 81].into_iter().cycle().take(24) {
            let (assets, bytes, slices) = budget(ms);
            assert!((24..=48).contains(&assets));
            assert!((MIB * 7 / 4..=MIB * 2).contains(&bytes));
            assert!((1..=2).contains(&slices));
        }
        // One uncharacteristically long stall cannot itself raise the rate.
        assert!(budget(30_000).1 <= 2 * MIB);
        assert!(budget(30_000).1 <= 2 * MIB);
        assert_eq!(budget(30_000), (800, 48 * MIB, 12));
        assert_eq!(budget(12), (48, 2 * MIB, 2));
    }

    #[test]
    fn a_slow_adapter_has_room_for_the_last_fence_before_the_deadline() {
        let mut c = Cadence::default();
        let mut totals = (0, 0, 0);
        // Room 73 staged behind a full-HD fisheye on two CPU cores. Allow
        // 10 s for construction and reserve the last draw for completion.
        for ms in [10_000, 6500, 6500, 6500, 6500, 6500, 6500] {
            let (assets, bytes, slices) = c.budget(Duration::from_millis(ms));
            totals.0 += assets;
            totals.1 += bytes;
            totals.2 += slices;
        }
        assert!(totals.0 >= 1024 && totals.1 >= 144 * MIB && totals.2 >= 28);
        assert_eq!(c.budget(Duration::from_millis(1000)), (400, 24 * MIB, 8));
        assert_eq!(c.budget(Duration::from_millis(16)), (48, 2 * MIB, 2));
    }
}
