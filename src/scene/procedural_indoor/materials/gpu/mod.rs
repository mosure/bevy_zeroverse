//! Once-per-recipe GPU baking into ordinary cached PBR images. Rendering needs no readback.
//! CPU-only preparation/export and unsupported programs retain the exact CPU path.
mod kernel;
mod recipe;
mod render;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
use super::{program::MaterialRecipe, MapType};
use bevy::prelude::*;
pub(super) use render::ExtractedBakes;
pub(crate) use render::MaterialBakePlugin;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

#[derive(Resource, Default)]
pub(crate) struct MaterialComputeAvailable(pub bool);

#[derive(Default)]
struct Status {
    encoded: AtomicBool,
    error: Mutex<Option<String>>,
}
#[derive(Clone)]
pub(crate) struct Request {
    pub images: [Handle<Image>; 3],
    normal_output: bool,
    recipe: recipe::Recipe,
    /// Exactly the CPU transport's existing point-sampled 32x32 albedo contract.
    albedo: Arc<Vec<[u8; 3]>>,
    status: Arc<Status>,
}
#[derive(Clone, Default)]
struct Batch {
    materials: Vec<Request>,
    reflections: Vec<super::environment::gpu::Request>,
}

/// The main world, render world and prefetched room share the recipes and completion flags.
/// Studio can reveal a prefix of each list as the corresponding images become resident.
#[derive(Resource, Clone, Default)]
pub(crate) struct Requests {
    batch: Option<Arc<Batch>>,
    materials: usize,
    reflections: usize,
}
impl Requests {
    pub(crate) fn materials(&self) -> &[Request] {
        self.batch
            .as_ref()
            .map_or(&[], |b| &b.materials[..self.materials])
    }
    pub(crate) fn reflections(&self) -> &[super::environment::gpu::Request] {
        self.batch
            .as_ref()
            .map_or(&[], |b| &b.reflections[..self.reflections])
    }
    fn edit(&mut self) -> &mut Batch {
        let batch = Arc::make_mut(self.batch.get_or_insert_with(Arc::default));
        batch.materials.truncate(self.materials);
        batch.reflections.truncate(self.reflections);
        batch
    }
    fn push_material(&mut self, request: Request) {
        self.edit().materials.push(request);
        self.materials += 1;
    }
    pub(super) fn push_reflection(&mut self, request: super::environment::gpu::Request) {
        self.edit().reflections.push(request);
        self.reflections += 1;
    }
    pub(crate) fn prefix(&self, materials: usize, reflections: usize) -> Self {
        assert!(materials <= self.materials && reflections <= self.reflections);
        if materials == 0 && reflections == 0 {
            return Self::default();
        }
        Self {
            batch: self.batch.clone(),
            materials,
            reflections,
        }
    }
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
    pub(crate) fn ready(&self) -> bool {
        self.materials()
            .iter()
            .all(|r| r.status.encoded.load(Ordering::Acquire))
            && self.reflections().iter().all(|r| r.ready())
    }
    pub(crate) fn failure(&self) -> Option<String> {
        self.materials()
            .iter()
            .find_map(|r| r.status.error.lock().unwrap().clone())
            .or_else(|| self.reflections().iter().find_map(|r| r.failure()))
    }
    pub(crate) fn albedo(&self, id: AssetId<Image>) -> Option<&[[u8; 3]]> {
        self.materials()
            .iter()
            .find(|r| r.images[0].id() == id)
            .map(|r| r.albedo.as_slice())
    }
}

/// Only staged rooms own a rollback boundary for a failed module worker.
/// Standalone builders remain infallible, including on the web.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum MapSchedule {
    Inline,
    #[cfg(target_arch = "wasm32")]
    Cooperative,
    #[cfg(target_arch = "wasm32")]
    Worker,
}

pub(super) enum Maps {
    Cpu(Box<[Image; 3]>),
    Gpu(Box<Plan>),
}
pub(super) struct Plan {
    recipe: recipe::Recipe,
    albedo: Vec<[u8; 3]>,
    normal_output: bool,
}
impl Maps {
    pub(super) fn prepare(r: &MaterialRecipe, floor: u32, gpu: bool) -> Self {
        Self::gpu_plan(r, floor, gpu).unwrap_or_else(|| Self::Cpu(Box::new(r.maps(floor))))
    }
    pub(super) fn gpu_plan(r: &MaterialRecipe, floor: u32, gpu: bool) -> Option<Self> {
        if !gpu {
            return None;
        }
        let recipe = recipe::Recipe::new(r, floor)?;
        let n = r.map_size(floor);
        // The transport proxy samples the same material program as the
        // full CPU map. Reuse its immutable evaluator rather than
        // reconstructing per-recipe constants at every proxy texel.
        let prepared = r.prepare_texels(floor);
        let mut albedo = Vec::with_capacity(1024);
        for y in 0..32 {
            for x in 0..32 {
                // Retain original texel-grid coordinates, truncation, and later sRGB decoding.
                let t = r.texel_prepared(
                    (x * n / 32) as f32 / n as f32,
                    (y * n / 32) as f32 / n as f32,
                    floor,
                    prepared.as_ref(),
                );
                albedo.push(t.color.map(|v| (v.clamp(0., 1.) * 255.) as u8));
            }
        }
        Some(Self::Gpu(Box::new(Plan {
            recipe,
            albedo,
            // Polished chrome intentionally has no normal texture: RGBA8
            // quantization would exaggerate its microscopic slopes.
            normal_output: r.surface != super::Surface::Chrome,
        })))
    }
    pub(super) async fn scheduled(
        r: &MaterialRecipe,
        floor: u32,
        gpu: bool,
        schedule: MapSchedule,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        if schedule == MapSchedule::Worker {
            if let Some(plan) = Self::gpu_plan(r, floor, gpu) {
                return Ok(plan);
            }
            return Ok(Self::Cpu(Box::new(
                super::browser_maps::prepare(r.surface, floor, r.seed, r.roughness, Some(r))
                    .await?,
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = schedule;
        Ok(Self::prepare(r, floor, gpu))
    }
    pub(super) fn insert(
        self,
        images: &mut impl super::super::preparation::AssetStore<Image>,
        requests: &mut Requests,
    ) -> [Handle<Image>; 3] {
        match self {
            Self::Cpu(maps) => (*maps).map(|m| images.add(m)),
            Self::Gpu(plan) => {
                let handles = [MapType::Color, MapType::Normal, MapType::Data].map(|kind| {
                    if matches!(kind, MapType::Normal) && !plan.normal_output {
                        return Handle::default();
                    }
                    let mut image = super::mip_chain_image(Vec::new(), plan.recipe.meta[1], kind);
                    if plan.recipe.carpet_meta[3] != 0 {
                        super::clamp_sampler(&mut image);
                    }
                    image.data = None;
                    image.texture_descriptor.usage |=
                        bevy::render::render_resource::TextureUsages::COPY_SRC;
                    images.add(image)
                });
                requests.push_material(Request {
                    images: handles.clone(),
                    normal_output: plan.normal_output,
                    recipe: plan.recipe,
                    albedo: Arc::new(plan.albedo),
                    status: Arc::default(),
                });
                handles
            }
        }
    }
}

/// Actual per-room GPU coverage, independent of the requested configuration.
#[derive(Resource, Clone, Copy, Debug, Default, serde::Serialize)]
pub struct MaterialBakeStatistics {
    pub gpu_materials: usize,
    pub synthesized_base_texels: u64,
}
impl Requests {
    pub(crate) fn statistics(&self) -> MaterialBakeStatistics {
        MaterialBakeStatistics {
            gpu_materials: self.materials,
            synthesized_base_texels: self
                .materials()
                .iter()
                .map(|r| u64::from(r.recipe.meta[1]).pow(2))
                .sum(),
        }
    }
}
