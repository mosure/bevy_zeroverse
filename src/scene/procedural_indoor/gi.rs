//! Deterministic diffuse light transport for generated static rooms.
//!
//! The baker traces the same triangle assemblies that are rendered. Next-event
//! estimation uses the renderer's photometric lights; cosine-weighted paths
//! transport reflected light for a bounded number of bounces. Six cosine
//! convolutions are stored as Bevy ambient cubes, in cd/m² (irradiance / π).
//! This is diffuse baked GI, not a replacement for a full specular path tracer.
mod assembly;
pub(crate) use assembly::GeometryTransport;
mod bvh;
#[cfg(not(target_arch = "wasm32"))]
mod cpu;
#[cfg(not(target_arch = "wasm32"))]
mod packet;
mod probe_domain;
mod probe_filter;
mod relocation;
use probe_domain::ProbeDomain;
mod material;
#[cfg(not(target_arch = "wasm32"))]
use material::TransportMap;
use material::{DiffuseMaterial, EmissionMap};
mod reflection_emitters;
mod reflection_rays;
mod texture_address;
pub(crate) use reflection_emitters::ReflectionEmitters;
use texture_address::TextureAddress;
#[cfg(not(target_arch = "wasm32"))]
mod transport;
#[cfg(not(target_arch = "wasm32"))]
use transport::{TransportNode, TransportTree, TransportTriangle};
#[cfg(not(target_arch = "wasm32"))]
pub mod gpu;
#[cfg(test)]
mod probe_classification;
use super::{
    architecture,
    layout::IndoorManifest,
    materials::{IndoorMaterials, Surface},
    objects::{self, Assembly},
};
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    math::Affine2,
    platform::time::Instant,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BakeSettings {
    pub spacing: f32,
    pub rays_per_probe: u32,
    pub diffuse_bounces: u32,
    pub workers: usize,
}

impl Default for BakeSettings {
    fn default() -> Self {
        Self {
            spacing: 0.85,
            rays_per_probe: 256,
            diffuse_bounces: 3,
            workers: 8,
        }
    }
}

const CPU_PROBE_LIMIT: u32 = 100_000;
#[cfg(not(target_arch = "wasm32"))]
const GPU_PROBE_LIMIT: u32 = u16::MAX as u32; // packed relocation slots

impl BakeSettings {
    // Use the GPU transport's existing ray ceiling for live capture on either
    // backend. A standalone CPU bake can still request its full offline budget.
    pub(super) fn validate_capture(&self) -> Result<(), String> {
        self.validate_budget(65_536)
    }

    fn validate_budget(&self, max_rays: u32) -> Result<(), String> {
        if !self.spacing.is_finite() || self.spacing < 0.2 {
            return Err("irradiance probe spacing must be finite and at least 0.2 m".into());
        }
        if !(16..=max_rays).contains(&self.rays_per_probe) {
            return Err(format!(
                "irradiance rays per probe must be in 16..={max_rays} (got {})",
                self.rays_per_probe
            ));
        }
        if !(1..=32).contains(&self.diffuse_bounces) {
            return Err("irradiance diffuse bounces must be in 1..=32".into());
        }
        Ok(())
    }

    fn resolution(&self, min: Vec3, max: Vec3, limit: u32) -> Result<UVec3, String> {
        let extent = max - min;
        if !extent.is_finite() || extent.min_element() <= 0. {
            return Err("irradiance volume bounds must have finite positive extent".into());
        }
        let n = (extent / self.spacing)
            .ceil()
            .as_uvec3()
            .max(UVec3::splat(2));
        if n.x
            .checked_mul(n.y)
            .and_then(|xy| xy.checked_mul(n.z))
            .is_none_or(|count| count > limit)
        {
            return Err(format!(
                "irradiance grid {} × {} × {} at spacing {} m exceeds the {limit}-probe budget",
                n.x, n.y, n.z, self.spacing
            ));
        }
        Ok(n)
    }

    pub(super) fn validate_room(&self, scene: &IndoorManifest) -> Result<(), String> {
        let (min, max) = probe_bounds(scene);
        self.resolution(min, max, CPU_PROBE_LIMIT).map(|_| ())
    }
}

fn probe_bounds(scene: &IndoorManifest) -> (Vec3, Vec3) {
    (
        Vec3::new(
            -scene.room_size.x * 0.5 - 0.10,
            scene.envelope.as_ref().map_or(0., |e| e.minimum_floor()) - 0.10,
            -scene.room_size.z * 0.5 - 0.10,
        ),
        Vec3::new(
            scene.room_size.x * 0.5 + 0.10,
            scene.room_size.y + 0.10,
            scene.room_size.z * 0.5 + scene.adjoining_space().max_depth() + 0.10,
        ),
    )
}

/// Runtime override for controlled experiments or a larger offline bake budget.
/// Portable and Wasm still omit irradiance volumes regardless of this resource.
#[derive(Resource, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct IndoorGiSettings {
    pub enabled: bool,
    pub bake: BakeSettings,
    /// Keep the CPU path available as a correctness oracle and explicit fallback.
    pub gpu: bool,
}

impl Default for IndoorGiSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            bake: BakeSettings::default(),
            gpu: true,
        }
    }
}

/// Every input affecting transport is part of the cache identity. Float bit
/// patterns avoid approximate matches between distinct dataset configurations.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefetchKey {
    pub seed: u64,
    pub layout: super::layout::IndoorLayout,
    pub density_bits: u32,
    pub human_density_bits: u32,
    pub cameras: usize,
    pub rotation_augmentation: bool,
    pub settings: BakeSettings,
}

/// At most one CPU preparation task exists. It owns no GPU assets and is never
/// detached or replaced while running, including randomly indexed workloads.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Resource, Default)]
pub struct GiPrefetch {
    task: Option<(PrefetchKey, bevy::tasks::Task<Result<ProbeData, String>>)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GiPrefetch {
    pub fn take(&mut self, key: &PrefetchKey) -> Option<ProbeData> {
        if !self
            .task
            .as_ref()
            .is_some_and(|(pending, _)| pending == key)
        {
            return None;
        }
        let (_, task) = self.task.take().unwrap();
        let started = Instant::now();
        match futures_lite::future::block_on(task) {
            Ok(mut data) => {
                data.statistics.prefetch_hit = true;
                data.statistics.prefetch_wait_ms = started.elapsed().as_secs_f64() * 1000.0;
                Some(data)
            }
            Err(error) => {
                warn!("indoor GI prefetch rejected: {error}");
                None
            }
        }
    }

    pub fn prepare(&mut self, key: PrefetchKey) {
        if self
            .task
            .as_ref()
            .is_some_and(|(_, task)| !task.is_finished())
        {
            return;
        }
        self.task = None;
        let input = key.clone();
        let task = bevy::tasks::AsyncComputeTaskPool::get().spawn(async move {
            use rand::Rng as _;
            let mut scene = IndoorManifest::generate_with_humans(
                input.seed,
                input.layout,
                f32::from_bits(input.density_bits),
                input.cameras,
                f32::from_bits(input.human_density_bits),
            )?;
            super::validation::validate_layout(&scene)?;
            if input.rotation_augmentation {
                scene.world_yaw = super::layout::stream(input.seed, 11).random_range(0.0..TAU);
            }
            let transport = {
                // Content has a larger namespace than furniture finishes. Use
                // the same consumed-slot selection as on-demand preparation;
                // baking the full compatibility palette would waste maps here.
                let (geometry, _) = super::preparation::SceneGeometry::build(&scene).await;
                let selection = geometry.material_selection(&scene);
                let mut images = Assets::default();
                let mut materials = Assets::default();
                let set = IndoorMaterials::build_async_with_selection(
                    &scene,
                    super::IndoorQuality::Auto,
                    &mut images,
                    &mut materials,
                    Some(&selection),
                    Some(&geometry.groom_lines(&scene)),
                    false,
                )
                .await?;
                BakeScene::from_geometry(&scene, &set, &materials, &images, &[], &geometry)
            };
            Ok(transport.bake(input.settings, input.seed))
        });
        self.task = Some((key, task));
    }
}

#[derive(Clone, Debug, Default, Resource, serde::Serialize, serde::Deserialize)]
pub struct BakeStatistics {
    pub backend: String,
    pub triangles: usize,
    pub probes: usize,
    pub relocated_probes: usize,
    /// Historical ray-budget field. GPU captures report the budget over all grid slots.
    pub primary_rays: u64,
    /// Actual primary paths evaluated by the backend, excluding shared results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traced_primary_rays: Option<u64>,
    pub diffuse_bounces: u32,
    pub texture_bytes: usize,
    pub preparation_ms: f64,
    pub bake_ms: Option<f64>,
    pub mean_radiance: Option<[f32; 3]>,
    /// Transport input bytes. The GPU backend counts the bound uniform and
    /// input buffers, including the minimum binding for each empty array.
    /// GPU-only reconstruction scratch is counted in prefetch residency.
    pub transport_bytes: usize,
    pub prefetch_hit: bool,
    pub prefetch_wait_ms: f64,
}

/// CPU-only result: can be prepared on a bounded background worker and uploaded
/// only when the matching scene is ready. No GPU handles or ECS world are held.
pub struct ProbeData {
    pub resolution: UVec3,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub values: Vec<[Vec3; 6]>,
    pub statistics: BakeStatistics,
}

fn probe_image(n: UVec3) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width: n.x,
            height: n.y * 2,
            depth_or_array_layers: n.z * 3,
        },
        TextureDimension::D3,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

fn probe_transform(min: Vec3, max: Vec3) -> Transform {
    Transform::from_translation((min + max) * 0.5).with_scale(max - min)
}

impl ProbeData {
    pub fn image(&self) -> Image {
        let n = self.resolution;
        let mut image = probe_image(n);
        let mut bytes = vec![0; (n.x * n.y * n.z * 6) as usize * 8];
        let (pixels, _) = bytes.as_chunks_mut::<8>();
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    let p = &self.values[((z * n.y + y) * n.x + x) as usize];
                    for (face, value) in p.iter().enumerate() {
                        // Shader ordering, not the contradictory prose in Bevy's
                        // module docs: positive lobes first, negative at y + Ry.
                        let yy = y + (face as u32 % 2) * n.y;
                        let zz = z + (face as u32 / 2) * n.z;
                        pixels[((zz * n.y * 2 + yy) * n.x + x) as usize] = bytemuck::cast([
                            half::f16::from_f32(value.x).to_bits(),
                            half::f16::from_f32(value.y).to_bits(),
                            half::f16::from_f32(value.z).to_bits(),
                            half::f16::ONE.to_bits(),
                        ]);
                    }
                }
            }
        }
        image.data = Some(bytes);
        image
    }

    pub fn transform(&self) -> Transform {
        probe_transform(self.bounds_min, self.bounds_max)
    }

    pub fn sample(&self, point: Vec3, normal: Vec3) -> Vec3 {
        let n = self.resolution;
        let p = ((point - self.bounds_min) / (self.bounds_max - self.bounds_min) * n.as_vec3()
            - Vec3::splat(0.5))
        .clamp(Vec3::ZERO, n.as_vec3() - Vec3::ONE);
        let lo = p.floor().as_uvec3();
        let hi = (lo + UVec3::ONE).min(n - UVec3::ONE);
        let f = p.fract();
        let mut result = Vec3::ZERO;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let x = if dx == 0 { lo.x } else { hi.x };
                    let y = if dy == 0 { lo.y } else { hi.y };
                    let z = if dz == 0 { lo.z } else { hi.z };
                    let weight = if dx == 0 { 1.0 - f.x } else { f.x }
                        * if dy == 0 { 1.0 - f.y } else { f.y }
                        * if dz == 0 { 1.0 - f.z } else { f.z };
                    let v = &self.values[((z * n.y + y) * n.x + x) as usize];
                    result += weight
                        * (v[usize::from(normal.x < 0.0)] * normal.x.powi(2)
                            + v[2 + usize::from(normal.y < 0.0)] * normal.y.powi(2)
                            + v[4 + usize::from(normal.z < 0.0)] * normal.z.powi(2));
                }
            }
        }
        result
    }
}

#[derive(Clone, Copy)]
struct Triangle {
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
    uv: [Vec2; 3],
    normal: Vec3,
    material: usize,
}

impl Triangle {
    fn bounds(&self) -> (Vec3, Vec3) {
        (
            self.a.min(self.a + self.ab).min(self.a + self.ac),
            self.a.max(self.a + self.ab).max(self.a + self.ac),
        )
    }
    fn hit(&self, origin: Vec3, direction: Vec3, max: f32) -> Option<(f32, Vec2)> {
        triangle_hit(self.a, self.ab, self.ac, origin, direction, max)
    }
}

// Share the exact arithmetic/tolerances between closest-hit and compact shadow
// triangles. No changes to barycentric tests, hit distances or tie handling.
#[inline]
fn triangle_hit(
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
    origin: Vec3,
    direction: Vec3,
    max: f32,
) -> Option<(f32, Vec2)> {
    let p = direction.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-9 {
        return None;
    }
    let inverse = det.recip();
    let t = origin - a;
    let u = t.dot(p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = t.cross(ab);
    let v = direction.dot(q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = ac.dot(q) * inverse;
    (distance > 0.0002 && distance < max).then_some((distance, Vec2::new(u, v)))
}

struct Node {
    lo: Vec3,
    hi: Vec3,
    start: usize,
    count: usize,
    right: usize,
    axis: usize,
}
#[inline]
fn intersects_bounds(lo: Vec3, hi: Vec3, origin: Vec3, inverse: Vec3, max: f32) -> bool {
    let a = (lo - origin) * inverse;
    let b = (hi - origin) * inverse;
    let near = a.min(b).max_element().max(0.0);
    let far = a.max(b).min_element().min(max);
    near <= far
}

// Shared traversal keeps reflection emitters on the same scalar ray/triangle contract.
fn trace_triangles<const CULL_BACK: bool>(
    triangles: &[Triangle],
    nodes: &[Node],
    origin: Vec3,
    direction: Vec3,
    mut max: f32,
    any: bool,
) -> Option<(usize, f32, Vec2)> {
    if nodes.is_empty() {
        return None;
    }
    let inverse = direction.recip();
    let mut stack = [0usize; 64];
    let mut len = 1;
    let mut result = None;
    while len > 0 {
        len -= 1;
        let index = stack[len];
        let node = &nodes[index];
        if !intersects_bounds(node.lo, node.hi, origin, inverse, max) {
            continue;
        }
        if node.count > 0 {
            for (offset, triangle) in triangles[node.start..node.start + node.count]
                .iter()
                .enumerate()
            {
                if CULL_BACK && triangle.normal.dot(direction) >= 0.0 {
                    continue;
                }
                let i = node.start + offset;
                if let Some((distance, uv)) = triangle.hit(origin, direction, max) {
                    if any {
                        return Some((i, distance, uv));
                    }
                    max = distance;
                    result = Some((i, distance, uv));
                }
            }
        } else {
            // Closest near hits clip traversal of the far half; shadow
            // queries can return as soon as any occluder is encountered.
            let (near, far) = if direction[node.axis] >= 0.0 {
                (index + 1, node.right)
            } else {
                (node.right, index + 1)
            };
            stack[len] = far;
            stack[len + 1] = near;
            len += 2;
        }
    }
    result
}

fn decorative_emitter_slot(label: &str) -> Option<usize> {
    if label.split('#').any(|tag| tag == "practical") {
        return None;
    }
    if !matches!(
        label.split('#').next()?,
        "exit_sign" | "fire_alarm" | "fire_detector" | "string_lights"
    ) {
        return None;
    }
    super::materials::emitters::transport_slot(label)
}

#[derive(Clone, Copy)]
struct LocalLight {
    direction: Vec3,
    position: Vec3,
    color: Vec3,
    candela: f32,
    range: f32,
    spot: bool,
    inner_cos: f32,
    outer_cos: f32,
}

impl From<objects::equipment::signals::strings::BulbLight> for LocalLight {
    fn from(light: objects::equipment::signals::strings::BulbLight) -> Self {
        let [inner_cos, outer_cos] = light.cone.map_or([1., 0.], |[i, o]| [i.cos(), o.cos()]);
        Self {
            direction: light.axis,
            position: light.position,
            color: linear(light.color),
            candela: light.candela,
            range: light.range,
            spot: light.cone.is_some(),
            inner_cos,
            outer_cos,
        }
    }
}

/// Per-light traversal choice and last blocker, private to a probe face.
/// Snapshot the choice before starting a concurrent CPU volume bake so a
/// lazily constructed bake index cannot change shadows partway through a map.
#[derive(Clone, Copy)]
pub(crate) enum ReflectionBlocker {
    Median(usize),
    #[cfg(not(target_arch = "wasm32"))]
    Compact(usize),
}

/// Owns only immutable CPU data; safe to send to a preparation worker.
pub struct BakeScene {
    triangles: Vec<Triangle>,
    nodes: Vec<Node>,
    // The median tree remains authoritative for closest-hit normal/tie order
    // and probe placement. Native GPU transport and boolean shadow tests share
    // one lazily constructed SAH tree, instead of separately rebuilding it.
    #[cfg(not(target_arch = "wasm32"))]
    transport_tree: std::sync::OnceLock<TransportTree>,
    // The CPU index caches four-lane intersections only within its byte
    // budget. Material and surface attributes stay on the source triangles.
    #[cfg(not(target_arch = "wasm32"))]
    cpu_index: std::sync::OnceLock<Option<cpu::Index>>,
    materials: Vec<DiffuseMaterial>,
    lights: Vec<LocalLight>,
    sun_direction: Vec3,
    sun: Vec3,
    sky: Vec3,
    sky_field: super::sky::SkyField,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    preparation_ms: f64,
    world_rotation: Quat,
    probe_domain: Option<Box<ProbeDomain>>,
}

fn linear(color: Color) -> Vec3 {
    let c = color.to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

fn srgb8_linear_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|value| {
            // Evaluate Bevy's exact transfer once for each possible byte input.
            // This is an identity table, rather than an approximate gamma curve.
            let channel = value as f32 / 255.0;
            Color::srgb(channel, channel, channel).to_linear().red
        })
    })
}

impl BakeScene {
    #[cfg(not(target_arch = "wasm32"))]
    fn gpu_transport(&self) -> &TransportTree {
        self.gpu_transport_with(|| bvh::primitives(&self.triangles))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn gpu_transport_with(
        &self,
        primitives: impl FnOnce() -> Vec<bvh::Primitive>,
    ) -> &TransportTree {
        self.transport_tree.get_or_init(|| {
            let started = Instant::now();
            let (triangles, nodes) = bvh::build_transport(&self.triangles, primitives());
            TransportTree {
                triangles,
                nodes: std::sync::Arc::new(
                    nodes.into_iter().map(TransportNode::from_node).collect(),
                ),
                preparation_ms: started.elapsed().as_secs_f64() * 1000.0,
            }
        })
    }

    fn occluded(&self, origin: Vec3, direction: Vec3, max: f32) -> bool {
        self.occluded_with(origin, direction, max, None)
    }

    pub(crate) fn reflection_blockers(&self) -> Vec<ReflectionBlocker> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.transport_tree.get().is_some() {
            return vec![ReflectionBlocker::Compact(usize::MAX); self.lights.len() + 1];
        }
        vec![ReflectionBlocker::Median(usize::MAX); self.lights.len() + 1]
    }

    fn occluded_with(
        &self,
        origin: Vec3,
        direction: Vec3,
        max: f32,
        blocker: Option<&mut ReflectionBlocker>,
    ) -> bool {
        let recent = match blocker {
            Some(ReflectionBlocker::Median(recent)) => recent,
            #[cfg(not(target_arch = "wasm32"))]
            Some(ReflectionBlocker::Compact(recent)) => {
                let tree = self.transport_tree.get().expect("prebuilt reflection tree");
                return tree.occluded(origin, direction, max, Some(recent));
            }
            None => {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(tree) = self.transport_tree.get() {
                    return tree.occluded(origin, direction, max, None);
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(Some(index)) = self.cpu_index.get() {
                    return index.trace::<true>(self, origin, direction, max).is_some();
                }
                return self.hit(origin, direction, max, true).is_some();
            }
        };
        // Neighboring texels often see the same blocker. This is a hint for
        // binary visibility only. Retest the full ray segment, including the
        // slab predicate, before skipping traversal. With finite reciprocals
        // the triangle box is nested in every ancestor box. Axis-parallel
        // and grazing misses always fall back to the original tree.
        if let Some(t) = self
            .triangles
            .get(*recent)
            .filter(|t| t.hit(origin, direction, max).is_some())
        {
            let inverse = direction.recip();
            let (lo, hi) = t.bounds();
            if inverse.is_finite() && intersects_bounds(lo, hi, origin, inverse, max) {
                return true;
            }
        }
        let Some((index, _, _)) = self.hit(origin, direction, max, true) else {
            return false;
        };
        *recent = index;
        true
    }

    fn bounce_hit(&self, origin: Vec3, direction: Vec3, max: f32) -> Option<(usize, f32, Vec2)> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(Some(index)) = self.cpu_index.get() {
            return index.trace::<false>(self, origin, direction, max);
        }
        self.hit(origin, direction, max, false)
    }

    pub(crate) fn visible_reflections(
        &self,
        origin: Vec3,
        directions: &[Vec3; 4],
        ambient: f32,
        emitters: &ReflectionEmitters,
        blockers: &mut [ReflectionBlocker],
    ) -> [Vec3; 4] {
        let hits =
            reflection_rays::closest(&self.triangles, &self.nodes, origin, directions, 1000.);
        std::array::from_fn(|i| {
            self.visible_reflection_hit(origin, directions[i], ambient, emitters, hits[i], blockers)
        })
    }

    #[cfg(test)]
    fn visible_reflection(
        &self,
        origin: Vec3,
        direction: Vec3,
        ambient: f32,
        emitters: &ReflectionEmitters,
    ) -> Vec3 {
        let surface = self.hit(origin, direction, 1000., false);
        self.visible_reflection_hit(origin, direction, ambient, emitters, surface, &mut [])
    }

    fn visible_reflection_hit(
        &self,
        origin: Vec3,
        direction: Vec3,
        ambient: f32,
        emitters: &ReflectionEmitters,
        surface: Option<(usize, f32, Vec2)>,
        blockers: &mut [ReflectionBlocker],
    ) -> Vec3 {
        let limit = surface.map_or(1000., |(_, distance, _)| distance);
        emitters
            .radiance(origin, direction, limit)
            .unwrap_or_else(|| self.shade_reflection(origin, direction, ambient, surface, blockers))
    }

    #[cfg(test)]
    pub(crate) fn reflection_radiance(
        &self,
        origin: Vec3,
        direction: Vec3,
        ambient: f32,
    ) -> (f32, Vec3) {
        let surface = self.hit(origin, direction, 1000., false);
        let distance = surface.map_or(1000., |(_, distance, _)| distance);
        (
            distance,
            self.shade_reflection(origin, direction, ambient, surface, &mut []),
        )
    }

    fn shade_reflection(
        &self,
        origin: Vec3,
        direction: Vec3,
        ambient: f32,
        surface: Option<(usize, f32, Vec2)>,
        blockers: &mut [ReflectionBlocker],
    ) -> Vec3 {
        let Some((index, distance, bary)) = surface else {
            return if direction.y > 0. {
                self.sky_field.radiance(direction, self.sky)
            } else {
                Vec3::ZERO
            };
        };
        let triangle = &self.triangles[index];
        let normal = if triangle.normal.dot(direction) > 0. {
            -triangle.normal
        } else {
            triangle.normal
        };
        let position = origin + direction * distance;
        let mat = &self.materials[triangle.material];
        let uv = triangle.uv[0] * (1. - bary.x - bary.y)
            + triangle.uv[1] * bary.x
            + triangle.uv[2] * bary.y;
        let (albedo, emission) = mat.response(uv);
        emission
            + albedo * (self.direct_with(position, normal, blockers) / PI + Vec3::splat(ambient))
    }

    pub(crate) fn reflection_origin(&self, scene: &IndoorManifest) -> Vec3 {
        let clear = |p: Vec3| {
            scene
                .envelope
                .as_ref()
                .is_none_or(|e| e.volume_clear(scene.room_size, p, 0.03))
                && !self.inside_solid(p)
        };
        for x in [0., -0.22, 0.22] {
            for z in [0., -0.22, 0.22] {
                let p = Vec2::new(x * scene.room_size.x, z * scene.room_size.z);
                let origin = Vec3::new(p.x, scene.ceiling_height(p) * 0.60, p.y);
                if clear(origin) {
                    return origin;
                }
            }
        }
        if scene.fits_world_before_rig() {
            // A global reflection probe belongs to the room, including when
            // all nine central samples lie inside furniture.
            for x in [-0.38, -0.14, 0.14, 0.38] {
                for z in [-0.38, -0.14, 0.14, 0.38] {
                    let p = Vec2::new(x * scene.room_size.x, z * scene.room_size.z);
                    let floor = scene.floor_height(p);
                    let height = scene.ceiling_height(p) - floor;
                    for fraction in [0.62, 0.37] {
                        let origin = Vec3::new(p.x, floor + height * fraction, p.y);
                        if clear(origin) {
                            return origin;
                        }
                    }
                }
            }
        } else if let Some(origin) = scene.cameras.iter().map(|c| c.start).find(|&p| clear(p)) {
            return origin;
        }
        Vec3::Y * scene.room_size.y * 0.5
    }

    pub fn from_manifest(
        scene: &IndoorManifest,
        set: &IndoorMaterials,
        materials: &impl super::preparation::AssetStore<StandardMaterial>,
        images: &impl super::preparation::AssetStore<Image>,
    ) -> Self {
        Self::from_manifest_excluding_humans(scene, set, materials, images, &[])
    }

    pub(crate) fn from_manifest_excluding_humans(
        scene: &IndoorManifest,
        set: &IndoorMaterials,
        materials: &impl super::preparation::AssetStore<StandardMaterial>,
        images: &impl super::preparation::AssetStore<Image>,
        moving_humans: &[usize],
    ) -> Self {
        let geometry = super::preparation::SceneGeometry {
            architecture: architecture::architecture(scene),
            objects: scene
                .objects
                .iter()
                .map(|o| objects::build_object_at_version(o, None, scene.generator_version))
                .collect(),
            humans: scene
                .humans
                .iter()
                .map(super::humans::build_human)
                .collect(),
        };
        Self::from_geometry(scene, set, materials, images, moving_humans, &geometry)
    }

    pub(crate) fn from_geometry(
        scene: &IndoorManifest,
        set: &IndoorMaterials,
        materials: &impl super::preparation::AssetStore<StandardMaterial>,
        images: &impl super::preparation::AssetStore<Image>,
        moving_humans: &[usize],
        geometry: &super::preparation::SceneGeometry,
    ) -> Self {
        GeometryTransport::build(scene, moving_humans, geometry, false).bind(
            scene,
            set,
            materials,
            images,
            moving_humans,
        )
    }

    #[cfg(test)]
    fn add_assembly(
        &mut self,
        assembly: &Assembly,
        transform: Transform,
        finishes: &std::collections::BTreeMap<(Surface, usize), usize>,
    ) {
        for ((surface, label), geometry) in &assembly.parts {
            let surface = *surface;
            // Match NotShadowCaster on transparent glazing and analytic-light
            // emitters. No double-counting emissive luminaire geometry + lights.
            if matches!(
                surface,
                Surface::Glass | Surface::GlassInterior | Surface::ContainerGlass | Surface::Liquid
            ) || (surface == Surface::Light && decorative_emitter_slot(label).is_none())
            {
                continue;
            }
            let material = decorative_emitter_slot(label)
                .or_else(|| crate::scene::procedural_indoor::materials::finish_slot(surface, label))
                .and_then(|slot| finishes.get(&(surface, slot)))
                .copied()
                .unwrap_or(surface as usize);
            self.add_geometry(geometry, transform, material);
        }
    }

    fn add_geometry(
        &mut self,
        geometry: &super::geometry::Geometry,
        transform: Transform,
        material: usize,
    ) {
        if geometry.indices.is_empty() {
            return;
        }
        // Indexed vertices are commonly shared by several triangles. Reuse
        // the identical world transform result without changing triangle order,
        // normal construction, UVs or intersection arithmetic.
        let positions: Vec<_> = geometry
            .positions
            .iter()
            .map(|p| transform.transform_point(Vec3::from_array(*p)))
            .collect();
        self.triangles.reserve(geometry.indices.len() / 3);
        for i in geometry.indices.as_chunks::<3>().0 {
            let a = positions[i[0] as usize];
            let b = positions[i[1] as usize];
            let c = positions[i[2] as usize];
            let normal = (b - a).cross(c - a).normalize_or_zero();
            if normal.length_squared() < 0.5 {
                continue;
            }
            self.triangles.push(Triangle {
                a,
                ab: b - a,
                ac: c - a,
                uv: [
                    Vec2::from_array(geometry.uvs[i[0] as usize]),
                    Vec2::from_array(geometry.uvs[i[1] as usize]),
                    Vec2::from_array(geometry.uvs[i[2] as usize]),
                ],
                normal,
                material,
            });
        }
    }

    fn build_bvh(&mut self) -> Vec<bvh::Primitive> {
        // Compact transport indices refer to this exact median permutation.
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.transport_tree.take();
            self.cpu_index.take();
        }
        let (nodes, primitives) = bvh::build_probe_tree_and_primitives(&mut self.triangles);
        self.nodes = nodes;
        primitives
    }

    fn hit(
        &self,
        origin: Vec3,
        direction: Vec3,
        max: f32,
        any: bool,
    ) -> Option<(usize, f32, Vec2)> {
        trace_triangles::<false>(&self.triangles, &self.nodes, origin, direction, max, any)
    }

    fn direct(&self, position: Vec3, normal: Vec3) -> Vec3 {
        self.direct_with(position, normal, &mut [])
    }

    fn direct_with(
        &self,
        position: Vec3,
        normal: Vec3,
        blockers: &mut [ReflectionBlocker],
    ) -> Vec3 {
        let mut light = Vec3::ZERO;
        let origin = position + normal * 0.003;
        let sun_cosine = normal.dot(self.sun_direction).max(0.0);
        if sun_cosine > 0.0
            && !self.occluded_with(origin, self.sun_direction, 1000.0, blockers.first_mut())
        {
            light += self.sun * sun_cosine;
        }
        for (i, source) in self.lights.iter().enumerate() {
            let delta = source.position - position;
            let d2 = delta.length_squared();
            let d = d2.sqrt();
            let direction = delta / d;
            let cosine = normal.dot(direction).max(0.0);
            if cosine <= 0.0 || d >= source.range {
                continue;
            }
            let spot = if source.spot {
                ((-direction.dot(source.direction) - source.outer_cos)
                    / (source.inner_cos - source.outer_cos))
                    .clamp(0.0, 1.0)
                    .powi(2)
            } else {
                1.0
            };
            if spot <= 0.0
                || self.occluded_with(
                    origin,
                    direction,
                    (d - 0.01).max(0.0),
                    blockers.get_mut(i + 1),
                )
            {
                continue;
            }
            let attenuation =
                (1.0 - (d2 / source.range.powi(2)).powi(2)).max(0.0).powi(2) / d2.max(0.0001);
            light += source.color * (source.candela * cosine * spot * attenuation);
        }
        light
    }

    fn radiance(&self, mut origin: Vec3, mut direction: Vec3, bounces: u32, rng: &mut Rng) -> Vec3 {
        let mut throughput = Vec3::ONE;
        let mut light = Vec3::ZERO;
        for _ in 0..bounces {
            let Some((index, distance, bary)) = self.bounce_hit(origin, direction, 1000.0) else {
                // Only upper-hemisphere sky is an emitter. Geometry (including
                // the generated exterior ground/facades) handles the lower half.
                if direction.y > 0.0 {
                    light += throughput * self.sky_field.radiance(direction, self.sky);
                }
                return light;
            };
            let triangle = &self.triangles[index];
            let normal = if triangle.normal.dot(direction) > 0.0 {
                -triangle.normal
            } else {
                triangle.normal
            };
            let position = origin + direction * distance;
            let mat = &self.materials[triangle.material];
            let uv = triangle.uv[0] * (1.0 - bary.x - bary.y)
                + triangle.uv[1] * bary.x
                + triangle.uv[2] * bary.y;
            let (albedo, emission) = mat.response(uv);
            light += throughput * (emission + albedo * self.direct(position, normal) / PI);
            throughput *= albedo;
            if throughput.max_element() < 0.001 {
                return light;
            }
            origin = position + normal * 0.003;
            direction = cosine_direction(normal, rng.next(), rng.next());
        }
        // The last surface already received analytic direct lights. The sky is
        // also a direct light there: the cosine sample accounts for the
        // Lambertian BRDF and PDF, leaving only albedo and sky visibility.
        if bounces > 0 && direction.y > 0.0 && !self.occluded(origin, direction, 1000.0) {
            light += throughput * self.sky_field.radiance(direction, self.sky);
        }
        light
    }

    /// Irradiance / π for six cardinal normals. One spherical sample contributes
    /// to three positive cosine lobes, preserving spectral energy without a fit.
    pub fn integrate(&self, position: Vec3, samples: u32, bounces: u32, seed: u64) -> [Vec3; 6] {
        self.integrate_moments(position, samples, bounces, seed)
            .map(Vec4::truncate)
    }

    fn integrate_moments(
        &self,
        position: Vec3,
        samples: u32,
        bounces: u32,
        seed: u64,
    ) -> probe_filter::Lobes {
        let mut result = [Vec4::ZERO; 6];
        let mut rng = Rng(seed ^ 0x9e3779b97f4a7c15);
        let phase = rng.next() * TAU;
        for i in 0..samples {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / samples as f32;
            let phi = i as f32 * 2.399_963_1 + phase;
            let r = (1.0 - y * y).sqrt();
            let direction = Vec3::new(r * phi.cos(), y, r * phi.sin());
            let light =
                self.radiance(position, direction, bounces, &mut rng) * (4.0 / samples as f32);
            // Bevy transforms probe positions, but its lobe weights use world
            // normals. Store world-oriented lobes even when the grid rotates.
            let direction = self.world_rotation * direction;
            for axis in 0..3 {
                let contribution = light * direction[axis].abs();
                result[axis * 2 + usize::from(direction[axis] < 0.0)] +=
                    contribution.extend(contribution.length_squared());
            }
        }
        result.map(|sum| probe_filter::finish_moments(sum, samples))
    }

    pub(crate) fn inside_solid(&self, point: Vec3) -> bool {
        let mut backfaces = 0;
        for (index, direction) in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z]
            .into_iter()
            .enumerate()
        {
            if let Some((index, _, _)) = self.hit(point, direction, 1000.0, false) {
                if self.triangles[index].normal.dot(direction) > 0.0 {
                    backfaces += 1;
                }
            }
            // Classification depends only on reaching four backfaces. Retain
            // the original cardinal-ray order and exact closest-hit checks,
            // but omit queries once their outcomes cannot alter the result.
            if backfaces >= 4 {
                return true;
            }
            if backfaces + (5 - index) < 4 {
                return false;
            }
        }
        false
    }

    pub fn bake(&self, settings: BakeSettings, seed: u64) -> ProbeData {
        self.bake_while(settings, seed, || true)
            .expect("unconditional irradiance bake")
    }

    /// Retiring a room releases even an already-running CPU bake at a probe
    /// boundary. A partial irradiance volume must never reach a displayed room.
    pub(super) fn bake_while(
        &self,
        settings: BakeSettings,
        seed: u64,
        wanted: impl Fn() -> bool + Sync,
    ) -> Option<ProbeData> {
        if !wanted() {
            return None;
        }
        settings
            .validate_budget(u32::MAX)
            .expect("valid CPU irradiance settings");
        let started = Instant::now();
        let resolution = settings
            .resolution(self.bounds_min, self.bounds_max, CPU_PROBE_LIMIT)
            .expect("validated CPU irradiance volume");
        let count = resolution.element_product() as usize;
        let (points, valid) = self.probe_grid(resolution);
        let valid_probes = valid.iter().filter(|&&v| v).count();
        let transport_bytes =
            self.triangles.len() * size_of::<Triangle>() + self.nodes.len() * size_of::<Node>();
        #[cfg(not(target_arch = "wasm32"))]
        let transport_bytes = {
            if !wanted() {
                return None;
            }
            // The compact GPU tree can already serve shadow rays. Only
            // prepare a separate CPU index for heavy CPU-only volumes.
            if self.transport_tree.get().is_none() {
                let sah_shadows = TransportTree::worthwhile_for_cpu(
                    self.triangles.len(),
                    self.lights.len(),
                    valid_probes,
                    settings,
                );
                if cpu::Index::worthwhile(self.triangles.len(), valid_probes, settings) {
                    self.cpu_index
                        .get_or_init(|| cpu::Index::build(&self.triangles, sah_shadows));
                } else if self.cpu_index.get().is_none() && sah_shadows {
                    self.gpu_transport();
                }
                if !wanted() {
                    return None;
                }
            }
            transport_bytes
                + self
                    .transport_tree
                    .get()
                    .map_or(0, TransportTree::resident_bytes)
                + self
                    .cpu_index
                    .get()
                    .and_then(Option::as_ref)
                    .map_or(0, cpu::Index::resident_bytes)
        };
        let links = self.probe_links(resolution, &points, &valid);
        let mut raw = vec![[Vec4::ZERO; 6]; count];
        let calculate = |i: usize| {
            if valid[i] {
                self.integrate_moments(
                    points[i],
                    settings.rays_per_probe,
                    settings.diffuse_bounces,
                    seed.wrapping_add(i as u64 * 7919),
                )
            } else {
                [Vec4::ZERO; 6]
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = settings
                .workers
                .max(1)
                .min(std::thread::available_parallelism().map_or(1, usize::from))
                .min(count);
            // A contiguous half of a volume can include a mostly empty annex
            // while the other covers a crowded hall. Distribute short spans
            // across the same worker budget, retaining the global probe index
            // for both the RNG and the destination. No lock during ray tracing.
            let span = count.div_ceil(workers).min(8);
            let pending = std::sync::Mutex::new(raw.chunks_mut(span).enumerate());
            let integrate = || loop {
                let Some((chunk, output)) = pending.lock().unwrap().next() else {
                    break;
                };
                for (j, value) in output.iter_mut().enumerate() {
                    if !wanted() {
                        return;
                    }
                    *value = calculate(chunk * span + j);
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(integrate);
                }
                integrate();
            });
        }
        #[cfg(target_arch = "wasm32")]
        for (i, value) in raw.iter_mut().enumerate() {
            *value = calculate(i);
        }
        if !wanted() {
            return None;
        }
        let mut values: Vec<_> = (0..count)
            .map(|i| probe_filter::reconstruct(&raw, i, &links, resolution))
            .collect();
        drop(raw);
        let mut relocated = 0;
        // Interior probes are never allowed to darken/emit from inside a solid.
        // A nearest valid sample is used at the original grid location; this is
        // bounded spatial extrapolation, not visibility-aware probe interpolation.
        if valid.contains(&false) {
            let sources = relocation::ProbeSources::new(&points, &valid);
            for (i, &inside) in valid.iter().enumerate() {
                if !wanted() {
                    return None;
                }
                if !inside {
                    if let Some(nearest) = sources.nearest(points[i]) {
                        values[i] = values[nearest];
                        relocated += 1;
                    }
                }
            }
        }
        if !wanted() {
            return None;
        }
        let mean = values.iter().flatten().copied().sum::<Vec3>() / (count * 6) as f32;
        Some(ProbeData {
            resolution,
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
            values,
            statistics: BakeStatistics {
                backend: "cpu_bvh".into(),
                triangles: self.triangles.len(),
                probes: count,
                relocated_probes: relocated,
                primary_rays: ((count - relocated) as u64) * settings.rays_per_probe as u64,
                traced_primary_rays: Some(valid_probes as u64 * u64::from(settings.rays_per_probe)),
                diffuse_bounces: settings.diffuse_bounces,
                texture_bytes: count * 6 * 8,
                preparation_ms: self.preparation_ms,
                bake_ms: Some(started.elapsed().as_secs_f64() * 1000.0),
                mean_radiance: Some(mean.to_array()),
                transport_bytes,
                prefetch_hit: false,
                prefetch_wait_ms: 0.0,
            },
        })
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(2685821657736338717) >> 40) as f32 / (1u32 << 24) as f32
    }
}

fn cosine_direction(normal: Vec3, u: f32, v: f32) -> Vec3 {
    let tangent = normal.any_orthonormal_vector();
    let bitangent = normal.cross(tangent);
    let radius = u.sqrt();
    let angle = v * TAU;
    tangent * (radius * angle.cos())
        + bitangent * (radius * angle.sin())
        + normal * (1.0 - u).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb8_transport_decode_matches_bevy_linear_bits() {
        let table = srgb8_linear_table();
        for r in 0..256 {
            for g in 0..256 {
                let b = (r * 73 + g * 19) % 256;
                let original = linear(Color::srgb(
                    r as f32 / 255.0,
                    g as f32 / 255.0,
                    b as f32 / 255.0,
                ));
                let cached = Vec3::new(table[r], table[g], table[b]);
                assert_eq!(
                    cached.to_array().map(f32::to_bits),
                    original.to_array().map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn knitted_garment_transport_uses_the_rendered_atlas_scale_and_rotation() {
        use super::super::{
            humans::{self, HumanOutfit, HumanSurface},
            layout::IndoorLayout,
            preparation::SceneGeometry,
        };
        let mut scene =
            IndoorManifest::generate_with_humans(207, IndoorLayout::Mixed, 0.65, 0, 1.).unwrap();
        scene.objects.clear();
        scene.humans.truncate(1);
        let person = scene.humans.first_mut().expect("occupied knit fixture");
        person.outfit = HumanOutfit::Knitwear;
        let appearance = person.appearance.as_mut().expect("sampled wardrobe");
        // An off-axis weave must hit the same texels as the visible garment.
        appearance.weave_rotation = -0.37;
        appearance.weave_scale = 1.7;
        appearance.top = [0.21, 0.37, 0.54];
        let (mut images, mut materials) = (Assets::default(), Assets::default());
        let set = IndoorMaterials::build(&scene, &mut images, &mut materials);
        for (outfit, solid) in [
            HumanOutfit::Knitwear,
            HumanOutfit::Cardigan,
            HumanOutfit::Tee,
            HumanOutfit::Polo,
        ]
        .into_iter()
        .flat_map(|outfit| [(outfit, false), (outfit, true)])
        {
            // A new seating layout can draw a different wearer first. Test
            // both print policies explicitly on the same off-axis weave.
            let wearer = &mut scene.humans[0];
            wearer.outfit = outfit;
            let layers = wearer.appearance.as_mut().unwrap().layers.as_mut().unwrap();
            layers.solid_dyes.as_mut().unwrap()[0] = solid;
            let person = &scene.humans[0];
            let mut assembly = humans::build_human(person);
            assembly.parts.retain(|surface, geometry| {
                matches!(surface, HumanSurface::Top | HumanSurface::Seam)
                    && !geometry.indices.is_empty()
            });
            let geometry = SceneGeometry {
                architecture: Assembly::default(),
                objects: Vec::new(),
                humans: vec![assembly],
            };
            let transport =
                BakeScene::from_geometry(&scene, &set, &materials, &images, &[], &geometry);
            let referenced: std::collections::BTreeSet<_> =
                transport.triangles.iter().map(|t| t.material).collect();
            assert_eq!(referenced.len(), geometry.humans[0].parts.len());
            for (&surface, index) in geometry.humans[0].parts.keys().zip(referenced) {
                let rendered = humans::person_material(person, surface, &set, &materials);
                if solid {
                    assert!(rendered.base_color_texture.is_none());
                } else {
                    assert_eq!(
                        rendered.base_color_texture,
                        materials.get(&set.knit).unwrap().base_color_texture
                    );
                }
                let expected = DiffuseMaterial::from_standard(&rendered, &images, &set.gpu_bakes);
                let actual = &transport.materials[index];
                assert_eq!(actual.base_map, expected.base_map);
                if solid {
                    assert!(actual.base_map.is_none());
                } else {
                    assert_eq!(actual.base_map.as_ref().unwrap().pixels.len(), 32 * 32);
                }
                assert_eq!(
                    actual.uv_transform.to_cols_array().map(f32::to_bits),
                    expected.uv_transform.to_cols_array().map(f32::to_bits)
                );
                for uv in [Vec2::ZERO, Vec2::new(0.037, 0.91), Vec2::new(-0.25, 1.125)] {
                    assert_eq!(
                        actual.response(uv).0.to_array().map(f32::to_bits),
                        expected.response(uv).0.to_array().map(f32::to_bits)
                    );
                }
                assert_eq!(actual.emission, expected.emission);
                assert_eq!(actual.emission_map, expected.emission_map);
            }
        }
    }

    #[test]
    fn motion_candidates_do_not_leave_static_gi_casters() {
        let scene = IndoorManifest::generate_with_humans(
            0,
            super::super::layout::IndoorLayout::Mixed,
            0.35,
            0,
            0.7,
        )
        .unwrap();
        assert!(scene.humans.len() > 1);
        let mut images = Assets::default();
        let mut materials = Assets::default();
        let set = IndoorMaterials::build(&scene, &mut images, &mut materials);
        let fixed = BakeScene::from_manifest(&scene, &set, &materials, &images);
        let moving = BakeScene::from_manifest_excluding_humans(
            &scene,
            &set,
            &materials,
            &images,
            &[scene.humans[0].id],
        );
        let all_ids: Vec<_> = scene.humans.iter().map(|h| h.id).collect();
        let empty =
            BakeScene::from_manifest_excluding_humans(&scene, &set, &materials, &images, &all_ids);
        assert!(empty.triangles.len() < moving.triangles.len());
        assert!(moving.triangles.len() < fixed.triangles.len());
        assert_eq!(moving.lights.len(), fixed.lights.len());
        assert_eq!(moving.bounds_min, fixed.bounds_min);
        assert_eq!(moving.bounds_max, fixed.bounds_max);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn canceling_an_in_progress_cpu_bake_discards_the_partial_volume() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let scene = daylight_floor();
        let settings = BakeSettings {
            spacing: 0.5,
            rays_per_probe: 16,
            diffuse_bounces: 1,
            workers: 1,
        };
        let probes = AtomicUsize::new(0);
        assert!(scene
            .bake_while(settings, 70, || {
                probes.fetch_add(1, Ordering::Relaxed) < 3
            })
            .is_none());
        assert!(
            probes.load(Ordering::Relaxed) <= 5,
            "discarded room kept tracing probes"
        );
        assert_eq!(
            scene.bake(settings, 70).values,
            scene.bake_while(settings, 70, || true).unwrap().values
        );
    }

    pub(super) fn empty() -> BakeScene {
        BakeScene {
            triangles: Vec::new(),
            nodes: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            transport_tree: default(),
            #[cfg(not(target_arch = "wasm32"))]
            cpu_index: Default::default(),
            materials: Vec::new(),
            lights: Vec::new(),
            sun_direction: Vec3::Y,
            sun: Vec3::ZERO,
            sky: Vec3::ONE,
            sky_field: default(),
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::ONE,
            preparation_ms: 0.0,
            world_rotation: Quat::IDENTITY,
            probe_domain: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shared_sah_shadow_queries_match_median_and_brute_force() {
        use rand::{Rng, SeedableRng};
        for seed in [0, 81, 43_084_584] {
            let manifest = IndoorManifest::generate_with_humans(
                seed,
                super::super::layout::IndoorLayout::Mixed,
                0.85,
                0,
                0.0,
            )
            .unwrap();
            let mut transport = empty();
            let finishes = std::collections::BTreeMap::new();
            transport.add_assembly(
                &architecture::architecture(&manifest),
                Transform::IDENTITY,
                &finishes,
            );
            for object in &manifest.objects {
                transport.add_assembly(
                    &objects::build_object(object),
                    object.transform(),
                    &finishes,
                );
            }
            // Cover real construction triangles with bounded oracle work. The
            // renderer replay separately checks complete dense room geometry.
            let stride = (transport.triangles.len() / 1536).max(1);
            transport.triangles = transport
                .triangles
                .into_iter()
                .step_by(stride)
                .take(2048)
                .collect();
            drop(transport.build_bvh());
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let mut queries: Vec<_> = (0..256)
                .map(|i| {
                    (
                        Vec3::new(
                            rng.random_range(-0.75..0.75) * manifest.room_size.x,
                            rng.random_range(0.0..1.1) * manifest.room_size.y,
                            rng.random_range(-0.75..0.75) * manifest.room_size.z,
                        ),
                        Vec3::new(
                            rng.random_range(-1.0..1.0),
                            rng.random_range(-1.0..1.0),
                            rng.random_range(-1.0..1.0),
                        )
                        .normalize_or(Vec3::Y),
                        [0.003, 0.2, 1., 10., 1000.][i % 5],
                    )
                })
                .collect();
            // Axis-aligned rays and near-face starts stress box boundaries,
            // infinities in slab inverses and the original triangle tolerances.
            for triangle in transport
                .triangles
                .iter()
                .step_by((transport.triangles.len() / 24).max(1))
            {
                for direction in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
                    queries.push((triangle.a - direction * 0.003, direction, 0.006));
                }
                let grazing = (triangle.ab.normalize_or(Vec3::X) + triangle.normal * 0.001)
                    .normalize_or(Vec3::Y);
                queries.push((
                    triangle.a + triangle.ab * 0.25 + triangle.ac * 0.25 - triangle.normal * 0.003,
                    grazing,
                    10.0,
                ));
            }
            let median: Vec<_> = queries
                .iter()
                .map(|&(p, d, max)| transport.hit(p, d, max, true).is_some())
                .collect();
            let mut recent = transport.reflection_blockers()[0];
            assert!(matches!(recent, ReflectionBlocker::Median(_)));
            for (&(p, d, max), &blocked) in queries.iter().zip(&median) {
                for _ in 0..2 {
                    assert_eq!(
                        transport.occluded_with(p, d, max, Some(&mut recent)),
                        blocked
                    );
                }
                let short = max.min(0.0001);
                assert!(!transport.occluded_with(p, d, short, Some(&mut recent)));
            }
            let closest: Vec<_> = queries
                .iter()
                .map(|&(p, d, max)| transport.hit(p, d, max, false))
                .collect();
            let solid: Vec<_> = queries
                .iter()
                .map(|&(p, _, _)| transport.inside_solid(p))
                .collect();
            let indexed = cpu::Index::build(&transport.triangles, false)
                .expect("room fits shadow index budget");

            assert!(transport.cpu_index.set(Some(indexed)).is_ok());
            for (i, &(p, d, max)) in queries.iter().enumerate() {
                assert_eq!(
                    transport.occluded(p, d, max),
                    median[i],
                    "indexed shadow: seed={seed}, ray={i}"
                );
                assert_eq!(
                    transport.bounce_hit(p, d, max),
                    closest[i],
                    "indexed bounce: seed={seed}, ray={i}"
                );
            }
            transport.cpu_index.take();
            transport.gpu_transport();
            let tree_address = std::ptr::from_ref(transport.gpu_transport());
            transport.gpu_transport();
            assert_eq!(tree_address, std::ptr::from_ref(transport.gpu_transport()));
            let mut compact = transport.reflection_blockers()[0];
            assert!(matches!(compact, ReflectionBlocker::Compact(_)));
            for (i, &(p, d, max)) in queries.iter().enumerate() {
                // Previously issued face work keeps using the median tree.
                assert_eq!(
                    transport.occluded_with(p, d, max, Some(&mut recent)),
                    median[i]
                );
                for _ in 0..2 {
                    assert_eq!(
                        transport.occluded_with(p, d, max, Some(&mut compact)),
                        median[i]
                    );
                }
                assert!(!transport.occluded_with(p, d, 0.0001, Some(&mut compact)));
                let brute_force = transport
                    .triangles
                    .iter()
                    .any(|t| t.hit(p, d, max).is_some());
                assert_eq!(
                    median[i], brute_force,
                    "median oracle: seed={seed}, ray={i}"
                );
                assert_eq!(
                    transport.occluded(p, d, max),
                    brute_force,
                    "SAH: seed={seed}, ray={i}"
                );
                assert_eq!(transport.hit(p, d, max, false), closest[i]);
                assert_eq!(transport.inside_solid(p), solid[i]);
            }
        }
    }

    #[test]
    fn hemispherical_sky_matches_analytic_cosine_integrals() {
        let scene = empty();
        let values = scene.integrate(Vec3::ZERO, 16384, 4, 1);
        for (value, expected) in values.iter().zip([0.5, 0.5, 1.0, 0.0, 0.5, 0.5]) {
            assert!(
                (*value - Vec3::splat(expected)).abs().max_element() < 0.002,
                "{value:?} != {expected}"
            );
        }
    }

    /// A colored Lambertian floor under an unobstructed uniform sky. Give it
    /// enough extent that all but grazing horizontal rays hit the floor.
    #[test]
    fn crowded_room_reflection_origin_stays_fixed_when_rig_changes() {
        let mut room = IndoorManifest::generate_with_humans(
            93003,
            super::super::layout::IndoorLayout::OpenOffice,
            0.65,
            1,
            0.,
        )
        .unwrap();
        let mut transport = empty();
        let mut blocks = Assembly::default();
        let mut centers = Vec::new();
        for x in [0., -0.22, 0.22] {
            for z in [0., -0.22, 0.22] {
                let p = Vec2::new(x * room.room_size.x, z * room.room_size.z);
                let center = Vec3::new(p.x, room.ceiling_height(p) * 0.60, p.y);
                centers.push(center);
                blocks.box_part(Surface::Paint, "solid", center, Vec3::splat(0.16), 0.);
            }
        }
        transport.add_assembly(&blocks, Transform::IDENTITY, &default());
        transport.nodes = bvh::build(&mut transport.triangles);
        assert!(centers.iter().all(|&p| transport.inside_solid(p)));
        let origin = transport.reflection_origin(&room);
        assert!(!transport.inside_solid(origin));
        let eye = room.cameras[0].start;
        assert_ne!(origin, eye);
        room.cameras.clear();
        assert_eq!(transport.reflection_origin(&room), origin);
    }

    pub(super) fn daylight_floor() -> BakeScene {
        let mut scene = empty();
        scene.sky = Vec3::new(1.8, 2.0, 2.4);
        scene.materials.push(DiffuseMaterial {
            albedo: Vec3::new(0.20, 0.50, 0.72),
            emission: Vec3::ZERO,
            uv_transform: Affine2::IDENTITY,
            base_map: None,
            emission_map: EmissionMap::Uniform,
        });
        let mut floor = Assembly::default();
        floor.box_part(
            Surface::Paint,
            "floor",
            Vec3::NEG_Y * 1.3,
            Vec3::new(2000., 0.1, 2000.),
            0.,
        );
        for geometry in floor.parts.values() {
            scene.add_geometry(geometry, Transform::IDENTITY, 0);
        }
        drop(scene.build_bvh());
        scene
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn busy_cpu_bakes_reuse_exact_shadow_queries_with_a_bounded_tree() {
        let mut scene = daylight_floor();
        let mut block = Assembly::default();
        block.box_part(Surface::Paint, "block", Vec3::ZERO, Vec3::splat(0.4), 0.);
        for geometry in block.parts.values() {
            scene.add_geometry(geometry, Transform::IDENTITY, 0);
        }
        drop(scene.build_bvh());
        for i in 0..8 {
            let phase = i as f32 * TAU / 8.;
            scene.lights.push(LocalLight {
                position: Vec3::new(phase.cos(), 0.8, phase.sin()),
                direction: Vec3::NEG_Y,
                color: Vec3::ONE,
                candela: 10.,
                range: 3.,
                spot: i % 2 == 0,
                inner_cos: 0.8,
                outer_cos: 0.4,
            });
        }
        let positions = [Vec3::X, -Vec3::Z, Vec3::new(0.2, 0.3, 0.)];
        let samples = |s: &BakeScene| positions.map(|p| s.integrate_moments(p, 128, 3, 27));
        let reference = samples(&scene);
        let mut settings = BakeSettings {
            spacing: 2.,
            rays_per_probe: 16,
            workers: 1,
            ..default()
        };
        scene.bake(settings, 27);
        assert!(scene.transport_tree.get().is_none());
        settings.spacing = 0.5;
        settings.rays_per_probe = 128;
        let bake = scene.bake(settings, 27);
        let tree = scene.transport_tree.get().unwrap();
        assert_eq!(samples(&scene), reference);
        assert_eq!(
            bake.statistics.transport_bytes,
            scene.triangles.len() * size_of::<Triangle>()
                + scene.nodes.len() * size_of::<Node>()
                + tree.resident_bytes()
        );
        assert!(!TransportTree::worthwhile_for_cpu(
            2_000_000, 64, 100_000, settings
        ));
        assert!(!TransportTree::worthwhile_for_cpu(1_000, 64, 0, settings));
        assert!(std::ptr::eq(tree, scene.gpu_transport()));
    }

    #[test]
    fn last_diffuse_surface_receives_visible_skylight_exactly_once() {
        let mut scene = daylight_floor();
        let reflected = scene.sky * scene.materials[0].albedo;
        for budget in [1, 2, 3] {
            assert_eq!(
                scene.radiance(Vec3::ZERO, Vec3::NEG_Y, budget, &mut Rng(42)),
                reflected
            );
            assert_eq!(
                scene.radiance(Vec3::ZERO, Vec3::Y, budget, &mut Rng(42)),
                scene.sky
            );
        }

        let mut room = Assembly::default();
        room.box_part(Surface::Paint, "enclosure", Vec3::ZERO, Vec3::splat(6.), 0.);
        for geometry in room.parts.values() {
            scene.add_geometry(geometry, Transform::IDENTITY, 0);
        }
        drop(scene.build_bvh());
        for budget in [1, 2, 3] {
            assert_eq!(
                scene.radiance(Vec3::ZERO, Vec3::NEG_Y, budget, &mut Rng(42)),
                Vec3::ZERO
            );
        }
    }

    #[test]
    fn transport_reads_the_transformed_texel_of_a_rectangular_finish() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let dark = [0, 0, 0, 255];
        let mut images = Assets::default();
        let pixels: [[u8; 4]; 8] = [dark, red, dark, dark, dark, dark, green, dark];
        let handle = images.add(Image::new(
            Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            bytemuck::cast_slice(&pixels).to_vec(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        ));
        let material = StandardMaterial {
            base_color: Color::linear_rgb(0.5, 0.5, 0.5),
            base_color_texture: Some(handle),
            uv_transform: Affine2::from_cols(
                Vec2::new(0., 0.75),
                Vec2::new(-0.5, 0.),
                Vec2::new(0.8, 0.2),
            ),
            ..default()
        };
        let transport = DiffuseMaterial::from_standard(&material, &images, &default());
        // Transformed coordinates (0.65, 0.575) and (0.45, 0.35) fall in
        // column 2, row 1 and column 1, row 0 of the 4-by-2 image.
        assert_eq!(transport.response(Vec2::new(0.5, 0.3)).0, 0.5 * Vec3::Y);
        assert_eq!(transport.response(Vec2::new(0.2, 0.7)).0, 0.5 * Vec3::X);
    }

    #[test]
    fn diffuse_cavity_matches_independent_geometric_series_energy() {
        let mut scene = empty();
        scene.materials.push(DiffuseMaterial {
            albedo: Vec3::new(0.5, 0.25, 0.0),
            emission: Vec3::ONE,
            uv_transform: Affine2::IDENTITY,
            base_map: None,
            emission_map: EmissionMap::Uniform,
        });
        let mut walls = Assembly::default();
        walls.box_part(Surface::Paint, "wall", Vec3::ZERO, Vec3::splat(4.0), 0.0);
        scene.add_assembly(&walls, Transform::IDENTITY, &Default::default());
        drop(scene.build_bvh());
        for bounces in [1, 2, 4, 8] {
            let values = scene.integrate(Vec3::ZERO, 2048, bounces, 4);
            let expected = Vec3::new(
                (1.0 - 0.5_f32.powi(bounces as i32)) / 0.5,
                (1.0 - 0.25_f32.powi(bounces as i32)) / 0.75,
                1.0,
            );
            for value in values {
                assert!(
                    (value - expected).abs().max_element() < 0.012,
                    "{bounces} bounces: {value:?} != {expected:?}"
                );
            }
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn bvh_matches_brute_force_triangle_intersections_and_shadows() {
        let mut scene = empty();
        for x in -2..3 {
            for z in -2..3 {
                let mut assembly = Assembly::default();
                assembly.box_part(
                    Surface::Paint,
                    "box",
                    Vec3::new(x as f32, 0.0, z as f32),
                    Vec3::splat(0.6),
                    0.0,
                );
                scene.add_assembly(&assembly, Transform::IDENTITY, &Default::default());
            }
        }
        for build in [bvh::build_probe_tree, bvh::build] {
            scene.nodes = build(&mut scene.triangles);
            let mut rng = Rng(917);
            for _ in 0..1024 {
                let origin = Vec3::new((rng.next() - 0.5) * 8.0, 2.0, (rng.next() - 0.5) * 8.0);
                let direction = Vec3::new(rng.next() - 0.5, -1.0, rng.next() - 0.5).normalize();
                let brute = scene
                    .triangles
                    .iter()
                    .filter_map(|t| t.hit(origin, direction, 100.0))
                    .map(|h| h.0)
                    .min_by(f32::total_cmp);
                let accelerated = scene.hit(origin, direction, 100.0, false).map(|h| h.1);
                assert_eq!(brute.is_some(), accelerated.is_some());
                assert_eq!(
                    brute.is_some(),
                    scene.hit(origin, direction, 100.0, true).is_some()
                );
                if let (Some(a), Some(b)) = (brute, accelerated) {
                    assert!((a - b).abs() < 1e-5);
                }
            }
            assert!(scene.inside_solid(Vec3::ZERO));
            assert!(!scene.inside_solid(Vec3::Y));
        }
    }

    #[test]
    fn rgba16_volume_packing_matches_bevy_shader_lobes() {
        let values = std::array::from_fn(|i| Vec3::splat((i + 1) as f32));
        let data = ProbeData {
            resolution: UVec3::splat(2),
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ONE,
            values: vec![values; 8],
            statistics: default(),
        };
        let image = data.image();
        let bytes = image.data.unwrap();
        for (face, normal) in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z]
            .iter()
            .enumerate()
        {
            let offset = ((face / 2 * 2) * 4 * 2 + (face % 2 * 2) * 2) * 8;
            let value =
                half::f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
                    .to_f32();
            assert_eq!(value, (face + 1) as f32);
            assert_eq!(data.sample(Vec3::splat(0.5), *normal), Vec3::splat(value));
        }
    }

    #[test]
    fn shadow_visibility_and_rotated_lobes_follow_geometry() {
        let mut scene = empty();
        scene.sky = Vec3::ZERO;
        scene.sun = Vec3::ONE;
        assert_eq!(scene.direct(Vec3::ZERO, Vec3::Y), Vec3::ONE);
        let mut blocker = Assembly::default();
        blocker.box_part(
            Surface::Paint,
            "blocker",
            Vec3::Y,
            Vec3::new(4.0, 0.1, 4.0),
            0.0,
        );
        scene.add_assembly(&blocker, Transform::IDENTITY, &Default::default());
        drop(scene.build_bvh());
        assert_eq!(scene.direct(Vec3::ZERO, Vec3::Y), Vec3::ZERO);

        scene.triangles.clear();
        scene.nodes.clear();
        scene.sun = Vec3::ZERO;
        scene.materials.push(DiffuseMaterial {
            albedo: Vec3::ZERO,
            emission: Vec3::X,
            uv_transform: Affine2::IDENTITY,
            base_map: None,
            emission_map: EmissionMap::Uniform,
        });
        let mut panel = Assembly::default();
        panel.box_part(
            Surface::Paint,
            "emitter",
            Vec3::X * 2.0,
            Vec3::new(0.1, 4.0, 4.0),
            0.0,
        );
        scene.add_assembly(&panel, Transform::IDENTITY, &Default::default());
        drop(scene.build_bvh());
        let local = scene.integrate(Vec3::ZERO, 8192, 1, 7);
        scene.world_rotation = Quat::from_rotation_y(PI * 0.5);
        let world = scene.integrate(Vec3::ZERO, 8192, 1, 7);
        assert!((local[0] - world[5]).length() < 0.001);
        assert!((local[1] - world[4]).length() < 0.001);
        assert!((local[2] - world[2]).length() < 0.001);
        assert!(world[5].x > 0.4 && world[4].x < 0.001);
    }

    #[test]
    #[ignore = "bounded CPU transport benchmark and high-sample comparison artifact"]
    fn export_indoor_gi_reference() {
        use super::super::layout::IndoorLayout;
        let scene = IndoorManifest::generate(6, IndoorLayout::OpenOffice, 0.6, 2).unwrap();
        let mut images = Assets::default();
        let mut materials = Assets::default();
        let set = IndoorMaterials::build(&scene, &mut images, &mut materials);
        let transport = BakeScene::from_manifest(&scene, &set, &materials, &images);
        let probes = transport.bake(BakeSettings::default(), scene.seed);
        let mut errors = Vec::new();
        for point in [
            Vec3::new(0.0, 0.35, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(0.0, scene.room_size.y - 0.2, 0.0),
            Vec3::new(-scene.room_size.x * 0.4, 1.5, 0.0),
        ] {
            let low = transport.integrate(point, 256, 3, 61);
            let reference = transport.integrate(point, 16384, 8, 9741);
            let mean_error = low
                .iter()
                .zip(reference)
                .map(|(a, b)| (*a - b).abs().element_sum())
                .sum::<f32>()
                / 18.0;
            let mean_reference = reference.iter().map(|a| a.element_sum()).sum::<f32>() / 18.0;
            errors.push(
                serde_json::json!({"point":point.to_array(),"low":low.map(|v|v.to_array()),
                "reference":reference.map(|v|v.to_array()),"mean_absolute_error_cd_m2":mean_error,
                "relative_mean_absolute_error":mean_error/mean_reference.max(0.001)}),
            );
        }
        std::fs::create_dir_all("out/indoor_gi").unwrap();
        std::fs::write("out/indoor_gi/reference.json",serde_json::to_vec_pretty(&serde_json::json!({
            "seed":scene.seed,"settings":BakeSettings::default(),"statistics":probes.statistics,
            "reference_note":"Same triangle/light transport integrator, independent sequence, 16384 rays and 8 bounces; analytical controls are separate unit tests.",
            "points":errors})).unwrap()).unwrap();
        eprintln!("GI statistics: {:?}", probes.statistics);
    }
}
