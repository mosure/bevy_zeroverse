//! Procedural interiors with optional AnnyBody people. Layout, surfaces and rendering are separate
//! so datasets can audit the sampled distribution without creating a GPU device.
pub mod appearance;
pub mod architecture;
pub mod cameras;
pub mod capacity;
mod clutter;
pub mod domain;
pub mod envelope;
pub mod floorplan;
mod footprint;
pub mod geometry;
pub mod gi;
pub mod humans;
pub mod items;
pub mod layout;
#[cfg(not(target_arch = "wasm32"))]
mod lighting;
pub mod materials;
pub mod metrics;
mod metrics_sort;
pub mod motion;
pub mod objects;
pub mod photometry;
mod placement;
mod plants;
pub use plants::{species_name as plant_species_name, SPECIES as PLANT_SPECIES};
pub mod preparation;
pub mod program;
mod program_coverage;
#[cfg(not(target_arch = "wasm32"))]
pub mod reference;
pub(crate) mod shading;
mod sky;
mod studio;
pub use shading::GlassFilter;
pub use studio::{StudioProgress, StudioSkip, StudioSkipReason, StudioStage, StudioStageTimes};
pub mod validation;

use crate::{
    app::BevyZeroverseConfig,
    camera::{PerspectiveSampler, ZeroverseCamera},
    ovoxel::OvoxelTracked,
    render::RenderMode,
    scene::{
        RegenerateSceneEvent, SceneAabbNode, SceneLoadedEvent, ZeroverseScene, ZeroverseSceneRoot,
        ZeroverseSceneSettings, ZeroverseSceneType,
    },
};
#[cfg(not(target_arch = "wasm32"))]
use bevy::pbr::{ScreenSpaceAmbientOcclusion, ScreenSpaceAmbientOcclusionQualityLevel};
use bevy::{
    anti_alias::fxaa::Fxaa,
    camera::Exposure,
    light::{AmbientLight, DirectionalLightShadowMap},
    post_process::bloom::Bloom,
    prelude::*,
};
#[cfg(feature = "viewer")]
use layout::IndoorManifest;
use rand::Rng;

/// Explicit feature budget. WebGPU Auto retains PBR, shadow maps and refraction;
/// SSAO is native-only. Portable omits costly effects and uses simple glazing.
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    Reflect,
    clap::ValueEnum,
)]
#[cfg_attr(feature = "python", pyo3::pyclass(eq, eq_int))]
pub enum IndoorQuality {
    /// Full PBR effects supported by the target, including shadows. Dataset default.
    #[default]
    Auto,
    /// Explicit reduced-effects profile: no shadows, GI, SSAO, bloom or refraction.
    /// This is not a throughput preset for full-quality datasets.
    Portable,
}

impl IndoorQuality {
    /// Diffuse probe volumes are native-only; Wasm retains direct PBR lighting.
    pub fn diffuse_gi(self) -> bool {
        self == Self::Auto && !cfg!(target_arch = "wasm32")
    }
    pub fn shadows(self) -> bool {
        self == Self::Auto
    }
    pub fn ssao(self) -> bool {
        self == Self::Auto && !cfg!(target_arch = "wasm32")
    }
    pub fn bloom(self) -> bool {
        self == Self::Auto
    }
    pub fn specular_transmission(self) -> bool {
        self == Self::Auto
    }
    pub fn shadow_map_size(self) -> usize {
        if cfg!(target_arch = "wasm32") || self == Self::Portable {
            1024
        } else {
            2048
        }
    }
}

pub struct ProceduralIndoorPlugin;

impl Plugin for ProceduralIndoorPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            motion::IndoorMotionPlugin,
            shading::IndoorShadingPlugin,
            materials::gpu::MaterialBakePlugin,
        ));
        app.init_resource::<IndoorSequence>();
        app.init_resource::<PendingIndoor>();
        app.init_resource::<IndoorGenerationStatus>();
        app.init_resource::<preparation::IndoorPrefetch>();
        if !app.world().contains_resource::<gi::IndoorGiSettings>() {
            let mut settings = gi::IndoorGiSettings::default();
            if let Some(config) = app.world().get_resource::<BevyZeroverseConfig>() {
                assert!(
                    (64..=16384).contains(&config.indoor_gi_rays),
                    "indoor_gi_rays must be between 64 and 16384"
                );
                settings.bake.rays_per_probe = config.indoor_gi_rays;
            }
            app.insert_resource(settings);
        }
        #[cfg(not(target_arch = "wasm32"))]
        app.init_resource::<gi::GiPrefetch>();
        #[cfg(not(target_arch = "wasm32"))]
        app.add_plugins(gi::gpu::GpuGiPlugin);
        app.add_systems(
            PreUpdate,
            (studio::advance.run_if(studio::enabled_or_armed), regenerate).chain(),
        );
        app.init_resource::<preparation::residency::FutureAssets>();
        preparation::studio_upload::install(app);
        #[cfg(not(target_arch = "wasm32"))]
        app.add_systems(
            PreUpdate,
            (lighting::finish, lighting::publish_probe)
                .chain()
                .after(regenerate),
        );
        app.add_systems(
            PostUpdate,
            configure_cameras
                .after(crate::render::anti_alias::ConfigurePreviewAa)
                .before(crate::camera::lens::LensPhotometry)
                .before(bevy::camera::CameraUpdateSystems),
        );
        app.add_systems(
            PostUpdate,
            humans::update_human_poses.after(bevy::transform::TransformSystems::Propagate),
        );
        #[cfg(feature = "viewer")]
        app.add_systems(
            PostUpdate,
            position_editor.after(crate::app::EditorCameraSetup),
        );
    }
}

#[derive(Resource, Default)]
struct IndoorSequence {
    configured_seed: Option<u64>,
    base_seed: Option<u64>,
    index: u64,
}

/// Reset deterministic indexed dataset generation, including repeated requests
/// for the same seed. The next regeneration uses exactly this seed.
pub fn reset_indoor_sequence(world: &mut World, seed: u64) {
    world.resource_mut::<BevyZeroverseConfig>().indoor_seed = Some(seed);
    world.insert_resource(IndoorSequence::default());
}

/// Retire a CPU construction rejection before acknowledging it to a consumer.
/// No app update, GPU wait, rendering or successor upload runs during retirement.
/// Existing submitted work owns its resources; request epochs are never reused.
pub(crate) fn retire_rejected_capture(world: &mut World, seed: u64) -> Result<(), String> {
    let args = world.resource::<BevyZeroverseConfig>();
    let sequence = world.resource::<IndoorSequence>();
    if !args.headless
        || args.editor
        || args.scene_type != ZeroverseSceneType::ProceduralIndoor
        || sequence
            .base_seed
            .map(|base| base.wrapping_add(sequence.index))
            != Some(seed)
        || world
            .resource::<crate::sample::CaptureProgress>()
            .readback_in_flight()
    {
        return Err("cannot retire scene rejection outside its idle headless transaction".into());
    }
    let mut copiers = world.query::<&crate::io::image_copy::ImageCopier>();
    if copiers.iter(world).any(|copier| !copier.idle()) {
        return Err("cannot retire rejected scene while a readback is pending or failed".into());
    }
    // Cancels owned preparation jobs and drops all speculative handle leases.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let discarded = world.resource::<PendingIndoor>().prefetched.len();
        world
            .resource_mut::<preparation::IndoorPrefetch>()
            .discarded += discarded as u64;
    }
    world.insert_resource(PendingIndoor::default());
    world
        .resource_mut::<preparation::residency::FutureAssets>()
        .clear();
    let mut roots = world.query_filtered::<Entity, With<ZeroverseScene>>();
    let roots: Vec<_> = roots.iter(world).collect();
    for root in roots {
        if let Ok(entity) = world.get_entity_mut(root) {
            entity.despawn();
        }
    }
    world.remove_resource::<layout::IndoorManifest>();
    world.remove_resource::<IndoorEnvironment>();
    world.remove_resource::<materials::gpu::Requests>();
    world.remove_resource::<materials::gpu::MaterialBakeStatistics>();
    world.remove_resource::<gi::BakeStatistics>();
    crate::human_motion::retire_scene(world);
    #[cfg(not(target_arch = "wasm32"))]
    {
        world.remove_resource::<gi::gpu::GpuBakeRequest>();
        world.remove_resource::<gi::gpu::GiGpuReadiness>();
        world.remove_resource::<lighting::PendingLighting>();
        world.remove_resource::<lighting::PendingProbe>();
        world.insert_resource(gi::GiPrefetch::default());
    }
    crate::sample::retire_rejected_buffers(world);
    crate::camera::retire_capture_targets(world);
    world.insert_resource(IndoorGenerationStatus::default());
    let next_index = world.resource::<IndoorSequence>().index.wrapping_add(1);
    world.resource_mut::<IndoorSequence>().index = next_index;
    // The next admitted update consumes this event; CPU-only waits stay idle.
    world.write_message(RegenerateSceneEvent);
    Ok(())
}

#[derive(Resource)]
#[cfg_attr(test, derive(Default))]
pub(crate) struct IndoorEnvironment {
    pub(crate) daylight_highlight_gamma: f32,
    pub(crate) white_balance: Vec2,
    map: EnvironmentMapLight,
    ev100: f32,
    has_gi: bool,
}

#[derive(Component)]
struct IndoorCameraConfigured;

#[derive(Resource, Default)]
pub(crate) struct IndoorGenerationStatus {
    pub pending: bool,
    pub lighting_pending: bool,
    pub skipped_seed: Option<u64>,
    pub(crate) attempted_seed: Option<u64>,
    pub(crate) consecutive_timeouts: u8,
}
impl IndoorGenerationStatus {
    pub fn busy(&self) -> bool {
        self.pending || self.lighting_pending
    }
}

/// While a new room is preparing, cameras from the retiring rig may still
/// be present (even for a replay of the same seed). They must not claim
/// compact output storage. Lighting can still be pending after replacement.
pub fn indoor_rig_pending(world: &World) -> bool {
    world
        .get_resource::<IndoorGenerationStatus>()
        .is_some_and(|status| status.pending)
}

/// Readiness for callers that previously assumed generation finished in N ticks.
pub fn indoor_generation_pending(world: &World) -> bool {
    world
        .get_resource::<IndoorGenerationStatus>()
        .is_some_and(IndoorGenerationStatus::busy)
        || world
            .get_resource::<crate::human_motion::HumanMotionReport>()
            .is_some_and(|motion| motion.pending)
}

#[derive(Resource, Default)]
struct PendingIndoor {
    studio: studio::Automation,
    key: Option<preparation::pipeline::Request>,
    prefetched: preparation::pipeline::Lookahead<preparation::pipeline::PreparationJob>,
    requested: bool,
    task: Option<preparation::pipeline::PreparationJob>,
    settings: Option<(
        BevyZeroverseConfig,
        ZeroverseSceneSettings,
        gi::IndoorGiSettings,
    )>,
}

#[derive(bevy::ecs::system::SystemParam)]
struct SpeculativePreparation<'w, 's> {
    time: crate::app::StudioTime<'w>,
    device: Option<Res<'w, bevy::render::renderer::RenderDevice>>,
    defaults: Option<Res<'w, crate::camera::DefaultZeroverseCamera>>,
    future_assets: ResMut<'w, preparation::residency::FutureAssets>,
    image_policy: Option<Res<'w, preparation::IndoorImagePolicy>>,
    uploads: Option<ResMut<'w, preparation::IndoorImageUploads>>,
    material_compute: Res<'w, materials::gpu::MaterialComputeAvailable>,
    capture: Option<Res<'w, crate::sample::CaptureProgress>>,
    sampler: Option<Res<'w, crate::sample::SamplerState>>,
    copiers: Query<'w, 's, crate::sample::IndexedCopier, With<crate::camera::ZeroverseCamera>>,
}

#[allow(clippy::too_many_arguments)]
fn regenerate(
    mut commands: Commands,
    args: Res<BevyZeroverseConfig>,
    settings: Res<ZeroverseSceneSettings>,
    mut events: MessageReader<RegenerateSceneEvent>,
    old: Query<Entity, With<ZeroverseScene>>,
    mut loaded: MessageWriter<SceneLoadedEvent>,
    mut sequence: ResMut<IndoorSequence>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    gi_settings: Res<gi::IndoorGiSettings>,
    human_assets: Option<Res<bevy_burn_human::BurnHumanAssets>>,
    mut pending: ResMut<PendingIndoor>,
    mut generation: ResMut<IndoorGenerationStatus>,
    mut prefetch: ResMut<preparation::IndoorPrefetch>,
    speculative: SpeculativePreparation,
) {
    let SpeculativePreparation {
        time,
        device,
        defaults,
        mut future_assets,
        image_policy,
        mut uploads,
        material_compute,
        capture,
        sampler,
        copiers,
    } = speculative;
    let image_policy = image_policy.as_deref().copied().unwrap_or_default();
    if let Some(uploads) = uploads.as_deref_mut() {
        uploads.0.clear();
    }
    #[cfg(not(target_arch = "wasm32"))]
    let current_indoor = settings.scene_type == ZeroverseSceneType::ProceduralIndoor
        && args.scene_type == ZeroverseSceneType::ProceduralIndoor;
    #[cfg(target_arch = "wasm32")]
    let _ = (&sampler, &copiers);
    if settings.scene_type != ZeroverseSceneType::ProceduralIndoor
        && (!events.is_empty() || !pending.requested)
    {
        *pending = PendingIndoor::default();
        future_assets.clear();
        commands.remove_resource::<materials::gpu::Requests>();
        commands.remove_resource::<materials::gpu::MaterialBakeStatistics>();
        generation.pending = false;
        generation.lighting_pending = false;
        generation.skipped_seed = None;
        generation.consecutive_timeouts = 0;
        generation.attempted_seed = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            commands.remove_resource::<gi::gpu::GpuBakeRequest>();
            commands.remove_resource::<gi::gpu::GiGpuReadiness>();
            commands.remove_resource::<lighting::PendingLighting>();
            commands.remove_resource::<lighting::PendingProbe>();
        }
        commands.remove_resource::<gi::BakeStatistics>();
        return;
    }
    if !events.is_empty() {
        #[cfg(not(target_arch = "wasm32"))]
        future_assets.cancel_gi();
        events.clear();
        let mut snapshot = args.clone();
        snapshot.indoor_gpu_materials &= pending.studio.gpu_available(material_compute.0);
        pending.settings = Some((snapshot, settings.clone(), *gi_settings));
        pending.task = None;
        pending.requested = true;
        generation.pending = true;
    }
    if !pending.requested {
        if !args.headless && args.regenerate_ms > 0 {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if prefetch.depth == 0 && pending.prefetched.len() != 0 {
            prefetch.discarded += pending.prefetched.len() as u64;
            pending.prefetched = default();
            future_assets.clear();
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if prefetch.depth == 0
            || !current_indoor
            || !args.headless
            || args.editor
            || sampler.as_ref().is_none_or(|state| !state.enabled)
            || args.indoor_seed != sequence.configured_seed
            || pending.key.as_ref().is_none_or(|key| {
                !key.matches_config(&args, &settings, *gi_settings, material_compute.0)
            })
        {
            future_assets.cancel_gi();
            return;
        }
        // Idle promotion consumes one authorized slot. Replenish only when an
        // actual next request extends that budget, preserving shard boundaries.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pending = &mut *pending;
            if let Some(key) = pending
                .key
                .as_ref()
                .filter(|key| !pending.prefetched.matches_plan(key.seed, &prefetch))
            {
                let (started, discarded) = pending.prefetched.fill_plan(
                    key,
                    prefetch.depth,
                    prefetch.explicit_seeds.as_deref(),
                    &prefetch.planned_camera_extents,
                    |next| next.spawn(&images, &materials, &meshes, image_policy),
                );
                if discarded > 0 {
                    future_assets.retain_prefix(pending.prefetched.len() - started);
                }
                prefetch.started += started as u64;
                prefetch.discarded += discarded as u64;
            }
        }
        // Preserve the existing capture boundary: stage future assets only
        // while exact current copies are pending. Ordinary idle preflight can
        // promote a successor later, with all capture cameras disabled.
        if !cfg!(target_arch = "wasm32")
            && args.headless
            && !args.editor
            && prefetch.depth > 0
            && capture
                .as_ref()
                .is_some_and(|capture| capture.readback_in_flight())
        {
            if let Some((key, job)) = pending.prefetched.front_mut() {
                #[cfg(not(target_arch = "wasm32"))]
                let copies_submitted = capture.as_ref().is_some_and(|capture| {
                    capture.copies_submitted(
                        copiers
                            .iter()
                            .filter(|(_, id)| {
                                sampler.as_ref().is_none_or(|s| s.emits(id.map(|i| i.0)))
                            })
                            .map(|(c, _)| (c.requested_id(), c.submitted_id())),
                    )
                });
                #[cfg(target_arch = "wasm32")]
                let copies_submitted = false;
                if future_assets.stage(
                    job,
                    key,
                    copies_submitted,
                    &mut images,
                    &mut materials,
                    &mut meshes,
                ) {
                    prefetch.staged_rooms += 1;
                    if let Some(uploads) = uploads.as_deref_mut() {
                        uploads.0.extend(future_assets.images.iter().copied());
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some((second_key, job)) = pending.prefetched.second_mut() {
                    // stage_second verifies adjacency to the exact staged head.
                    future_assets.stage_second(job, second_key, copies_submitted, &mut images);
                }
            }
        }
        return;
    }
    // A request is a snapshot: dragging a slider during preparation cannot
    // restart the job or mix its geometry with newer lighting/motion settings.
    let automatic =
        !args.headless && args.regenerate_ms > 0 && !sampler.as_ref().is_some_and(|s| s.enabled);
    let pending = &mut *pending;
    let (args, settings, gi_settings) = pending.settings.as_ref().expect("requested settings");
    if sequence.base_seed.is_none() || sequence.configured_seed != args.indoor_seed {
        sequence.configured_seed = args.indoor_seed;
        sequence.base_seed = Some(args.indoor_seed.unwrap_or_else(|| rand::rng().random()));
        sequence.index = 0;
        pending.task = None;
    }
    let seed = sequence.base_seed.unwrap().wrapping_add(sequence.index);
    let waiting_for_humans = args.indoor_human_density > 0.0 && human_assets.is_none();
    if automatic {
        generation.attempted_seed = Some(seed);
    }
    if automatic
        && pending
            .studio
            .requested_expired(seed, time.elapsed(), waiting_for_humans)
    {
        pending
            .studio
            .expire(time.elapsed(), &mut sequence, &mut generation);
        pending.studio.recover_empty_viewport = old.is_empty();
        pending.task = None;
        pending.key = None;
        pending.settings = None;
        pending.requested = false;
        generation.pending = false;
        future_assets.clear();
        return;
    }
    if waiting_for_humans {
        return;
    }
    let camera_extents = prefetch
        .active_camera_extents
        .as_ref()
        .filter(|(s, _)| *s == seed)
        .map(|(_, bank)| bank);
    // A regeneration replaces the immutable settings snapshot and clears the
    // task. Polling the same job need not clone JSON and every camera format.
    let matches = pending
        .key
        .as_ref()
        .is_some_and(|key| key.seed == seed && key.camera_extents.as_ref() == camera_extents);
    if pending.task.is_none() || !matches {
        let mut key = preparation::pipeline::Request::new(seed, args, settings, *gi_settings);
        key.camera_extents = camera_extents.cloned();
        // From this point the requested room must satisfy the ordinary complete
        // asset barrier, whether it came from lookahead or fresh construction.
        let studio_job = pending.studio.take(&key);
        let (task, discarded) = pending.prefetched.take(&key);
        prefetch.discarded += discarded as u64;
        if let Some(job) = studio_job {
            future_assets.clear();
            pending.task = Some(job);
        } else if let Some(mut task) = task {
            future_assets.promote(&key);
            prefetch.ready_hits += u64::from(task.is_ready());
            prefetch.staged_hits += u64::from(task.prepared().is_some_and(|p| p.assets_staged()));
            pending.task = Some(task);
            prefetch.hits += 1;
        } else {
            future_assets.clear();
            pending.task = Some(key.spawn(&images, &materials, &meshes, image_policy));
        }
        pending.key = Some(key);
    }
    let key = pending.key.as_ref().expect("requested indoor job");
    #[cfg(not(target_arch = "wasm32"))]
    let policy = preparation::wait::WaitPolicy::for_capture(
        args,
        sampler.as_deref(),
        capture.as_deref(),
        current_indoor,
        key.seed == seed,
    );
    let job = pending.task.as_mut().unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    let result = job.take_for_capture(policy);
    #[cfg(target_arch = "wasm32")]
    let result = job.take_ready();
    let Some(result) = result else {
        return;
    };
    let (args, settings, _) = pending.settings.take().expect("requested settings");
    pending.task = None;
    pending.requested = false;
    generation.pending = false;
    // A sampled angular lens can require larger faces than its logical
    // sensor. Fail through the usual request/Studio path while the old room,
    // render targets and their handles are still intact.
    let result = result.and_then(|scene| {
        if let Some(device) = device {
            let fallback = defaults
                .and_then(|c| c.resolution)
                .unwrap_or_else(|| UVec2::new(args.width as u32, args.height as u32));
            crate::camera::target_limits::indoor(
                &args,
                &scene.manifest,
                settings.num_cameras,
                fallback,
                &device.limits(),
            )?;
        }
        Ok(scene)
    });
    let mut prepared = match result {
        Ok(scene) => scene,
        Err(error) => {
            if automatic
                && matches!(
                    &error,
                    crate::sample::failure::CaptureError::Rejected { .. }
                )
            {
                warn!("Studio could not prepare seed {seed}: {error}");
            } else {
                error!("procedural_indoor generation rejected: {error}");
            }
            if !args.headless && !sampler.as_ref().is_some_and(|s| s.enabled) {
                if let Some(retry_at) = studio::next_attempt(key, &error, automatic, time.elapsed())
                {
                    sequence.index = sequence.index.wrapping_add(1);
                    if automatic {
                        pending.studio.record_skip((&error).into());
                        pending.studio.retry_after = Some(retry_at);
                        generation.skipped_seed = Some(seed);
                        pending.studio.recover_empty_viewport = old.is_empty();
                    }
                } else {
                    generation.skipped_seed = None;
                    generation.consecutive_timeouts = 0;
                    pending.studio.block(key.clone());
                }
            }
            commands.insert_resource(crate::sample::CaptureFailure(Some(error.to_string())));
            commands.insert_resource(crate::sample::failure::SceneCaptureError(Some(error)));
            return;
        }
    };
    if !args.headless && !sampler.as_ref().is_some_and(|s| s.enabled) {
        pending.studio.presented(time.elapsed());
        generation.skipped_seed = None;
        generation.consecutive_timeouts = 0;
    }
    // Live texture consumers can also drive a headless renderer without the sampler.
    if !sampler.as_ref().is_some_and(|s| s.enabled) && (!args.headless || !args.image_copiers) {
        commands.insert_resource(crate::sample::CaptureFailure::default());
        commands.insert_resource(crate::sample::failure::SceneCaptureError::default());
    }
    let insertion_started = bevy::platform::time::Instant::now();
    sequence.index = sequence.index.wrapping_add(1);
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let manifest = &prepared.manifest;
    if let Some(fast) = &manifest.fast_human_motion {
        commands.insert_resource(fast.report(manifest));
    } else {
        #[cfg(not(feature = "human_motion"))]
        commands.remove_resource::<crate::human_motion::HumanMotionReport>();
    }
    let material_set = &prepared.material_set;
    commands.insert_resource(material_set.gpu_bakes.statistics());
    commands.insert_resource(material_set.gpu_bakes.clone());
    commands.insert_resource(DirectionalLightShadowMap {
        size: args.indoor_quality.shadow_map_size(),
    });
    let has_gi = prepared.probes.is_some();
    let root = commands
        .spawn((
            Name::new(format!("procedural_indoor_{seed}")),
            ZeroverseScene,
            ZeroverseSceneRoot,
            crate::human_motion::SceneMotionPolicy(if manifest.fast_human_motion.is_some() {
                // Give successive procedural rooms distinct root epochs in model-enabled builds.
                Some(r#"{"engine":"procedural"}"#.into())
            } else {
                prepared.model_motion.take()
            }),
            Transform::from_rotation(Quat::from_rotation_y(manifest.world_yaw)),
            SceneAabbNode,
            OvoxelTracked,
            crate::ovoxel::OvoxelRegion::for_capture(manifest),
        ))
        .id();
    #[cfg(not(target_arch = "wasm32"))]
    {
        generation.lighting_pending = prepared.cpu_bake.is_some() || prepared.gpu_request.is_some();
        if let Some(task) = prepared.cpu_bake.take() {
            commands.insert_resource(lighting::PendingLighting { root, seed, task });
        } else {
            commands.remove_resource::<lighting::PendingLighting>();
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        commands.remove_resource::<gi::gpu::GpuBakeRequest>();
        commands.remove_resource::<gi::gpu::GiGpuReadiness>();
        commands.remove_resource::<lighting::PendingProbe>();
    }
    if let Some((image, transform, statistics)) = prepared.probes.take() {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(request) = prepared.gpu_request.as_ref() {
            commands.insert_resource(lighting::PendingProbe {
                root,
                image: image.clone(),
                transform,
                gpu: Some(request.readiness.clone()),
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        let publish_now = prepared.gpu_request.is_none();
        #[cfg(target_arch = "wasm32")]
        let publish_now = true;
        if publish_now {
            commands.spawn((
                Name::new("indoor_diffuse_irradiance"),
                bevy::light::IrradianceVolume {
                    voxels: image,
                    intensity: 1.0,
                    ..default()
                },
                transform,
                ChildOf(root),
            ));
        }
        commands.insert_resource(statistics);
    } else {
        commands.remove_resource::<gi::BakeStatistics>();
    }
    // A pre-staged CPU probe uses the same practical lights as a bake
    // completed after installation. Only GPU GI replaces these sources.
    #[cfg(not(target_arch = "wasm32"))]
    let gpu_gi = prepared.gpu_request.is_some();
    #[cfg(target_arch = "wasm32")]
    let gpu_gi = false;
    if !gpu_gi && (!args.headless || crate::render::sensor::captures_rgb(&args)) {
        objects::equipment::signals::strings::spawn_miniature_lights(manifest, root, &mut commands);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(request) = prepared.gpu_request.take() {
        commands.insert_resource(request.readiness.clone());
        commands.insert_resource(request);
    }
    let electric =
        architecture::spawn_metered_lights(manifest, args.indoor_quality, root, &mut commands);
    commands.insert_resource(IndoorEnvironment {
        map: material_set.environment.clone(),
        has_gi,
        ev100: manifest.ev100(),
        daylight_highlight_gamma: manifest.daylight_highlight_gamma(args.indoor_quality),
        white_balance: manifest.auto_white_balance(args.indoor_quality, electric),
    });
    for (index, camera) in manifest
        .cameras
        .iter()
        .take(settings.num_cameras)
        .enumerate()
    {
        let mut entity = commands.spawn((
            crate::camera::CaptureCameraIndex(index),
            ZeroverseCamera {
                resolution: camera.output_extent.map(|e| UVec2::from_array(e.size())),
                fisheye: camera.fisheye,
                perspective_sampler: PerspectiveSampler::exact(camera.fov_degrees),
                principal_point_offset: camera.principal_point_offset.unwrap_or_default(),
                trajectory: camera.runtime_trajectory(),
                ..default()
            },
            ChildOf(root),
        ));
        if let Some(profile) = manifest
            .appearance
            .as_ref()
            .filter(|_| !args.headless || crate::render::sensor::captures_rgb(&args))
            .and_then(|a| a.sensor.profile_for_camera(seed, index, camera))
        {
            entity.insert(profile);
        }
    }
    info!(
        "procedural_indoor seed={seed} version={} humans={} layout={:?} room={:?} instances={} cameras={}",
        manifest.generator_version,
        manifest.humans.len(),
        manifest.layout,
        manifest.room_size,
        manifest.objects.len(),
        settings.num_cameras
    );
    prepared.spawn_groups(root, &mut commands);
    if let Some(mut uploads) = uploads {
        uploads.record(&prepared.images);
    }
    prepared.images.commit(&mut images);
    prepared.materials.commit(&mut materials);
    prepared.meshes.commit(&mut meshes);
    prepared.timings.asset_insertion_seconds = insertion_started.elapsed().as_secs_f64();
    commands.insert_resource(prepared.timings);
    commands.insert_resource(prepared.manifest);
    loaded.write(SceneLoadedEvent);
    // Only explicit sequential capture asks for lookahead. Construction owns
    // CPU assets; the next room may upload immutable assets and two consecutive
    // ready rooms may bake static GI after current capture copies submit. Motion
    // and ECS installation still wait for an actual request.
    let depth = if args.headless && !args.editor {
        prefetch.depth
    } else {
        0
    };
    let (started, discarded) = pending.prefetched.fill_plan(
        key,
        depth,
        prefetch.explicit_seeds.as_deref(),
        &prefetch.planned_camera_extents,
        |next| next.spawn(&images, &materials, &meshes, image_policy),
    );
    #[cfg(not(target_arch = "wasm32"))]
    if discarded > 0 {
        future_assets.retain_prefix(pending.prefetched.len() - started);
    }
    prefetch.started += started as u64;
    prefetch.discarded += discarded as u64;
}

#[allow(clippy::type_complexity)]
fn configure_cameras(
    mut commands: Commands,
    args: Res<BevyZeroverseConfig>,
    mode: Res<RenderMode>,
    environment: Option<Res<IndoorEnvironment>>,
    cameras: Query<
        (
            Entity,
            Option<&IndoorCameraConfigured>,
            Ref<Msaa>,
            Has<crate::render::anti_alias::ManagedPreviewAa>,
        ),
        With<Camera3d>,
    >,
) {
    if args.scene_type != ZeroverseSceneType::ProceduralIndoor {
        for (entity, configured, _, managed_aa) in &cameras {
            if configured.is_some() {
                let mut e = commands.entity(entity);
                e.remove::<(
                    IndoorCameraConfigured,
                    EnvironmentMapLight,
                    AmbientLight,
                    Bloom,
                )>();
                #[cfg(not(target_arch = "wasm32"))]
                e.remove::<ScreenSpaceAmbientOcclusion>();
                if !managed_aa {
                    e.remove::<Fxaa>();
                }
                e.insert(Exposure::INDOOR);
                e.insert(bevy::pbr::ScreenSpaceTransmission::default());
            }
        }
        return;
    }
    let Some(environment) = environment else {
        return;
    };
    for (entity, configured, msaa, managed_aa) in &cameras {
        if configured.is_some()
            && !environment.is_changed()
            && !mode.is_changed()
            && !msaa.is_changed()
        {
            continue;
        }
        let mut e = commands.entity(entity);
        e.insert((
            IndoorCameraConfigured,
            bevy::pbr::ScreenSpaceTransmission {
                quality: if cfg!(target_arch = "wasm32") {
                    bevy::pbr::ScreenSpaceTransmissionQuality::High
                } else {
                    bevy::pbr::ScreenSpaceTransmissionQuality::Ultra
                },
                ..default()
            },
            Exposure {
                ev100: environment.ev100,
            },
            environment.map.clone(),
            bevy::light::ShadowFilteringMethod::Gaussian,
            // A camera override leaves legacy scenes' ambient settings intact.
            AmbientLight {
                color: Color::srgb(0.94, 0.96, 1.0),
                brightness: if environment.has_gi {
                    0.0
                } else {
                    environment.map.intensity * 0.15
                },
                ..default()
            },
        ));
        // Effects are RGB-only; annotation buffers retain the renderer's HDR precision.
        if *mode == RenderMode::Color {
            #[cfg(not(target_arch = "wasm32"))]
            if args.indoor_quality.ssao() && *msaa == Msaa::Off {
                e.insert(ScreenSpaceAmbientOcclusion {
                    quality_level: ScreenSpaceAmbientOcclusionQualityLevel::High,
                    constant_object_thickness: 0.12,
                    ..default()
                });
            } else {
                e.remove::<ScreenSpaceAmbientOcclusion>();
            }
            if !managed_aa {
                e.insert(crate::render::anti_alias::indoor_fxaa());
            }
            if args.indoor_quality.bloom() {
                e.insert(Bloom {
                    intensity: 0.035,
                    ..Bloom::NATURAL
                });
            } else {
                e.remove::<Bloom>();
            }
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            e.remove::<ScreenSpaceAmbientOcclusion>();
            e.remove::<Bloom>();
            if !managed_aa {
                e.remove::<Fxaa>();
            }
        }
    }
}

#[cfg(feature = "viewer")]
#[allow(clippy::type_complexity)]
fn position_editor(
    scene: Option<Res<IndoorManifest>>,
    args: Res<BevyZeroverseConfig>,
    mut cameras: Query<
        (
            &mut bevy::camera_controller::pan_orbit_camera::prelude::PanOrbitCamera,
            &mut Transform,
        ),
        (
            With<crate::camera::EditorCameraMarker>,
            With<crate::camera::ProcessedEditorCameraMarker>,
        ),
    >,
    mut last_seed: Local<Option<u64>>,
) {
    if args.scene_type != ZeroverseSceneType::ProceduralIndoor {
        return;
    }
    let Some(scene) = scene else {
        return;
    };
    if *last_seed == Some(scene.seed) {
        return;
    }
    let Some(view) = scene
        .cameras
        .iter()
        .find(|camera| !camera.is_ceiling_mounted())
        .or_else(|| scene.cameras.first())
    else {
        return;
    };
    for (mut orbit, mut tf) in &mut cameras {
        let rotation = Quat::from_rotation_y(scene.world_yaw);
        let target = rotation * view.target;
        *tf = if view.is_ceiling_mounted() {
            // A Y-up look-at is singular when the ceiling normal is vertical.
            // Preserve the calibrated mount orientation, including its roll.
            let pose = view.transform_at(0.);
            Transform::from_translation(rotation * pose.translation)
                .with_rotation(rotation * pose.rotation)
        } else {
            Transform::from_translation(rotation * view.start).looking_at(target, Vec3::Y)
        };
        let delta = rotation * (view.start - view.target);
        crate::app::orbit::reset(&mut orbit, delta.length());
        *last_seed = Some(scene.seed);
    }
}

#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod tests;
