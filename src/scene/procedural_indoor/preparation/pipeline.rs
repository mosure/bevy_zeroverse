//! Bounded lookahead for sequential capture. One completed future room may upload
//! immutable assets; entities, lighting and capture identity change only on demand.
use super::{PreparedIndoor, StagedAssets};
use crate::sample::failure::CaptureError;
use crate::scene::procedural_indoor::{
    appearance, cameras, gi,
    layout::{self, IndoorManifest},
    validation, IndoorQuality,
};
use crate::{app::BevyZeroverseConfig, scene::ZeroverseSceneSettings};
use bevy::{
    prelude::*,
    tasks::{AsyncComputeTaskPool, Task},
};
use rand::Rng;
#[cfg(target_arch = "wasm32")]
pub(in crate::scene::procedural_indoor) mod browser;
mod generated;
mod rig;

pub(crate) type PreparationTask = Task<Result<PreparedIndoor, CaptureError>>;

/// Poll a future room without consuming it or exposing speculative errors to the
/// current capture. A rejection is delivered only when its seed is requested.
pub(crate) struct PreparationJob {
    task: Option<PreparationTask>,
    ready: Option<Result<PreparedIndoor, CaptureError>>,
}
impl PreparationJob {
    #[cfg(test)]
    pub(in crate::scene::procedural_indoor) fn completed(
        ready: Result<PreparedIndoor, CaptureError>,
    ) -> Self {
        Self {
            task: None,
            ready: Some(ready),
        }
    }
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::scene::procedural_indoor) fn pending_for_test() -> Self {
        Self {
            task: Some(AsyncComputeTaskPool::get().spawn(std::future::pending())),
            ready: None,
        }
    }
    fn poll(&mut self) {
        if let Some(task) = &mut self.task {
            if let Some(result) = bevy::tasks::block_on(bevy::tasks::poll_once(task)) {
                self.ready = Some(result);
                self.task = None;
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn take_for_capture(
        &mut self,
        policy: super::wait::WaitPolicy,
    ) -> Option<Result<PreparedIndoor, CaptureError>> {
        if let Some(task) = &mut self.task {
            let value = super::wait::poll_current(policy, task)?;
            self.task = None;
            return Some(value);
        }
        self.ready.take()
    }
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn take_ready(&mut self) -> Option<Result<PreparedIndoor, CaptureError>> {
        self.poll();
        self.ready.take()
    }
    pub(crate) fn prepared(&mut self) -> Option<&mut PreparedIndoor> {
        self.poll();
        self.ready.as_mut().and_then(|result| result.as_mut().ok())
    }
    pub(crate) fn error(&mut self) -> Option<&CaptureError> {
        self.poll();
        self.ready.as_ref()?.as_ref().err()
    }
    pub(crate) fn is_ready(&mut self) -> bool {
        self.poll();
        self.ready.is_some()
    }
}

/// Only enable when a caller intends to capture the next consecutive seed.
/// One-shot, random-access and interactive callers do no speculative work.
#[derive(Resource, Default, Clone, Debug, serde::Serialize)]
pub struct IndoorPrefetch {
    /// Requested future consecutive rooms, capped by MAX_DEPTH. Zero disables.
    pub depth: usize,
    /// Exact upcoming seeds, excluding the active capture. Some(empty) disables
    /// consecutive speculation. This reserves CPU preparation, never GPU demand.
    #[serde(skip)]
    pub explicit_seeds: Option<Vec<u64>>,
    #[serde(skip)]
    pub active_camera_extents: Option<(u64, Vec<bevy_zeroverse_capture::formats::CameraExtent>)>,
    /// Exact banks for consecutive or explicitly planned successors. Omitted entries sample the generator policy.
    #[serde(skip)]
    pub planned_camera_extents: Vec<Option<Vec<crate::camera::formats::CameraExtent>>>,
    pub started: u64,
    pub hits: u64,
    pub discarded: u64,
    /// Hits whose CPU preparation was already complete when requested.
    pub ready_hits: u64,
    /// Future asset sets submitted to Bevy preparation; not GPU completion fences.
    pub staged_rooms: u64,
    pub staged_hits: u64,
    /// One known successor may finish preparation while the consumer is busy.
    /// These counters exclude captured samples and never enter dataset identity.
    pub idle_started: u64,
    pub idle_ready: u64,
    pub idle_failed: u64,
}

pub const MAX_DEPTH: usize = 4;

/// Consecutive jobs share a fixed capacity; a changed request cancels the old
/// queue. Values stay owned until promotion or cancellation, never detached.
pub(crate) struct Lookahead<T>(std::collections::VecDeque<(Request, T)>);

impl<T> Default for Lookahead<T> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<T> Lookahead<T> {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn front_key(&self) -> Option<&Request> {
        self.0.front().map(|(key, _)| key)
    }
    pub(crate) fn front_mut(&mut self) -> Option<&mut T> {
        self.0.front_mut().map(|(_, job)| job)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn second_mut(&mut self) -> Option<(&Request, &mut T)> {
        self.0.get_mut(1).map(|(key, job)| (&*key, job))
    }
    pub(crate) fn take(&mut self, request: &Request) -> (Option<T>, usize) {
        if self.0.front().is_some_and(|(key, _)| key == request) {
            return (self.0.pop_front().map(|(_, task)| task), 0);
        }
        let discarded = self.0.len();
        self.0.clear();
        (None, discarded)
    }

    #[cfg(test)]
    pub(crate) fn fill(
        &mut self,
        current: &Request,
        depth: usize,
        spawn: impl FnMut(&Request) -> T,
    ) -> (usize, usize) {
        self.fill_seeds(current, depth, None, spawn)
    }
    #[cfg(test)]
    pub(crate) fn fill_seeds(
        &mut self,
        current: &Request,
        depth: usize,
        seeds: Option<&[u64]>,
        spawn: impl FnMut(&Request) -> T,
    ) -> (usize, usize) {
        self.fill_plan(current, depth, seeds, &[], spawn)
    }
    pub(crate) fn fill_plan(
        &mut self,
        current: &Request,
        depth: usize,
        seeds: Option<&[u64]>,
        banks: &[Option<Vec<crate::camera::formats::CameraExtent>>],
        mut spawn: impl FnMut(&Request) -> T,
    ) -> (usize, usize) {
        let depth = depth
            .min(MAX_DEPTH)
            .min(seeds.map_or(usize::MAX, <[u64]>::len));
        let mut discarded = self.0.len().saturating_sub(depth);
        self.0.truncate(depth);
        let mut key = current.clone();
        let mut started = 0;
        for i in 0..depth {
            key.seed = seeds.map_or_else(|| key.seed.wrapping_add(1), |seeds| seeds[i]);
            key.camera_extents = banks.get(i).cloned().flatten();
            if self.0.get(i).is_some_and(|(old, _)| *old != key) {
                discarded += self.0.len() - i;
                self.0.truncate(i);
            }
            if i >= self.0.len() {
                self.0.push_back((key.clone(), spawn(&key)));
                started += 1;
            }
        }
        (started, discarded)
    }
}

/// All inputs consumed by CPU construction, including camera/appearance/motion
/// JSON. A change to any of these must invalidate a speculative room.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(test, target_arch = "wasm32"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(crate) struct Request {
    pub(crate) seed: u64,
    #[cfg_attr(any(test, target_arch = "wasm32"), serde(default))]
    pub(crate) camera_extents: Option<Vec<bevy_zeroverse_capture::formats::CameraExtent>>,
    layout: layout::IndoorLayout,
    density: u32,
    humans: u32,
    cameras: usize,
    aspect: u32,
    rotation: bool,
    quality: IndoorQuality,
    gi: gi::BakeSettings,
    gi_enabled: bool,
    gi_gpu: bool,
    gpu_materials: bool,
    #[cfg_attr(any(test, target_arch = "wasm32"), serde(default))]
    dynamic_scene: bool,
    camera: Option<String>,
    appearance: Option<String>,
    clutter: Option<String>,
    motion: Option<String>,
    indoor_motion: Option<String>,
}

impl Request {
    pub(in crate::scene::procedural_indoor) fn valid_inputs(&self) -> bool {
        generated::Inputs::parse(self).is_ok()
    }

    pub(crate) fn matches_config(
        &self,
        args: &BevyZeroverseConfig,
        settings: &ZeroverseSceneSettings,
        gi: gi::IndoorGiSettings,
        material_compute: bool,
    ) -> bool {
        let mut expected = Self::new(self.seed, args, settings, gi);
        expected.gpu_materials &= material_compute;
        // Exact extents belong to this transaction. A renderer config comparison
        // must not retire its valid lookahead on every idle update.
        expected.camera_extents.clone_from(&self.camera_extents);
        *self == expected
    }

    pub(crate) fn new(
        seed: u64,
        args: &BevyZeroverseConfig,
        settings: &ZeroverseSceneSettings,
        gi: gi::IndoorGiSettings,
    ) -> Self {
        Self {
            seed,
            camera_extents: None,
            layout: args.indoor_layout,
            density: args.indoor_density.to_bits(),
            humans: args.indoor_human_density.to_bits(),
            // An editor-only scene historically reserves a reference camera
            // even with no capture cameras. Headless capture requires a view.
            cameras: if args.headless {
                settings.num_cameras
            } else {
                settings.num_cameras.max(1)
            },
            // Reject invalid external dimensions before float-to-integer casts
            // could turn infinity into an apparently valid finite aspect ratio.
            aspect: if args.width.is_finite() && args.height.is_finite() {
                (args.width as u32 as f32 / args.height as u32 as f32).to_bits()
            } else {
                f32::NAN.to_bits()
            },
            rotation: settings.rotation_augmentation,
            quality: args.indoor_quality,
            gi: gi.bake,
            gi_enabled: gi.enabled,
            // Interactive CPU baking leaves the presentation queue responsive.
            gi_gpu: gi.gpu && args.headless,
            gpu_materials: args.indoor_gpu_materials,
            dynamic_scene: args.dynamic_scene,
            camera: args.indoor_camera.clone(),
            appearance: args.indoor_appearance.clone(),
            clutter: args.indoor_clutter.clone(),
            motion: args.human_motion.clone(),
            indoor_motion: args.indoor_motion.clone(),
        }
    }

    pub(crate) fn gpu_materials_available(&mut self, available: bool) {
        self.gpu_materials &= available;
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn successor(&self) -> Self {
        Self {
            seed: self.seed.wrapping_add(1),
            camera_extents: None,
            ..self.clone()
        }
    }

    pub(crate) fn spawn(
        &self,
        images: &Assets<Image>,
        materials: &Assets<StandardMaterial>,
        meshes: &Assets<Mesh>,
    ) -> PreparationJob {
        let request = self.clone();
        let images = StagedAssets::new(images);
        let materials = StagedAssets::new(materials);
        let meshes = StagedAssets::new(meshes);
        let task = AsyncComputeTaskPool::get().spawn(request.prepare(images, materials, meshes));
        PreparationJob {
            task: Some(task),
            ready: None,
        }
    }

    async fn prepare(
        self,
        images: StagedAssets<Image>,
        materials: StagedAssets<StandardMaterial>,
        meshes: StagedAssets<Mesh>,
    ) -> Result<PreparedIndoor, CaptureError> {
        let request = self;
        let all_started = bevy::platform::time::Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let plan = generated::plan(&request)?;
        #[cfg(target_arch = "wasm32")]
        let plan = browser::plan(&request).await?;
        let generated::Plan {
            mut scene,
            late_rig,
            mut moving_humans,
            model_motion,
            layout_seconds,
            mut cameras_seconds,
            mut validation_seconds,
            mut motion_planning_seconds,
        } = plan;
        let fitted = super::geometry::FittedRoom::build(&mut scene, &moving_humans).await?;
        if let Some(fast) = &scene.fast_human_motion {
            fast.acceptance(&scene)
                .map_err(|e| generated::failure(request.seed, "procedural motion", e.into()))?;
        }
        if let Some(rig) = late_rig {
            if let Some(json) = &model_motion {
                let started = bevy::platform::time::Instant::now();
                let policy = crate::human_motion::HumanMotionConfig::parse(json)?;
                moving_humans =
                    crate::human_motion::planning::reserve_model_routes(&mut scene, &policy)
                        .map_err(|e| {
                            generated::failure(request.seed, "motion planning", e.into())
                        })?;
                motion_planning_seconds += started.elapsed().as_secs_f64();
            }
            let started = bevy::platform::time::Instant::now();
            let validation = rig.place_fitted(&mut scene).await?;
            let elapsed = started.elapsed().as_secs_f64();
            validation_seconds += validation;
            cameras_seconds += (elapsed - validation).max(0.);
        }
        let mut prepared = PreparedIndoor::from_fitted(
            scene,
            fitted,
            request.quality,
            gi::IndoorGiSettings {
                enabled: request.gi_enabled,
                gpu: request.gi_gpu,
                bake: request.gi,
            },
            moving_humans,
            images,
            materials,
            meshes,
            request.gpu_materials,
        )
        .await?;
        prepared.model_motion = model_motion;
        prepared.timings.layout_seconds = layout_seconds;
        prepared.timings.cameras_seconds = cameras_seconds;
        let wall = &mut prepared.timings.wall;
        wall.layout_seconds = layout_seconds;
        wall.cameras_seconds = cameras_seconds;
        wall.validation_seconds = validation_seconds;
        wall.motion_planning_seconds += motion_planning_seconds;
        wall.finish(all_started.elapsed().as_secs_f64());
        // Disabled by default; attribute CPU work without adding timings to
        // deterministic dataset metadata or changing capture readiness.
        debug!(target: "bevy_zeroverse::preparation", seed = request.seed,
            timings = %serde_json::to_string(&prepared.timings).expect("finite preparation durations"),
            "indoor preparation complete");
        Ok(prepared)
    }
}

/// Prepare the same immutable scene/asset plan used by interactive and sequential
/// capture. No render device is required. GPU material/GI requests are prepared,
/// not executed: callers must honor render readiness before consuming pixels.
/// Timing diagnostics never enter the seeded manifest or training annotations.
pub async fn prepare_indoor(
    seed: u64,
    args: &BevyZeroverseConfig,
    settings: &ZeroverseSceneSettings,
    gi: gi::IndoorGiSettings,
    images: StagedAssets<Image>,
    materials: StagedAssets<StandardMaterial>,
    meshes: StagedAssets<Mesh>,
) -> Result<PreparedIndoor, String> {
    prepare_indoor_typed(seed, args, settings, gi, images, materials, meshes)
        .await
        .map_err(|error| error.to_string())
}

/// Typed CPU preparation for producers that distinguish an unusable sampled
/// scene from invalid configuration. A rejection here is **not retired**: the
/// owner of a live capture transaction must retire it before returning credit.
/// Loaded manifests and renderer/device/transport failures are outside this API.
pub async fn prepare_indoor_typed(
    seed: u64,
    args: &BevyZeroverseConfig,
    settings: &ZeroverseSceneSettings,
    gi: gi::IndoorGiSettings,
    images: StagedAssets<Image>,
    materials: StagedAssets<StandardMaterial>,
    meshes: StagedAssets<Mesh>,
) -> Result<PreparedIndoor, CaptureError> {
    Request::new(seed, args, settings, gi)
        .prepare(images, materials, meshes)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_failure_is_retained_until_requested() {
        let mut job = PreparationJob::completed(Err("future seed rejected".into()));
        assert!(job.prepared().is_none());
        assert!(job.prepared().is_none());
        assert!(job.is_ready());
        assert_eq!(
            job.take_ready()
                .unwrap()
                .err()
                .map(|e| e.to_string())
                .as_deref(),
            Some("future seed rejected")
        );
        assert!(job.take_ready().is_none());
    }

    #[test]
    fn lookahead_is_bounded_contiguous_and_drains_at_end_of_capture() {
        let mut queue = Lookahead::default();
        let mut key = Request::new(u64::MAX - 1, &default(), &default(), default());
        let mut starts = 0;
        for remaining in (0..9).rev() {
            if remaining < 8 {
                assert_eq!(queue.take(&key), (Some(key.seed), 0));
            }
            let (started, discarded) = queue.fill(&key, remaining, |next| next.seed);
            starts += started;
            assert_eq!(discarded, 0);
            assert_eq!(queue.0.len(), remaining.min(MAX_DEPTH));
            key = key.successor();
        }
        assert_eq!(starts, 8);
        assert!(queue.0.is_empty());

        queue.fill(&key, 4, |next| next.seed);
        assert_eq!(queue.take(&key), (None, 4));
        assert!(queue.0.is_empty());
        queue.fill(&key, 4, |next| next.seed);
        assert_eq!(queue.fill(&key, 0, |_| panic!("disabled")), (0, 4));
        assert!(queue.0.is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gi_lookahead_is_limited_to_the_second_contiguous_slot() {
        let key = Request::new(u64::MAX - 1, &default(), &default(), default());
        let mut queue = Lookahead::default();
        assert!(queue.second_mut().is_none());
        queue.fill(&key, 1, |next| next.seed);
        assert!(queue.second_mut().is_none());
        queue.fill(&key, MAX_DEPTH, |next| next.seed);
        let (second_key, value) = queue.second_mut().unwrap();
        assert_eq!(*second_key, key.successor().successor());
        *value = 91;
        assert_eq!(queue.take(&key.successor()), (Some(u64::MAX), 0));
        assert_eq!(queue.take(&key.successor().successor()), (Some(91), 0));
        assert_eq!(queue.second_mut().unwrap().0.seed, 2);
        assert_eq!(queue.take(&key), (None, 2));
        assert!(queue.second_mut().is_none());
    }

    #[test]
    fn lookahead_matches_seed_and_format_including_repeated_requests() {
        use crate::camera::formats::CameraExtent;
        let key = Request::new(10, &default(), &default(), default());
        let landscape = Some(vec![CameraExtent {
            width: 21,
            height: 15,
        }]);
        let portrait = Some(vec![CameraExtent {
            width: 15,
            height: 21,
        }]);
        for seeds in [None, Some([11, 11].as_slice())] {
            let mut queue = Lookahead::default();
            let plan = [landscape.clone(), portrait.clone()];
            assert_eq!(
                queue.fill_plan(&key, 2, seeds, &plan, |next| next.clone()),
                (2, 0)
            );
            let swapped = [landscape.clone(), landscape.clone()];
            assert_eq!(
                queue.fill_plan(&key, 2, seeds, &swapped, |next| next.clone()),
                (1, 1)
            );
            for i in 0..2 {
                let requested = Request {
                    seed: seeds.map_or(11 + i as u64, |s| s[i]),
                    camera_extents: landscape.clone(),
                    ..key.clone()
                };
                assert_eq!(queue.take(&requested), (Some(requested), 0));
            }
        }
    }

    #[test]
    fn explicit_strided_and_repeated_seeds_retain_exact_jobs() {
        let key = Request::new(10, &default(), &default(), default());
        let mut queue = Lookahead::default();
        assert_eq!(
            queue.fill_seeds(&key, 4, Some(&[14, 18, 14]), |next| next.seed),
            (3, 0)
        );
        let next = Request {
            seed: 14,
            ..key.clone()
        };
        assert_eq!(queue.take(&next), (Some(14), 0));
        assert_eq!(
            queue.fill_seeds(&next, 4, Some(&[18, 14, 31]), |next| next.seed),
            (1, 0)
        );
        assert_eq!(
            queue.take(&Request {
                seed: 18,
                ..key.clone()
            }),
            (Some(18), 0)
        );
        // Replacing the suffix retains the common prefix and retires obsolete jobs.
        assert_eq!(
            queue.fill_seeds(&key, 4, Some(&[14, 99]), |next| next.seed),
            (1, 1)
        );
        assert_eq!(queue.take(&next), (Some(14), 0));
        assert_eq!(
            queue.fill_seeds(&key, 4, Some(&[]), |_| panic!("no speculative successor")),
            (0, 1)
        );
    }

    #[test]
    fn lookahead_requires_exact_construction_inputs_and_consumes_the_slot() {
        let args = BevyZeroverseConfig {
            headless: true,
            ..default()
        };
        let scene = ZeroverseSceneSettings {
            num_cameras: 3,
            ..default()
        };
        let gi = gi::IndoorGiSettings::default();
        let expected = Request::new(202, &args, &scene, gi);
        let mut slot = Lookahead(std::collections::VecDeque::from([(expected.clone(), 7)]));
        assert_eq!(slot.take(&expected), (Some(7), 0));
        assert!(slot.0.is_empty());
        let mut changes = vec![Request::new(203, &args, &scene, gi)];
        for update in [
            |a: &mut BevyZeroverseConfig| a.indoor_camera = Some("{}".into()),
            |a: &mut BevyZeroverseConfig| a.indoor_appearance = Some("{}".into()),
            |a: &mut BevyZeroverseConfig| a.indoor_clutter = Some("{}".into()),
            |a: &mut BevyZeroverseConfig| a.human_motion = Some("{}".into()),
            |a: &mut BevyZeroverseConfig| a.dynamic_scene = !a.dynamic_scene,
            |a: &mut BevyZeroverseConfig| a.indoor_motion = Some("{}".into()),
            |a: &mut BevyZeroverseConfig| a.indoor_density *= 0.5,
            |a: &mut BevyZeroverseConfig| a.indoor_human_density = 0.9,
            |a: &mut BevyZeroverseConfig| a.width *= 2.0,
            |a: &mut BevyZeroverseConfig| a.indoor_quality = IndoorQuality::Portable,
            |a: &mut BevyZeroverseConfig| a.indoor_layout = layout::IndoorLayout::Conference,
        ] {
            let mut changed = args.clone();
            update(&mut changed);
            changes.push(Request::new(202, &changed, &scene, gi));
        }
        changes.push(Request::new(
            202,
            &args,
            &scene,
            gi::IndoorGiSettings {
                enabled: false,
                ..gi
            },
        ));
        changes.push(Request::new(
            202,
            &args,
            &scene,
            gi::IndoorGiSettings { gpu: false, ..gi },
        ));
        changes.push(Request::new(
            202,
            &args,
            &scene,
            gi::IndoorGiSettings {
                bake: gi::BakeSettings {
                    rays_per_probe: gi.bake.rays_per_probe * 2,
                    ..gi.bake
                },
                ..gi
            },
        ));
        let mut changed = scene.clone();
        changed.num_cameras += 1;
        changes.push(Request::new(202, &args, &changed, gi));
        changed = scene.clone();
        changed.rotation_augmentation = !changed.rotation_augmentation;
        changes.push(Request::new(202, &args, &changed, gi));
        for changed in changes {
            let mut slot = Lookahead(std::collections::VecDeque::from([(expected.clone(), 7)]));
            assert_eq!(slot.take(&changed), (None, 1), "{changed:?}");
            assert!(slot.0.is_empty());
        }
        assert_eq!(
            Request::new(u64::MAX, &args, &scene, gi).successor().seed,
            0
        );
    }

    #[test]
    fn lookahead_preserves_errors_for_the_requested_seed() {
        let key = Request::new(202, &default(), &default(), default());
        let mut slot = Lookahead(std::collections::VecDeque::from([(
            key.clone(),
            Err::<(), _>("invalid requested scene"),
        )]));
        assert_eq!(slot.take(&key), (Some(Err("invalid requested scene")), 0));
        assert!(slot.0.is_empty());
        assert_eq!(IndoorPrefetch::default().depth, 0);
    }
}
