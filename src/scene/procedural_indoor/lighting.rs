//! Publish complete interactive irradiance volumes without delaying room display.
use super::{gi, materials, preparation::wait, IndoorEnvironment, IndoorGenerationStatus};
use crate::{
    app::BevyZeroverseConfig,
    io::image_copy::CapturePipelineReadiness,
    sample::{CaptureBlocker, CaptureProgress, CaptureReadiness, SamplerState},
    scene::ZeroverseSceneType,
};
use bevy::{
    prelude::*,
    tasks::{Task, TaskPool, TaskPoolBuilder},
};

pub(super) fn prepare(
    scene: std::sync::Arc<gi::BakeScene>,
    settings: gi::BakeSettings,
    seed: u64,
) -> Task<gi::ProbeData> {
    // Serialize full-volume bakes; each may use the configured probe workers.
    static POOL: std::sync::OnceLock<TaskPool> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        TaskPoolBuilder::new()
            .num_threads(1)
            .thread_name("indoor-lighting".into())
            .build()
    });
    let Some(controller) = bevy::tasks::AsyncComputeTaskPool::try_get() else {
        return pool.spawn(async move { scene.bake(settings, seed) });
    };
    // Dropping a Task cannot interrupt a synchronous poll already inside bake().
    // Keep the scene in its owning future until the serialized worker actually
    // starts. Canceled queued rooms release their geometry even if it is busy.
    let input = std::sync::Arc::new(std::sync::Mutex::new(Some(scene)));
    let owner = std::sync::Arc::new(());
    let wanted = std::sync::Arc::downgrade(&owner);
    let queued = std::sync::Arc::downgrade(&input);
    let worker = pool.spawn(async move {
        let scene = queued.upgrade()?.lock().unwrap().take()?;
        scene.bake_while(settings, seed, || wanted.strong_count() != 0)
    });
    controller.spawn(async move {
        let volume = worker.await.expect("a live lighting request owns the bake");
        drop((owner, input));
        volume
    })
}

#[derive(Resource)]
pub(super) struct PendingLighting {
    pub root: Entity,
    pub seed: u64,
    pub task: Task<gi::ProbeData>,
}

/// A failed task resumes unwinding when its handle is polled. Its owner
/// discards the handle on error and never publishes a partial volume.
pub(super) fn poll(
    seed: u64,
    task: &mut Task<gi::ProbeData>,
    policy: wait::WaitPolicy,
) -> Result<Option<gi::ProbeData>, crate::sample::failure::CaptureError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait::poll_current(policy, task)
    }))
    .map_err(|payload| super::preparation::workers::failure(seed, "lighting", payload))
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct LightingCapture<'w> {
    args: Res<'w, BevyZeroverseConfig>,
    sampler: Option<Res<'w, SamplerState>>,
    capture: Option<Res<'w, CaptureProgress>>,
    readiness: Option<Res<'w, CaptureReadiness>>,
    pipelines: Option<Res<'w, CapturePipelineReadiness>>,
    materials: Option<Res<'w, materials::gpu::Requests>>,
}

impl LightingCapture<'_> {
    fn wait_policy(&self, root: Entity, settled: bool) -> wait::WaitPolicy {
        // Until the current root's uploads and compute jobs are ready, advancing
        // the render app can make progress independently of the CPU bake.
        let cpu_only = settled
            && self
                .readiness
                .as_ref()
                .is_some_and(|r| r.blocker == Some(CaptureBlocker::Lighting))
            && self
                .pipelines
                .as_ref()
                .is_some_and(|p| p.ready_for_scene(root))
            && self.materials.as_ref().is_none_or(|m| m.ready());
        wait::WaitPolicy::for_capture(
            &self.args,
            self.sampler.as_deref(),
            self.capture.as_deref(),
            self.args.scene_type == ZeroverseSceneType::ProceduralIndoor,
            cpu_only,
        )
    }
}

pub(super) fn finish(
    mut commands: Commands,
    job: Option<ResMut<PendingLighting>>,
    roots: Query<(), With<crate::scene::ZeroverseScene>>,
    mut images: ResMut<Assets<Image>>,
    mut generation: ResMut<IndoorGenerationStatus>,
    environment: Option<ResMut<IndoorEnvironment>>,
    capture: LightingCapture,
) {
    let Some(mut job) = job else {
        return;
    };
    if !roots.contains(job.root) {
        generation.lighting_pending = false;
        commands.remove_resource::<PendingLighting>();
        return;
    }
    let policy = capture.wait_policy(job.root, !job.is_added() && !generation.pending);
    let data = match poll(job.seed, &mut job.task, policy) {
        Ok(Some(data)) => data,
        Ok(None) => return,
        Err(error) => {
            error!("{error}");
            commands.remove_resource::<PendingLighting>();
            commands.insert_resource(crate::sample::CaptureFailure(Some(error.to_string())));
            commands.insert_resource(crate::sample::failure::SceneCaptureError(Some(error)));
            generation.lighting_pending = false;
            return;
        }
    };
    // Bevy gathers probes in ExtractSchedule before it uploads images.
    // Releasing the cameras now can compile an entire unlit set of PBR
    // variants while the real volume waits for the next extraction.
    commands.insert_resource(PendingProbe {
        root: job.root,
        image: images.add(data.image()),
        transform: data.transform(),
        gpu: None,
    });
    commands.insert_resource(data.statistics);
    commands.remove_resource::<PendingLighting>();
    if let Some(mut environment) = environment {
        environment.has_gi = true;
    }
}

/// Give the CPU image one upload pass or wait for a submitted GPU bake.
/// Parent propagation and the extraction-time residency check still apply.
#[derive(Resource)]
pub(super) struct PendingProbe {
    pub root: Entity,
    pub image: Handle<Image>,
    pub transform: Transform,
    pub gpu: Option<gi::gpu::GiGpuReadiness>,
}

pub(super) fn publish_probe(
    mut commands: Commands,
    pending: Option<Res<PendingProbe>>,
    roots: Query<(), With<crate::scene::ZeroverseScene>>,
    mut generation: ResMut<IndoorGenerationStatus>,
) {
    let Some(pending) = pending else {
        return;
    };
    if !roots.contains(pending.root) {
        commands.remove_resource::<PendingProbe>();
        generation.lighting_pending = false;
        return;
    }
    if pending.is_added() || pending.gpu.as_ref().is_some_and(|bake| !bake.ready()) {
        return;
    }
    commands.spawn((
        Name::new("indoor_diffuse_irradiance"),
        bevy::light::IrradianceVolume {
            voxels: pending.image.clone(),
            intensity: 1.,
            ..default()
        },
        pending.transform,
        ChildOf(pending.root),
    ));
    commands.remove_resource::<PendingProbe>();
    generation.lighting_pending = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ZeroverseScene;

    #[cfg(panic = "unwind")]
    #[test]
    fn failed_live_bake_is_reported_once_without_publishing_a_volume() {
        let mut app = App::new();
        let root = app.world_mut().spawn(ZeroverseScene).id();
        let pool = super::super::preparation::workers::pool();
        let task = pool.spawn_local(async { panic!("failed probe integration") });
        pool.with_local_executor(|executor| while executor.try_tick() {});
        app.insert_resource(PendingLighting {
            root,
            seed: 71,
            task,
        })
        .insert_resource(IndoorGenerationStatus {
            lighting_pending: true,
            ..default()
        })
        .insert_resource(BevyZeroverseConfig {
            headless: true,
            ..default()
        })
        .init_resource::<Assets<Image>>()
        .add_systems(PreUpdate, finish);
        app.update();
        assert!(matches!(
            crate::sample::failure::take_capture_failure(app.world_mut()),
            Some(crate::sample::failure::CaptureError::Failed(detail))
            if detail.contains("seed 71") && detail.contains("failed probe integration")
        ));
        assert!(!app.world().contains_resource::<PendingLighting>());
        app.update();
        assert_eq!(volumes(&mut app), 0);
        assert!(crate::sample::failure::take_capture_failure(app.world_mut()).is_none());
    }

    #[test]
    fn cpu_lighting_wait_requires_the_current_resident_root_and_a_waiting_capture() {
        use bevy::ecs::system::RunSystemOnce;

        fn may_wait(world: &mut World, root: Entity, settled: bool) -> bool {
            world
                .run_system_once(move |capture: LightingCapture| {
                    capture.wait_policy(root, settled).enabled()
                })
                .unwrap()
        }
        let mut world = World::new();
        let root = world.spawn_empty().id();
        let previous = world.spawn_empty().id();
        world.insert_resource(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            headless: true,
            image_copiers: true,
            editor: false,
            ..default()
        });
        world.insert_resource(SamplerState {
            enabled: true,
            ..default()
        });
        world.init_resource::<CaptureProgress>();
        world.insert_resource(CaptureReadiness {
            blocker: Some(CaptureBlocker::Lighting),
            ..default()
        });
        let pipelines = CapturePipelineReadiness::default();
        world.insert_resource(pipelines.clone());
        for (resident, ready) in [(previous, true), (root, false)] {
            pipelines.set_resident_scene(Some(resident), ready);
            assert!(!may_wait(&mut world, root, true));
        }
        pipelines.set_resident_scene(Some(root), true);
        assert_eq!(
            may_wait(&mut world, root, true),
            cfg!(feature = "multi_threaded")
        );
        assert!(!may_wait(&mut world, root, false));
        world.resource_mut::<CaptureReadiness>().blocker = Some(CaptureBlocker::Motion);
        assert!(!may_wait(&mut world, root, true));
        world.resource_mut::<CaptureReadiness>().blocker = Some(CaptureBlocker::Lighting);
        world.resource_mut::<BevyZeroverseConfig>().editor = true;
        assert!(!may_wait(&mut world, root, true));
    }

    fn fixture(ready: bool) -> (App, Entity, Transform) {
        let mut app = App::new();
        app.add_plugins(bevy::transform::TransformPlugin);
        app.add_systems(PreUpdate, publish_probe);
        app.insert_resource(IndoorGenerationStatus {
            lighting_pending: true,
            ..default()
        });
        let parent = Transform::from_xyz(3., 1., -2.).with_rotation(Quat::from_rotation_y(0.7));
        let root = app.world_mut().spawn((ZeroverseScene, parent)).id();
        let local = Transform::from_xyz(0., 2., 1.).with_scale(Vec3::new(8., 4., 7.));
        app.insert_resource(PendingProbe {
            root,
            image: Handle::default(),
            transform: local,
            gpu: Some(if ready {
                gi::gpu::GiGpuReadiness::encoded_for_test()
            } else {
                default()
            }),
        });
        (app, root, parent.mul_transform(local))
    }

    fn volumes(app: &mut App) -> usize {
        app.world_mut()
            .query::<&bevy::light::IrradianceVolume>()
            .iter(app.world())
            .count()
    }

    #[test]
    fn even_a_prefetched_probe_waits_for_parent_propagation_and_publishes_once() {
        let (mut app, root, expected) = fixture(true);
        app.update();
        assert_eq!(volumes(&mut app), 0);
        assert!(app.world().resource::<IndoorGenerationStatus>().busy());
        app.update();
        assert_eq!(volumes(&mut app), 1);
        let world = app.world_mut();
        let (parent, transform) = world
            .query_filtered::<(&ChildOf, &GlobalTransform), With<bevy::light::IrradianceVolume>>()
            .single(world)
            .unwrap();
        assert_eq!(parent.parent(), root);
        assert!(transform
            .to_matrix()
            .abs_diff_eq(expected.to_matrix(), 1e-5));
        assert!(!app.world().contains_resource::<PendingProbe>());
        assert!(!app.world().resource::<IndoorGenerationStatus>().busy());
        app.update();
        assert_eq!(volumes(&mut app), 1);
    }

    #[test]
    fn cpu_volume_retains_the_camera_barrier_through_its_upload_update() {
        let (mut app, _, _) = fixture(false);
        app.world_mut().resource_mut::<PendingProbe>().gpu = None;
        app.update();
        assert_eq!(volumes(&mut app), 0);
        assert!(
            app.world()
                .resource::<IndoorGenerationStatus>()
                .lighting_pending
        );
        app.update();
        assert_eq!(volumes(&mut app), 1);
        assert!(
            !app.world()
                .resource::<IndoorGenerationStatus>()
                .lighting_pending
        );
    }

    #[test]
    fn an_unencoded_or_retired_probe_cannot_release_capture() {
        let (mut app, root, _) = fixture(false);
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(volumes(&mut app), 0);
        assert!(app.world().resource::<IndoorGenerationStatus>().busy());
        app.world_mut().despawn(root);
        app.update();
        assert_eq!(volumes(&mut app), 0);
        assert!(!app.world().contains_resource::<PendingProbe>());
        assert!(!app.world().resource::<IndoorGenerationStatus>().busy());
    }
}
