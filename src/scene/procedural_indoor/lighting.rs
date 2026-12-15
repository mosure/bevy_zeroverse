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
    scene: gi::BakeScene,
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
    pub task: Task<gi::ProbeData>,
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
    let Some(data) = wait::poll_current(policy, &mut job.task) else {
        return;
    };
    commands.spawn((
        Name::new("indoor_diffuse_irradiance"),
        bevy::light::IrradianceVolume {
            voxels: images.add(data.image()),
            intensity: 1.0,
            ..default()
        },
        data.transform(),
        ChildOf(job.root),
    ));
    commands.insert_resource(data.statistics);
    commands.remove_resource::<PendingLighting>();
    if let Some(mut environment) = environment {
        environment.has_gi = true;
    }
    generation.lighting_pending = false;
}

/// Publish the probe only after its GPU bake has been encoded and the room root
/// has passed transform propagation. Capture keeps waiting for this publication.
#[derive(Resource)]
pub(super) struct PendingGpuLighting {
    pub root: Entity,
    pub image: Handle<Image>,
    pub transform: Transform,
    pub readiness: gi::gpu::GiGpuReadiness,
}

pub(super) fn finish_gpu(
    mut commands: Commands,
    pending: Option<Res<PendingGpuLighting>>,
    roots: Query<(), With<crate::scene::ZeroverseScene>>,
    mut generation: ResMut<IndoorGenerationStatus>,
) {
    let Some(pending) = pending else {
        return;
    };
    if !roots.contains(pending.root) {
        commands.remove_resource::<PendingGpuLighting>();
        generation.lighting_pending = false;
        return;
    }
    if pending.is_added() || !pending.readiness.ready() {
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
    commands.remove_resource::<PendingGpuLighting>();
    generation.lighting_pending = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ZeroverseScene;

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
        app.add_systems(PreUpdate, finish_gpu);
        app.insert_resource(IndoorGenerationStatus {
            lighting_pending: true,
            ..default()
        });
        let parent = Transform::from_xyz(3., 1., -2.).with_rotation(Quat::from_rotation_y(0.7));
        let root = app.world_mut().spawn((ZeroverseScene, parent)).id();
        let local = Transform::from_xyz(0., 2., 1.).with_scale(Vec3::new(8., 4., 7.));
        app.insert_resource(PendingGpuLighting {
            root,
            image: Handle::default(),
            transform: local,
            readiness: if ready {
                gi::gpu::GiGpuReadiness::encoded_for_test()
            } else {
                default()
            },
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
        assert!(!app.world().contains_resource::<PendingGpuLighting>());
        assert!(!app.world().resource::<IndoorGenerationStatus>().busy());
        app.update();
        assert_eq!(volumes(&mut app), 1);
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
        assert!(!app.world().contains_resource::<PendingGpuLighting>());
        assert!(!app.world().resource::<IndoorGenerationStatus>().busy());
    }
}
