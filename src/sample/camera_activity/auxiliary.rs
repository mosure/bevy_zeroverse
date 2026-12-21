//! Bevy retains point/spot shadow views independently of capture cameras.
//! Their Core3d schedules still dispatch preprocessing during preparation and
//! readback-only updates and the kiosk's 2D handoff. Temporarily unhook those
//! roots when there is no 3D camera to shade. Restore them after the driver,
//! without touching textures, visibility, or the next capture's shadows.
use bevy::{
    core_pipeline::schedule::{camera_driver, Core2d, RootNonCameraView},
    diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath, DiagnosticsStore},
    ecs::schedule::{InternedScheduleLabel, ScheduleLabel},
    pbr::LightEntity,
    prelude::*,
    render::{
        camera::{ExtractedCamera, SortedCamera, SortedCameras},
        renderer::{RenderGraph, RenderGraphSystems},
        Extract, ExtractSchedule, RenderApp,
    },
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[cfg(not(target_arch = "wasm32"))]
mod shadows;

#[derive(Resource, Default)]
struct Policy {
    enabled: bool,
    compositor: Option<InternedScheduleLabel>,
}

#[derive(Resource, Default)]
struct Suspended(Vec<(Entity, RootNonCameraView)>, Option<SortedCameras>);

#[derive(Resource, Clone, Default)]
struct Counts(Arc<Work>);

#[derive(Default)]
struct Work {
    camera_frames: AtomicU64,
    camera_views: AtomicU64,
    lens: AtomicU64,
    rgb: AtomicU64,
    skipped: AtomicU64,
    unready: AtomicU64,
    grouped_shadows: AtomicU64,
    shadow_batches: AtomicU64,
}

/// Cumulative work encoded for a capture app or kiosk. These are CPU-side
/// scheduling counts. They add no device waits or timestamp queries.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct CaptureRenderWork {
    pub camera_frames: u64,
    /// Includes all physical faces of each drawn fisheye.
    pub physical_views: u64,
    pub lens_resolves: u64,
    /// Final RGB box, sensor or focus resolves. Direct copies have no resolve.
    pub rgb_resolves: u64,
}

impl CaptureRenderWork {
    pub fn snapshot(world: &World) -> Self {
        let Some(Counts(c)) = world.get_resource::<Counts>() else {
            return Self::default();
        };
        Self {
            camera_frames: c.camera_frames.load(Ordering::Relaxed),
            physical_views: c.camera_views.load(Ordering::Relaxed),
            lens_resolves: c.lens.load(Ordering::Relaxed),
            rgb_resolves: c.rgb.load(Ordering::Relaxed),
        }
    }

    pub fn since(self, earlier: Self) -> Self {
        Self {
            camera_frames: self.camera_frames.saturating_sub(earlier.camera_frames),
            physical_views: self.physical_views.saturating_sub(earlier.physical_views),
            lens_resolves: self.lens_resolves.saturating_sub(earlier.lens_resolves),
            rgb_resolves: self.rgb_resolves.saturating_sub(earlier.rgb_resolves),
        }
    }
}

pub(crate) fn record_resolve(world: &World, lens: bool) {
    if let Some(Counts(c)) = world.get_resource::<Counts>() {
        let counter = if lens { &c.lens } else { &c.rgb };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn install(app: &mut App) {
    if !app
        .world()
        .get_resource::<crate::app::BevyZeroverseConfig>()
        .is_some_and(|args| args.headless && !args.editor && args.image_copiers)
    {
        return;
    }
    install_graph(app, false);
}

#[cfg(feature = "viewer")]
pub(crate) fn install_kiosk(app: &mut App) {
    install_graph(app, true);
}

fn install_graph(app: &mut App, kiosk: bool) {
    let counts = Counts::default();
    app.insert_resource(counts.clone());
    app.init_resource::<DiagnosticsStore>();
    app.add_systems(Last, publish);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.insert_resource(counts);
        render.init_resource::<Suspended>();
        render.insert_resource(Policy {
            enabled: kiosk,
            compositor: kiosk.then(|| Core2d.intern()),
        });
        if !kiosk {
            render.add_systems(ExtractSchedule, extract);
            #[cfg(not(target_arch = "wasm32"))]
            shadows::install(render);
        }
        render.add_systems(
            RenderGraph,
            suspend
                .after(super::CaptureRenderReadiness)
                .after(crate::scene::capture_ready::render::begin)
                .before(camera_driver)
                .in_set(RenderGraphSystems::Render),
        );
        render.add_systems(
            RenderGraph,
            restore
                .after(camera_driver)
                .in_set(RenderGraphSystems::Render),
        );
    }
}

fn extract(args: Extract<Res<crate::app::BevyZeroverseConfig>>, mut policy: ResMut<Policy>) {
    policy.enabled = args.headless && !args.editor && args.image_copiers;
}

fn suspend(world: &mut World) {
    let unready = super::defer_camera_render(world);
    suspend_views(world, unready);
}

fn suspend_views(world: &mut World, unready: bool) {
    let policy = world.resource::<Policy>();
    if !policy.enabled {
        return;
    }
    let compositor = policy.compositor;
    let camera_count = world
        .query_filtered::<(), With<ExtractedCamera>>()
        .iter(world)
        .count();
    let defer = unready && camera_count != 0 && world.contains_resource::<SortedCameras>();
    if camera_count != 0 && !defer {
        let counts = &world.resource::<Counts>().0;
        counts.camera_frames.fetch_add(1, Ordering::Relaxed);
        counts
            .camera_views
            .fetch_add(camera_count as u64, Ordering::Relaxed);
        // The first grid frame samples an already rendered rig. It still
        // needs to present the 2D image, but rerunning every light schedule
        // here would shade no pixels. Preserve custom and mixed 3D views.
        if compositor.is_none_or(|grid| {
            world
                .query::<&ExtractedCamera>()
                .iter(world)
                .any(|camera| camera.schedule != grid)
        }) {
            return;
        }
    }
    world.resource_scope(|world, mut suspended: Mut<Suspended>| {
        debug_assert!(suspended.0.is_empty());
        debug_assert!(suspended.1.is_none());
        if defer {
            // Keep prepared views intact and withhold just the optical work.
            // Studio needs its 2D camera to redraw controls over the last
            // completed room even when no 3D view can be submitted.
            let cameras = std::mem::take(&mut *world.resource_mut::<SortedCameras>());
            if let Some(grid) = compositor {
                world.resource_scope(|world, mut scheduled: Mut<SortedCameras>| {
                    scheduled.0.extend(
                        cameras
                            .0
                            .iter()
                            .filter(|c| {
                                world
                                    .get::<ExtractedCamera>(c.entity)
                                    .is_some_and(|camera| camera.schedule == grid)
                            })
                            .map(|c| SortedCamera {
                                entity: c.entity,
                                order: c.order,
                                target: c.target.clone(),
                                output_mode: c.output_mode,
                            }),
                    );
                    if !scheduled.0.is_empty() {
                        let counts = &world.resource::<Counts>().0;
                        counts.camera_frames.fetch_add(1, Ordering::Relaxed);
                        counts
                            .camera_views
                            .fetch_add(scheduled.0.len() as u64, Ordering::Relaxed);
                    }
                });
            }
            suspended.1 = Some(cameras);
            world
                .resource::<Counts>()
                .0
                .unready
                .fetch_add(1, Ordering::Relaxed);
        }
        suspended.0.extend(
            world
                .query_filtered::<(Entity, &RootNonCameraView), With<LightEntity>>()
                .iter(world)
                .map(|(entity, root)| (entity, *root)),
        );
        for (entity, _) in &suspended.0 {
            world.entity_mut(*entity).remove::<RootNonCameraView>();
        }
        world
            .resource::<Counts>()
            .0
            .skipped
            .fetch_add(suspended.0.len() as u64, Ordering::Relaxed);
    });
}

fn restore(world: &mut World) {
    world.resource_scope(|world, mut suspended: Mut<Suspended>| {
        if let Some(cameras) = suspended.1.take() {
            world.insert_resource(cameras);
        }
        for (entity, root) in suspended.0.drain(..) {
            if let Ok(mut entity) = world.get_entity_mut(entity) {
                entity.insert(root);
            }
        }
    });
}

fn publish(counts: Res<Counts>, mut store: ResMut<DiagnosticsStore>) {
    for (name, value) in [
        ("capture/work/camera_driver_frames", &counts.0.camera_frames),
        (
            "capture/work/unready_camera_frames_skipped",
            &counts.0.unready,
        ),
        (
            "capture/work/camera_views_scheduled",
            &counts.0.camera_views,
        ),
        (
            "capture/work/idle_auxiliary_views_skipped",
            &counts.0.skipped,
        ),
        (
            "capture/work/grouped_shadow_views",
            &counts.0.grouped_shadows,
        ),
        ("capture/work/shadow_batches", &counts.0.shadow_batches),
    ] {
        let path = DiagnosticPath::const_new(name);
        if store.get(&path).is_none() {
            store.add(Diagnostic::new(path.clone()));
        }
        store
            .get_mut(&path)
            .unwrap()
            .add_measurement(DiagnosticMeasurement {
                time: bevy::platform::time::Instant::now(),
                value: value.load(Ordering::Relaxed) as f64,
            });
    }
}

#[cfg(test)]
mod tests;
