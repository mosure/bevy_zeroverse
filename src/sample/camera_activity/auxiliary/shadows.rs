//! A room can have dozens of point lights, each with six shadow views.
//! Bevy's render context normally finishes its encoder for every system on
//! every face. On direct draws the mesh output ranges are disjoint across
//! views. Record a small group of Bevy preprocess passes followed by the
//! corresponding Bevy shadow passes, keeping the driver's view order.
use super::*;
use bevy::{
    core_pipeline::schedule::Core3d,
    ecs::system::{BoxedSystem, IntoSystem, SystemParam},
    pbr::{
        early_gpu_preprocess, shared_shadow_pass, BinUnpackingBindGroups, MeshInputUniform,
        MeshUniform, PreprocessPipelines, Shadow, ShadowView, SkipGpuPreprocess,
        UniformAllocationBindGroups, ViewLightEntities, EARLY_SHADOW_PASS,
    },
    render::{
        batching::gpu_preprocessing::BatchedInstanceBuffers,
        occlusion_culling::OcclusionCulling,
        render_phase::ViewBinnedRenderPhases,
        view::{ExtractedView, NoIndirectDrawing},
    },
};

const VIEWS_PER_BATCH: usize = 8;

#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct DirectShadows;

#[derive(Resource, Default)]
struct Batch {
    enabled: bool,
    remaining: usize,
    pending: usize,
}

impl Batch {
    fn recorded(&mut self) -> bool {
        self.pending += 1;
        self.remaining -= 1;
        if self.remaining == 0 || self.pending == VIEWS_PER_BATCH {
            self.pending = 0;
            true
        } else {
            false
        }
    }
}

pub(super) fn install(render: &mut SubApp) {
    render
        .init_resource::<Batch>()
        .add_systems(ExtractSchedule, extract_policy)
        .add_systems(
            RenderGraph,
            (
                route.after(suspend).before(camera_driver),
                reset.after(camera_driver).before(restore),
            )
                .in_set(RenderGraphSystems::Render),
        )
        .add_systems(DirectShadows, record);
}

fn extract_policy(
    switch: Extract<Option<Res<crate::headless::BatchLocalShadows>>>,
    args: Extract<Res<crate::app::BevyZeroverseConfig>>,
    draw: Extract<Option<Res<crate::camera::CaptureDrawPolicy>>>,
    mut batch: ResMut<Batch>,
) {
    batch.enabled = switch.is_some()
        && args.scene_type == crate::scene::ZeroverseSceneType::ProceduralIndoor
        && draw.as_ref().is_some_and(|policy| !policy.indirect);
}

type Direct = (
    With<ShadowView>,
    With<ExtractedView>,
    With<NoIndirectDrawing>,
    Without<SkipGpuPreprocess>,
    Without<OcclusionCulling>,
    Without<ViewLightEntities>,
);

// A host can disable GPU mesh preprocessing or replace parts of Core3d.
// In particular the presence of shadow views alone doesn't imply that Bevy
// installed early_gpu_preprocess.
#[derive(SystemParam)]
struct Inputs<'w> {
    pipelines: Option<Res<'w, PreprocessPipelines>>,
    instances: Option<Res<'w, BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    phases: Option<Res<'w, ViewBinnedRenderPhases<Shadow>>>,
    bins: Option<Res<'w, BinUnpackingBindGroups>>,
    uniforms: Option<Res<'w, UniformAllocationBindGroups>>,
}

// Only the direct path in Bevy 0.20's binned batch preparation allocates
// each output index up front with data_buffer.add(). Indirect culling,
// late passes and view-dependent cascades retain the full Core3d schedule.
fn route(
    policy: Res<Policy>,
    mut batch: ResMut<Batch>,
    roots: Query<(), With<RootNonCameraView>>,
    mut lights: Query<(&LightEntity, &mut RootNonCameraView), Direct>,
    inputs: Inputs,
) {
    if !policy.enabled
        || !batch.enabled
        || roots.is_empty()
        || inputs.pipelines.is_none()
        || inputs.instances.is_none()
        || inputs.phases.is_none()
        || !inputs.bins.is_some_and(|b| b.is_empty())
        || !inputs.uniforms.is_some_and(|b| b.is_empty())
    {
        return;
    }
    let count = lights.iter().len();
    if count < 2
        || count != roots.iter().len()
        || lights.iter().any(|(light, root)| {
            root.0 != Core3d.intern()
                || !matches!(light, LightEntity::Spot { .. } | LightEntity::Point { .. })
        })
    {
        return;
    }
    batch.remaining = count;
    for (_, mut root) in &mut lights {
        root.0 = DirectShadows.intern();
    }
}

fn reset(batch: Res<Batch>, mut roots: Query<&mut RootNonCameraView>) {
    debug_assert_eq!((batch.pending, batch.remaining), (0, 0));
    for mut root in &mut roots {
        if root.0 == DirectShadows.intern() {
            root.0 = Core3d.intern();
        }
    }
}

struct Passes {
    prepare: BoxedSystem<(), ()>,
    draw: BoxedSystem<(), ()>,
}

impl FromWorld for Passes {
    fn from_world(world: &mut World) -> Self {
        let mut prepare = IntoSystem::into_system(early_gpu_preprocess);
        let mut draw = IntoSystem::into_system(shared_shadow_pass::<EARLY_SHADOW_PASS>);
        prepare.initialize(world);
        draw.initialize(world);
        Self {
            prepare: Box::new(prepare),
            draw: Box::new(draw),
        }
    }
}

// RenderContext is a deferred system buffer. Applying it moves the encoder
// into PendingCommandBuffers. No extra submit, GPU wait or HAL access.
fn record(world: &mut World, mut passes: Local<Passes>) -> Result {
    passes
        .prepare
        .run_without_applying_deferred((), world)
        .map_err(|e| e.to_string())?;
    passes
        .draw
        .run_without_applying_deferred((), world)
        .map_err(|e| e.to_string())?;
    let flush = world.resource_mut::<Batch>().recorded();
    if flush {
        passes.prepare.apply_deferred(world);
        passes.draw.apply_deferred(world);
    }
    let counts = &world.resource::<Counts>().0;
    counts.grouped_shadows.fetch_add(1, Ordering::Relaxed);
    if flush {
        counts.shadow_batches.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_group_flushes_before_the_first_camera_even_after_a_short_frame() {
        let mut batch = Batch::default();
        for count in [2, 5, 8, 9, 17, 128, 0, 3] {
            batch.remaining = count;
            for i in 1..=count {
                assert_eq!(batch.recorded(), i % VIEWS_PER_BATCH == 0 || i == count);
            }
            assert_eq!((batch.remaining, batch.pending), (0, 0));
        }
    }
}
