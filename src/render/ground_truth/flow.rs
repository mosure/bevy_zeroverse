//! Capture-time surface correspondence. History advances on capture stamps, never
//! renderer frames. One geometry pair is shared by all synchronized cameras.
use super::*;
use std::collections::HashMap;

pub(super) const SHADER: Handle<Shader> = uuid_handle!("9a1ba40c-5538-41dd-b989-853bed674d74");

mod geometry;
pub(super) use geometry::{FlowVertex, Snapshot};
use geometry::{RasterPair, Surfaces};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlowUniform {
    source_clip: [[f32; 4]; 4],
    target_clip: [[f32; 4]; 4],
    source_view_from_clip: [[f32; 4]; 4],
    target_view: [[f32; 4]; 4],
    source_limits: [f32; 4],
    target_limits: [f32; 4],
}

#[derive(Clone)]
pub(super) struct ViewSnapshot {
    pub(super) calibration: Option<bevy_zeroverse_capture::calibration::CameraCalibration>,
    clip: [[f32; 4]; 4],
    view_from_clip: [[f32; 4]; 4],
    pub(super) view: [[f32; 4]; 4],
    pub(super) limits: [f32; 4],
}

#[derive(Resource, Default)]
pub(super) struct FlowHistory {
    angular: super::angular::flow::History,
    source: Option<super::angular::flow::Source>,
    stamp: (u64, u64),
    snapshot: Option<Snapshot>,
    views: HashMap<AssetId<Image>, ViewSnapshot>,
    prepared: HashMap<AssetId<Image>, (Buffer, BindGroup)>,
    raster: Option<RasterPair>,
    batches: Vec<Batch>,
    /// Both endpoints of the retained pair are the current stationary scene.
    /// A moving -> stationary transition must build a new pair once.
    stationary_pair: bool,
    pair_kinds: [bool; 2],
}

#[derive(Resource, Default)]
pub(super) struct FlowPipeline(Option<Pipeline>);

struct Pipeline {
    layout: BindGroupLayout,
    pipelines: [CachedRenderPipelineId; 3],
}

impl Pipeline {
    fn new(cache: &PipelineCache) -> Self {
        let descriptor = BindGroupLayoutDescriptor::new(
            "forward_flow_camera",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::VERTEX_FRAGMENT,
                (
                    uniform_buffer_sized(
                        false,
                        NonZeroU64::new(std::mem::size_of::<FlowUniform>() as u64),
                    ),
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    storage_buffer_read_only_sized(false, None),
                ),
            ),
        );
        let pipelines = [None, Some(Face::Back), Some(Face::Front)].map(|cull_mode| {
            cache.queue_render_pipeline(RenderPipelineDescriptor {
                label: Some("forward_flow_float32".into()),
                layout: vec![descriptor.clone()],
                vertex: VertexState {
                    shader: SHADER,
                    entry_point: Some("vertex".into()),
                    buffers: vec![VertexBufferLayout {
                        array_stride: std::mem::size_of::<FlowVertex>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: vec![
                            VertexAttribute {
                                format: VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            VertexAttribute {
                                format: VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                            VertexAttribute {
                                format: VertexFormat::Uint32,
                                offset: 24,
                                shader_location: 2,
                            },
                        ],
                    }],
                    ..default()
                },
                fragment: Some(FragmentState {
                    shader: SHADER,
                    entry_point: Some("fragment".into()),
                    targets: vec![Some(ColorTargetState {
                        format: TextureFormat::Rgba32Float,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    ..default()
                }),
                primitive: PrimitiveState {
                    cull_mode,
                    ..default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::GreaterEqual),
                    stencil: default(),
                    bias: default(),
                }),
                ..default()
            })
        });
        Self {
            layout: cache.get_bind_group_layout(&descriptor),
            pipelines,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    cameras: Query<(&GroundTruthCamera, Option<&ExtractedView>)>,
    geometry: Res<ExtractedGeometry>,
    angular_state: Res<super::angular::State>,
    images: Res<RenderAssets<GpuImage>>,
    mut pipeline: ResMut<FlowPipeline>,
    cache: Res<PipelineCache>,
    mut history: ResMut<FlowHistory>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    diagnostics: Res<GroundTruthDiagnostics>,
) {
    let cameras: Vec<_> = cameras
        .iter()
        .filter(|(c, _)| c.flow.is_some() && !c.empty_flow)
        .collect();
    let Some((first, _)) = cameras.first() else {
        if history.snapshot.is_some() {
            let mut angular = std::mem::take(&mut history.angular);
            angular.reset();
            *history = FlowHistory {
                angular,
                ..default()
            };
        }
        return;
    };
    let stamp = (first.flow_sequence, first.frame_id);
    if stamp.1 == 0
        || stamp == history.stamp
        || geometry.failure.is_some()
        || cameras
            .iter()
            .all(|(camera, _)| camera.rendered_frame() == Some(camera.frame_id))
    {
        return;
    }
    if cameras
        .iter()
        .any(|(c, _)| (c.flow_sequence, c.frame_id) != stamp)
    {
        for (c, _) in &cameras {
            *c.status.failure.lock().unwrap() =
                Some("flow cameras must use synchronized capture stamps".into());
        }
        return;
    }
    // Don't advance the stamp before both inputs and destinations are
    // resident. A deferred upload must be able to retry the same pair.
    if cameras.iter().any(|(c, _)| {
        images.get(&c.world_depth).is_none()
            || c.flow
                .as_ref()
                .is_none_or(|output| images.get(output).is_none())
    }) {
        return;
    }
    // Headless readback disables cameras between requests. Bevy removes their
    // ExtractedView while retaining GroundTruthCamera: that is an idle interval,
    // not the end of a sequence. Wait for every synchronized view to return.
    let Some(cameras) = cameras
        .into_iter()
        .map(|(camera, view)| view.map(|view| (camera, view)))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    // Compile and upload only the projection paths requested by the consumer.
    let has_raster = cameras.iter().any(|(c, _)| !c.is_angular());
    let pipeline = has_raster.then(|| pipeline.0.get_or_insert_with(|| Pipeline::new(&cache)));
    if stamp.0 != history.stamp.0 {
        let mut angular = std::mem::take(&mut history.angular);
        angular.reset();
        *history = FlowHistory {
            angular,
            ..default()
        };
    }
    let has_angular = cameras.iter().any(|(c, _)| c.is_angular());
    let tree = if has_angular {
        let Some(tree) = super::angular::flow::Source::current(&angular_state, &geometry) else {
            return;
        };
        Some(tree)
    } else {
        None
    };
    let unchanged = history
        .snapshot
        .as_ref()
        .is_some_and(|snapshot| snapshot.matches(&geometry));
    let current = (!unchanged).then(|| Snapshot::new(&geometry));
    let pair_kinds = [has_raster, has_angular];
    let reuse = unchanged && history.stationary_pair && history.pair_kinds == pair_kinds;
    if !reuse {
        history.angular.set_pair(None);
        history.raster = None;
        history.batches.clear();
        if let Some(previous) = &history.snapshot {
            if !previous.indices.is_empty() {
                let stationary = unchanged && previous.fully_tracked();
                let pair = if !stationary {
                    previous.correspondence(current.as_ref().unwrap_or(previous))
                } else if has_raster {
                    previous.pair_with_self(true)
                } else {
                    Surfaces::default()
                };
                let raster = if has_raster {
                    match RasterPair::upload(&pair, &previous.indices, &device, &queue) {
                        Ok(pair) => Some(pair),
                        Err(message) => {
                            for (camera, _) in &cameras {
                                camera.fail(message.clone());
                            }
                            return;
                        }
                    }
                } else {
                    None
                };
                let shared = if unchanged {
                    tree.as_ref()
                } else {
                    history.source.as_ref()
                };
                let shared_tree = has_angular && shared.is_some();
                let angular_pair = if has_angular {
                    match super::angular::flow::pair(
                        shared.cloned(),
                        previous,
                        &pair.into_world(!shared_tree, !stationary),
                        stationary,
                        &device,
                        &queue,
                    ) {
                        Ok(tree) => Some(tree),
                        Err(message) => {
                            for (camera, _) in &cameras {
                                camera.fail(message.clone());
                            }
                            return;
                        }
                    }
                } else {
                    None
                };
                history.batches = previous.batches.clone();
                history.angular.set_pair(angular_pair);
                history.raster = raster;
                let mut stats = diagnostics.0.lock().unwrap();
                if has_angular {
                    stats.angular_flow_tree_reuses += u64::from(shared_tree);
                    stats.angular_flow_tree_builds += u64::from(!shared_tree);
                }
                if has_raster || !stationary {
                    stats.flow_pair_uploads += 1;
                } else {
                    stats.flow_pair_reuses += 1;
                }
                if let Some(raster) = &history.raster {
                    stats.flow_uploaded_bytes += raster.bytes;
                }
            }
        }
    } else {
        diagnostics.0.lock().unwrap().flow_pair_reuses += 1;
    }
    history.source = tree;
    history.stationary_pair = unchanged;
    history.pair_kinds = pair_kinds;
    history.angular.clear_views();
    let mut views = HashMap::new();
    let mut prepared = HashMap::new();
    for (camera, view) in cameras {
        let target = images.get(&camera.world_depth).unwrap();
        let camera_data = CameraUniform::new(view, camera, target.texture_descriptor.size);
        let current_view = ViewSnapshot {
            calibration: camera.calibration.clone(),
            clip: camera_data.clip_from_world,
            view_from_clip: camera_data.view_from_clip,
            view: camera_data.view_from_world,
            limits: [
                camera.near,
                camera.far,
                camera_data.viewport[2],
                camera_data.viewport[3],
            ],
        };
        let id = camera.flow.as_ref().unwrap().id();
        if camera
            .calibration
            .as_ref()
            .is_some_and(|l| l.fisheye.is_some())
        {
            let history = &mut *history;
            history.angular.prepare(
                camera,
                history.views.get(&id),
                &current_view,
                &history.batches,
                &images,
                &device,
                &queue,
                &cache,
            );
        } else if let (Some(source), Some(raster)) = (history.views.get(&id), &history.raster) {
            let uniform = FlowUniform {
                source_clip: source.clip,
                target_clip: current_view.clip,
                source_view_from_clip: source.view_from_clip,
                target_view: current_view.view,
                source_limits: source.limits,
                target_limits: current_view.limits,
            };
            let buffer = super::super::upload_buffer(
                &device,
                &queue,
                &BufferInitDescriptor {
                    label: Some("forward_flow_camera"),
                    contents: bytemuck::bytes_of(&uniform),
                    usage: BufferUsages::UNIFORM,
                },
            );
            let bindings = device.create_bind_group(
                "forward_flow_camera",
                &pipeline.as_ref().unwrap().layout,
                &BindGroupEntries::sequential((
                    buffer.as_entire_binding(),
                    &target.texture_view,
                    raster.transforms.as_entire_binding(),
                )),
            );
            prepared.insert(id, (buffer, bindings));
        }
        views.insert(id, current_view);
    }
    history.views = views;
    history.prepared = prepared;
    if let Some(current) = current {
        history.snapshot = Some(current);
    } else if let Some(previous) = &mut history.snapshot {
        previous.generation = geometry.generation;
    }
    history.stamp = stamp;
}

#[cfg(test)]
#[path = "flow/tests.rs"]
mod tests;

/// Called after the target geometric pass, before its readback completion stamp.
pub(super) fn render(
    world: &World,
    context: &mut RenderContext,
    camera: &GroundTruthCamera,
    depth: &TextureView,
) -> bool {
    let history = world.resource::<FlowHistory>();
    if history.stamp != (camera.flow_sequence, camera.frame_id) {
        return false;
    }
    if camera
        .calibration
        .as_ref()
        .is_some_and(|l| l.fisheye.is_some())
    {
        return history.angular.render(world, context, camera);
    }
    let output = camera.flow.as_ref().unwrap();
    let images = world.resource::<RenderAssets<GpuImage>>();
    let Some(target) = images.get(output) else {
        return false;
    };
    let Some(pipeline) = world.resource::<FlowPipeline>().0.as_ref() else {
        return false;
    };
    let cache = world.resource::<PipelineCache>();
    for id in &pipeline.pipelines {
        if let CachedPipelineState::Err(error) = cache.get_render_pipeline_state(*id) {
            *camera.status.failure.lock().unwrap() =
                Some(format!("flow shader pipeline failed: {error}"));
            return false;
        }
    }
    let Some(pipelines) = pipeline
        .pipelines
        .iter()
        .map(|id| cache.get_render_pipeline(*id))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let mut pass = context
        .command_encoder()
        .begin_render_pass(&RenderPassDescriptor {
            label: Some("forward_flow_source_raster"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &target.texture_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    if let (Some(raster), Some((_, bindings))) =
        (&history.raster, history.prepared.get(&output.id()))
    {
        pass.set_vertex_buffer(0, *raster.vertices.slice(..));
        pass.set_index_buffer(*raster.indices.slice(..), IndexFormat::Uint32);
        pass.set_bind_group(0, bindings, &[]);
        for batch in &history.batches {
            if camera.layers.intersects(&batch.layers) {
                pass.set_pipeline(pipelines[batch.cull]);
                pass.draw_indexed(batch.indices.clone(), 0, 0..1);
            }
        }
    }
    true
}
