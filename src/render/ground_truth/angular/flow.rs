use super::super::flow::{FlowVertex, Snapshot, ViewSnapshot};
use super::*;
use std::collections::HashMap;
const SHADER: Handle<Shader> = uuid_handle!("aa3316ee-d940-4fbd-b138-8854a4818e4f");
const SPLIT_SHADER: Handle<Shader> = uuid_handle!("806d48d7-d9c1-457f-a041-2b20b2ea899a");
#[derive(Default)]
pub(in crate::render::ground_truth) struct History {
    pair: Option<Pair>,
    pipelines: [Option<(CachedComputePipelineId, BindGroupLayout)>; 2],
    prepared: HashMap<AssetId<Image>, BindGroup>,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    source_world: [[f32; 4]; 4],
    target_view: [[f32; 4]; 4],
    source_lens: [[f32; 4]; 4],
    target_lens: [[f32; 4]; 4],
    limits: [f32; 4],
    counts: [u32; 4],
}
pub(super) fn install(app: &mut App) {
    load_internal_asset!(app, SHADER, "flow.wgsl", |source: &str, path| {
        Shader::from_wgsl(bvh::shader(source, false), path)
    });
    load_internal_asset!(app, SPLIT_SHADER, "flow.wgsl", |source: &str, path| {
        Shader::from_wgsl(bvh::shader(source, true), path)
    });
}
/// Only immutable traversal data crosses an exposure boundary. Shading
/// normals (in split layouts) and camera bindings stay with their own pass.
#[derive(Clone)]
pub(in crate::render::ground_truth) struct Source {
    surfaces: Buffer,
    nodes: Buffer,
    node_count: u32,
    split: bool,
}

impl Source {
    fn new(tree: &bvh::TreeBuffers) -> Self {
        Self {
            surfaces: tree.surfaces.clone(),
            nodes: tree.nodes.clone(),
            node_count: tree.node_count,
            split: tree.attributes.is_some(),
        }
    }

    pub(in crate::render::ground_truth) fn current(
        state: &State,
        geometry: &ExtractedGeometry,
    ) -> Option<Self> {
        if !matches_stamp(
            &state.stamp,
            geometry,
            bytemuck::cast_slice(&geometry.instances),
        ) {
            return None;
        }
        state.tree.as_ref().map(Self::new)
    }
}

pub(in crate::render::ground_truth) struct Pair {
    source: Source,
    targets: Option<Buffer>,
}

// Source triangle IDs survive BVH partitioning. Store only the next positions
// and their validity in original index order, with no second BVH traversal plan.
fn target_positions(indices: &[u32], vertices: &[FlowVertex]) -> Vec<[[f32; 4]; 3]> {
    indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|indices| {
            indices.map(|i| {
                let v = &vertices[i as usize];
                [v.target[0], v.target[1], v.target[2], v.valid()]
            })
        })
        .collect()
}

pub(in crate::render::ground_truth) fn pair(
    source: Option<Source>,
    previous: &Snapshot,
    vertices: &[FlowVertex],
    stationary: bool,
    device: &RenderDevice,
    queue: &RenderQueue,
) -> Result<Pair, String> {
    let source = match source {
        Some(tree) => tree,
        None => build_source(previous, vertices, device, queue)?,
    };
    let targets = (!stationary).then(|| {
        let positions = target_positions(&previous.indices, vertices);
        super::super::super::upload_buffer(
            device,
            queue,
            &BufferInitDescriptor {
                label: Some("angular_flow_target_positions"),
                contents: bytemuck::cast_slice(&positions),
                usage: BufferUsages::STORAGE,
            },
        )
    });
    Ok(Pair { source, targets })
}

// A custom consumer can introduce the first angular camera mid-sequence.
// Only then can a moving source lack a tree from the previous exposure.
fn build_source(
    previous: &Snapshot,
    vertices: &[FlowVertex],
    device: &RenderDevice,
    queue: &RenderQueue,
) -> Result<Source, String> {
    let mut tris = Vec::with_capacity(previous.indices.len() / 3);
    for (batch_id, batch) in previous.batches.iter().enumerate() {
        for (j, indices) in previous.indices
            [batch.indices.start as usize..batch.indices.end as usize]
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            let v: [_; 3] = std::array::from_fn(|i| &vertices[indices[i] as usize]);
            tris.push(bvh::Triangle {
                p: v.map(|v| [v.source[0], v.source[1], v.source[2], 0.]),
                n: [[0.; 4]; 3],
                info: [
                    0,
                    batch.cull as u32,
                    batch_id as u32,
                    batch.indices.start / 3 + j as u32,
                ],
            });
        }
    }
    Ok(Source::new(
        &bvh::PackedTree::build(tris, &device.limits())?.upload(device, queue),
    ))
}
impl History {
    fn layout_index(&self) -> usize {
        usize::from(self.pair.as_ref().is_some_and(|p| p.source.split))
    }

    pub(in crate::render::ground_truth) fn reset(&mut self) {
        self.pair = None;
        self.prepared.clear();
    }
    pub(in crate::render::ground_truth) fn set_pair(&mut self, pair: Option<Pair>) {
        self.pair = pair;
    }
    pub(in crate::render::ground_truth) fn clear_views(&mut self) {
        self.prepared.clear();
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::render::ground_truth) fn prepare(
        &mut self,
        camera: &GroundTruthCamera,
        source: Option<&ViewSnapshot>,
        target: &ViewSnapshot,
        batches: &[Batch],
        images: &RenderAssets<GpuImage>,
        device: &RenderDevice,
        queue: &RenderQueue,
        cache: &PipelineCache,
    ) {
        let Some(lens) = &camera.calibration else {
            return;
        };
        if lens.fisheye.is_none() {
            return;
        }
        let (Some(depth), Some(output)) = (
            images.get(&camera.world_depth),
            camera.flow.as_ref().and_then(|h| images.get(h)),
        ) else {
            return;
        };
        // No source exposure yet. The standard target supports a clear
        // without compiling, binding or running a per-pixel trace shader.
        if self.pair.is_none()
            && output
                .texture
                .usage()
                .contains(TextureUsages::RENDER_ATTACHMENT)
        {
            return;
        }
        let slot = self.layout_index();
        if self.pipelines[slot].is_none() {
            let layout = BindGroupLayoutDescriptor::new(
                "angular_flow",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::COMPUTE,
                    (
                        (
                            0,
                            uniform_buffer_sized(
                                false,
                                NonZeroU64::new(std::mem::size_of::<Uniform>() as u64),
                            ),
                        ),
                        (1, storage_buffer_read_only_sized(false, None)),
                        (2, storage_buffer_read_only_sized(false, None)),
                        (3, storage_buffer_read_only_sized(false, None)),
                        (
                            4,
                            texture_2d(TextureSampleType::Float { filterable: false }),
                        ),
                        (
                            5,
                            texture_storage_2d(
                                TextureFormat::Rgba32Float,
                                StorageTextureAccess::WriteOnly,
                            ),
                        ),
                        // Binding 6 belongs to split shading normals, unused by flow.
                        (7, storage_buffer_read_only_sized(false, None)),
                    ),
                ),
            );
            let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some("fisheye_temporal_flow".into()),
                layout: vec![layout.clone()],
                shader: if slot == 0 { SHADER } else { SPLIT_SHADER },
                entry_point: Some("main".into()),
                ..default()
            });
            self.pipelines[slot] = Some((id, cache.get_bind_group_layout(&layout)));
        }
        let source = source.unwrap_or(target);
        let source_lens = source.calibration.as_ref().unwrap_or(lens);
        let uniform = Uniform {
            source_world: Mat4::from_cols_array_2d(&source.view)
                .inverse()
                .to_cols_array_2d(),
            target_view: target.view,
            source_lens: source_lens.shader_parameters(),
            target_lens: lens.shader_parameters(),
            limits: [
                source.limits[0],
                source.limits[1],
                target.limits[0],
                target.limits[1],
            ],
            counts: [
                self.pair.as_ref().map_or(0, |p| p.source.node_count),
                u32::from(self.pair.as_ref().is_some_and(|p| p.targets.is_some())),
                0,
                0,
            ],
        };
        let buffer = super::super::super::upload_buffer(
            device,
            queue,
            &BufferInitDescriptor {
                label: Some("angular_flow_camera"),
                contents: bytemuck::bytes_of(&uniform),
                usage: BufferUsages::UNIFORM,
            },
        );
        let dummy;
        let (surfaces, nodes, targets) = if let Some(pair) = &self.pair {
            let tree = &pair.source;
            (
                &tree.surfaces,
                &tree.nodes,
                pair.targets.as_ref().unwrap_or(&tree.surfaces),
            )
        } else {
            // Custom storage-only targets cannot use a render-pass clear.
            dummy = device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("angular_flow_empty"),
                contents: &[0; 112],
                usage: BufferUsages::STORAGE,
            });
            (&dummy, &dummy, &dummy)
        };
        let layers: Vec<_> = batches
            .iter()
            .map(|b| u32::from(camera.layers.intersects(&b.layers)))
            .chain(std::iter::once(0))
            .collect();
        let layers = super::super::super::upload_buffer(
            device,
            queue,
            &BufferInitDescriptor {
                label: Some("angular_flow_layers"),
                contents: bytemuck::cast_slice(&layers),
                usage: BufferUsages::STORAGE,
            },
        );
        let group = device.create_bind_group(
            "angular_flow",
            &self.pipelines[slot].as_ref().unwrap().1,
            &BindGroupEntries::with_indices((
                (0, buffer.as_entire_binding()),
                (1, surfaces.as_entire_binding()),
                (2, nodes.as_entire_binding()),
                (3, layers.as_entire_binding()),
                (4, &depth.texture_view),
                (5, &output.texture_view),
                (7, targets.as_entire_binding()),
            )),
        );
        self.prepared
            .insert(camera.flow.as_ref().unwrap().id(), group);
    }
    pub(in crate::render::ground_truth) fn render(
        &self,
        world: &World,
        context: &mut RenderContext,
        camera: &GroundTruthCamera,
    ) -> bool {
        if self.pair.is_none() {
            let Some(image) = camera
                .flow
                .as_ref()
                .and_then(|output| world.resource::<RenderAssets<GpuImage>>().get(output))
            else {
                return false;
            };
            if image
                .texture
                .usage()
                .contains(TextureUsages::RENDER_ATTACHMENT)
            {
                clear_plane(context, &image.texture_view);
                return true;
            }
        }
        let (Some((id, _)), Some(output), Some(calibration)) = (
            &self.pipelines[self.layout_index()],
            &camera.flow,
            &camera.calibration,
        ) else {
            return false;
        };
        let cache = world.resource::<PipelineCache>();
        if let CachedPipelineState::Err(error) = cache.get_compute_pipeline_state(*id) {
            camera.fail(format!("fisheye flow pipeline: {error}"));
        }
        let Some(pipeline) = cache.get_compute_pipeline(*id) else {
            return false;
        };
        let Some(group) = self.prepared.get(&output.id()) else {
            return false;
        };
        let mut pass = context
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("fisheye_forward_flow"),
                ..default()
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(
            calibration.image_size[0].div_ceil(8),
            calibration.image_size[1].div_ceil(8),
            1,
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_source_layouts_use_only_four_read_only_storage_bindings() {
        use wgpu::naga::{
            self,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        for split in [false, true] {
            let source = bvh::shader(include_str!("flow.wgsl"), split);
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap();
            let entry = info.get_entry_point(0);
            let mut buffers: Vec<_> = module
                .global_variables
                .iter()
                .filter(|(id, v)| {
                    !entry[*id].is_empty() && matches!(v.space, naga::AddressSpace::Storage { .. })
                })
                .map(|(_, v)| v.binding.as_ref().unwrap().binding)
                .collect();
            buffers.sort_unstable();
            assert_eq!(buffers, [1, 2, 3, 7]);
        }
    }

    #[test]
    fn moving_targets_follow_original_triangle_indices_including_missing_entities() {
        let vertices: Vec<_> = (0..6)
            .map(|i| FlowVertex {
                source: [i as f32, 1., 2.],
                target: [i as f32 + 0.5, -0., 0.25],
                instance: if i == 1 { 1 << 31 } else { 0 },
            })
            .collect();
        let indices = [5, 4, 1, 0, 3, 2, 4, 2, 1];
        let records = target_positions(&indices, &vertices);
        for source_id in [2, 0, 1] {
            for corner in 0..3 {
                let v = vertices[indices[3 * source_id + corner] as usize];
                let packed = records[source_id][corner];
                assert_eq!(&packed[..3], &v.target);
                assert_eq!(packed[1].to_bits(), (-0.0_f32).to_bits());
                assert_eq!(packed[3], f32::from(indices[3 * source_id + corner] != 1));
            }
        }
    }
}
