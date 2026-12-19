//! Keep positions local until the pinhole vertex stage. CPU and GPU
//! matrix products can round to different sides of a raster coverage edge.
use super::*;

const UNMATCHED: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(in crate::render::ground_truth) struct FlowVertex {
    pub(in crate::render::ground_truth) source: [f32; 3],
    pub(in crate::render::ground_truth) target: [f32; 3],
    // The high bit marks unmatched spans. Even the maximum storage binding
    // fits far fewer than 2^31 instances. The vertex stays at 28 bytes.
    pub(in crate::render::ground_truth) instance: u32,
}

impl FlowVertex {
    pub(in crate::render::ground_truth) fn valid(self) -> f32 {
        f32::from(self.instance & UNMATCHED == 0)
    }
}

type Matrix = [[f32; 4]; 4];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Transforms {
    source: Matrix,
    target: Matrix,
}

#[derive(Default)]
pub(super) struct Surfaces {
    pub(super) transforms: Vec<Transforms>,
    pub(super) vertices: Vec<FlowVertex>,
}

impl Surfaces {
    /// The fisheye BVH still uses world coordinates. Convert only the
    /// endpoints it needs and reuse the raster upload's CPU allocation.
    pub(super) fn into_world(mut self, build_source: bool, moving: bool) -> Vec<FlowVertex> {
        if build_source || moving {
            for v in &mut self.vertices {
                let t = &self.transforms[(v.instance & !UNMATCHED) as usize];
                if build_source {
                    v.source = Mat4::from_cols_array_2d(&t.source)
                        .transform_point3(Vec3::from_array(v.source))
                        .to_array();
                }
                if moving {
                    v.target = Mat4::from_cols_array_2d(&t.target)
                        .transform_point3(Vec3::from_array(v.target))
                        .to_array();
                }
            }
        }
        self.vertices
    }
}

struct Point {
    local: [f32; 3],
    instance: u32,
}

pub(in crate::render::ground_truth) struct Snapshot {
    pub(super) generation: u64,
    transforms: Vec<Matrix>,
    positions: Vec<Point>,
    pub(super) topology: Vec<ObjectTopology>,
    pub(in crate::render::ground_truth) indices: Vec<u32>,
    pub(in crate::render::ground_truth) batches: Vec<Batch>,
}

impl Snapshot {
    pub(super) fn new(geometry: &ExtractedGeometry) -> Self {
        Self {
            generation: geometry.generation,
            transforms: geometry
                .instances
                .iter()
                .map(|i| i.world_from_local)
                .collect(),
            positions: geometry
                .vertices
                .iter()
                .map(|v| Point {
                    local: v.position,
                    instance: v.instance,
                })
                .collect(),
            topology: geometry.topology.clone(),
            indices: geometry.indices.clone(),
            batches: geometry.batches.clone(),
        }
    }

    /// A stationary scene still has optical flow when cameras move. Reuse its
    /// surface pair only; camera uniforms and target-depth occlusion stay live.
    pub(super) fn matches(&self, geometry: &ExtractedGeometry) -> bool {
        (self.generation == geometry.generation
            || geometry.deformation.as_ref().is_some_and(|update| {
                update.base_generation == self.generation && update.ranges.is_empty()
            }))
            && self.transforms.len() == geometry.instances.len()
            && self
                .transforms
                .iter()
                .zip(&geometry.instances)
                .all(|(a, b)| bytemuck::bytes_of(a) == bytemuck::bytes_of(&b.world_from_local))
    }

    // Extraction contributes one contiguous span per unique mesh entity.
    // A partial topology must retain the ordinary per-vertex validity mask.
    pub(super) fn fully_tracked(&self) -> bool {
        let mut end = 0;
        for object in &self.topology {
            if object.vertices.start != end || object.vertices.end < end {
                return false;
            }
            end = object.vertices.end;
        }
        end == self.positions.len()
    }

    pub(super) fn pair_with_self(&self, tracked: bool) -> Surfaces {
        let mask = if tracked { 0 } else { UNMATCHED };
        Surfaces {
            vertices: self
                .positions
                .iter()
                .map(|p| FlowVertex {
                    source: p.local,
                    target: p.local,
                    instance: p.instance | mask,
                })
                .collect(),
            transforms: self
                .transforms
                .iter()
                .map(|&source| Transforms {
                    source,
                    target: source,
                })
                .collect(),
        }
    }

    pub(super) fn correspondence(&self, target: &Self) -> Surfaces {
        let targets: HashMap<_, _> = target.topology.iter().map(|t| (t.entity, t)).collect();
        let mut pair = self.pair_with_self(false);
        // Each extracted mesh has a unique instance and one contiguous span.
        // The same entity can change instance index at the next exposure.
        for source in &self.topology {
            let Some(next) = targets.get(&source.entity).filter(|next| {
                source.mesh == next.mesh
                    && source.vertices.len() == next.vertices.len()
                    && source.indices_hash == next.indices_hash
            }) else {
                continue;
            };
            if source.vertices.is_empty() {
                continue;
            }
            let from = self.positions[source.vertices.start].instance;
            let to = target.positions[next.vertices.start].instance;
            pair.transforms[from as usize].target = target.transforms[to as usize];
            for (vertex, position) in pair.vertices[source.vertices.clone()]
                .iter_mut()
                .zip(&target.positions[next.vertices.clone()])
            {
                vertex.target = position.local;
                vertex.instance = from;
            }
        }
        pair
    }
}

pub(super) struct RasterPair {
    pub(super) vertices: Buffer,
    pub(super) indices: Buffer,
    pub(super) transforms: Buffer,
    pub(super) bytes: u64,
}

impl RasterPair {
    pub(super) fn upload(
        pair: &Surfaces,
        indices: &[u32],
        device: &RenderDevice,
        queue: &RenderQueue,
    ) -> Result<Self, String> {
        let transforms = bytemuck::cast_slice::<_, u8>(&pair.transforms);
        if transforms.len() as u64 > device.limits().max_storage_buffer_binding_size {
            return Err("forward flow instance transforms exceed device binding limit".into());
        }
        let upload = |label, contents, usage| {
            crate::render::upload_buffer(
                device,
                queue,
                &BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                },
            )
        };
        let vertices = bytemuck::cast_slice::<_, u8>(&pair.vertices);
        let indices = bytemuck::cast_slice::<_, u8>(indices);
        Ok(Self {
            vertices: upload("flow_vertex_pair", vertices, BufferUsages::VERTEX),
            indices: upload("flow_source_indices", indices, BufferUsages::INDEX),
            transforms: upload("flow_instance_pair", transforms, BufferUsages::STORAGE),
            bytes: (vertices.len() + indices.len() + transforms.len()) as u64,
        })
    }
}
