use super::*;
use bevy::{
    ecs::system::RunSystemOnce,
    mesh::{BaseMeshPipelineKey, Indices, PrimitiveTopology},
    render::{
        mesh::{allocator::MeshAllocatorSettings, RenderMeshBufferInfo},
        renderer::{RenderAdapter, RenderDevice},
    },
};

fn triangle(x: f32, order: [u32; 3]) -> Mesh {
    Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[x, 0., 0.], [x, 1., 0.], [x, 0., 1.]],
        )
        .with_inserted_indices(Indices::U32(order.into()))
}

fn read(world: &World, buffer: &wgpu::Buffer, offset: u64, expected: &[u8]) {
    let device = world.resource::<RenderDevice>().wgpu_device();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: expected.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&default());
    encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, expected.len() as u64);
    world.resource::<RenderQueue>().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap();
    assert_eq!(bytes.len(), expected.len());
    if let Some(at) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
        panic!("byte {at}: read {}, expected {}", bytes[at], expected[at]);
    }
}

fn check(world: &World, id: AssetId<Mesh>, mesh: &Mesh) {
    let allocator = world.resource::<MeshAllocator>();
    let vertices = allocator.mesh_vertex_slice(&id).unwrap();
    let indices = allocator.mesh_index_slice(&id).unwrap();
    read(
        world,
        vertices.buffer,
        vertices.range.start as u64 * mesh.get_vertex_size(),
        &mesh.create_packed_vertex_buffer_data(),
    );
    read(
        world,
        indices.buffer,
        indices.range.start as u64 * 4,
        mesh.get_index_buffer_bytes().unwrap(),
    );
}

fn gpu_world() -> World {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&default())).unwrap();
    let mut world = World::new();
    world.insert_resource(RenderAdapter::new(adapter));
    world.insert_resource(RenderDevice::from(device));
    world.insert_resource(RenderQueue::new(queue));
    world
}

#[test]
#[ignore = "requires a wgpu adapter; runs on software Vulkan"]
fn browser_pose_batch_preserves_bytes_order_and_gaps() {
    let world = gpu_world();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    // Different sizes, a four-byte aligned offset, and reverse slab order.
    let updates = [590_001, 550_002, 3].map(|count| {
        let mesh = Mesh::new(PrimitiveTopology::TriangleList, default()).with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[count as f32, -0., 7.]; count],
        );
        (AssetId::default(), mesh)
    });
    let mut expected = vec![0xc3u8; 4];
    let mut regions: Vec<_> = updates
        .iter()
        .rev()
        .map(|(_, mesh)| {
            let start = expected.len();
            let bytes = mesh.create_packed_vertex_buffer_data();
            expected.extend_from_slice(&bytes);
            expected.extend_from_slice(&[0xc3; 12]);
            (
                start as u64,
                wgpu::BufferSize::new(bytes.len() as u64).unwrap(),
            )
        })
        .collect();
    regions.reverse();
    assert!(regions.iter().map(|(_, size)| size.get()).sum::<u64>() > batch::DIRECT_LIMIT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: expected.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &vec![0xc3; expected.len()]);
    let targets: Vec<_> = regions
        .into_iter()
        .map(|(offset, size)| Destination {
            buffer: &buffer,
            offset,
            size,
        })
        .collect();
    batch::upload(device, queue, &targets, &updates).unwrap();
    read(&world, &buffer, 0, &expected);
    // A single small mesh takes the direct path and leaves its neighbours alone.
    let pose = triangle(7., [0, 1, 2]);
    expected[4..40].copy_from_slice(&pose.create_packed_vertex_buffer_data());
    batch::upload(device, queue, &targets[2..], &[(updates[2].0, pose)]).unwrap();
    read(&world, &buffer, 0, &expected);
}

#[test]
#[ignore = "requires a wgpu adapter; runs on software Vulkan"]
fn second_pose_writes_only_its_own_slice_and_replacement_reallocates() {
    let mut world = gpu_world();
    world.init_resource::<MeshAllocatorSettings>();
    world.init_resource::<MeshAllocator>();
    world.init_resource::<MeshVertexBufferLayouts>();
    world.init_resource::<RenderAssets<RenderMesh>>();
    world.init_resource::<ExtractedAssets<RenderMesh>>();
    world.init_resource::<ChangedSurfaces>();
    world.init_resource::<Poses>();
    let mut handles = Assets::default();
    let other = handles.add(triangle(-2., [2, 1, 0]));
    let actor = handles.add(triangle(0., [0, 1, 2]));
    let id = actor.id();
    world.resource_mut::<Poses>().live.insert(id);
    world.resource_mut::<ChangedSurfaces>().ids.insert(id);
    let mesh = handles.get(id).unwrap();
    let layout =
        mesh.get_mesh_vertex_buffer_layout(&mut world.resource_mut::<MeshVertexBufferLayouts>());
    let format = mesh.indices().unwrap().into();
    let draw = RenderMesh {
        layout,
        vertex_count: 3,
        aabb_center: Vec3::ZERO,
        key_bits: BaseMeshPipelineKey::from_primitive_topology_and_strip_index(
            mesh.primitive_topology(),
            Some(format),
        ),
        buffer_info: RenderMeshBufferInfo::Indexed {
            count: 3,
            index_format: format,
        },
    };
    let neighbor = handles.get(other.id()).unwrap();
    for (tick, (pose, reused)) in [
        (mesh.clone(), false),
        (triangle(0.6, [0, 1, 2]), true),
        (triangle(-0.2, [0, 1, 2]), true),
        (triangle(0.1, [0, 2, 1]), false),
        (
            triangle(0.9, [0, 2, 1])
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[1., 0., 0.]; 3]),
            false,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut assets = ExtractedAssets::<RenderMesh>::default();
        if tick == 0 {
            assets.extracted.push((other.id(), neighbor.clone()));
            assets.added.insert(other.id());
        } else {
            assets.modified.insert(id);
        }
        assets.added.insert(id);
        assets.extracted.push((id, pose.clone()));
        world.insert_resource(assets);
        world.run_system_once(stream).unwrap();
        assert_eq!(world.resource::<Poses>().updated.len(), usize::from(reused));
        world.run_system_once(allocate_and_free_meshes).unwrap();
        world.run_system_once(restore).unwrap();
        let assets = world.resource::<ExtractedAssets<RenderMesh>>();
        assert!(assets.added.contains(&id));
        assert_eq!(assets.modified.contains(&id), tick != 0);
        assert_eq!(assets.extracted.last().unwrap().0, id);
        world
            .resource_mut::<RenderAssets<RenderMesh>>()
            .insert(id, draw.clone());
        check(&world, id, &pose);
        check(&world, other.id(), neighbor);
    }
    world.resource_mut::<Poses>().live.clear();
    world.run_system_once(stream).unwrap();
    assert!(world.resource::<Poses>().indices.is_empty());
}
