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
    assert_eq!(&*staging.slice(..).get_mapped_range().unwrap(), expected);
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

#[test]
#[ignore = "requires a wgpu adapter; runs on software Vulkan"]
fn second_pose_writes_only_its_own_slice_and_replacement_reallocates() {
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
    world.resource_mut::<ChangedSurfaces>().0.insert(id);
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
