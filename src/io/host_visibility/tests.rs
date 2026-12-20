//! Native Vulkan regression for recycling full-frame staging storage.
//! Read *inside* the map callback. A blocking poll or a later second read can
//! hide stale cache lines, particularly on unified-memory hardware.
use super::after_copy;
use std::{sync::mpsc, time::Instant};
use wgpu::*;

const SIZE: Extent3d = Extent3d {
    width: 320,
    height: 240,
    depth_or_array_layers: 1,
};
const ROW: u32 = SIZE.width * 16;
const BYTES: u64 = ROW as u64 * SIZE.height as u64;
const PLANES: usize = 3;
const VIEWS: usize = 3;

#[test]
#[ignore = "requires a Vulkan adapter and transfers several GiB"]
fn recycled_async_maps_have_only_the_current_epoch() {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let images: Vec<_> = (0..VIEWS * PLANES)
        .map(|_| {
            let texture = device.create_texture(&TextureDescriptor {
                label: None,
                size: SIZE,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Float,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        })
        .collect();
    let buffers: Vec<_> = (0..VIEWS)
        .map(|_| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: BYTES * PLANES as u64,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .collect();

    let rounds = std::env::var("ZEROVERSE_READBACK_TEST_ROUNDS")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(2048);
    assert!((1..=(1 << 20)).contains(&rounds)); // keep every marker exact in f32
    eprintln!(
        "{}: {rounds} batches of {VIEWS} views",
        adapter.get_info().name
    );
    for epoch in 1..=rounds {
        let mut draw = device.create_command_encoder(&Default::default());
        let mut copy = device.create_command_encoder(&Default::default());
        for (i, (texture, view)) in images.iter().enumerate() {
            let value = marker(epoch, i) as f64;
            draw.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color {
                            r: value,
                            g: value,
                            b: value,
                            a: value,
                        }),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            copy.copy_texture_to_buffer(
                texture.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &buffers[i / PLANES],
                    layout: TexelCopyBufferLayout {
                        offset: (i % PLANES) as u64 * BYTES,
                        bytes_per_row: Some(ROW),
                        rows_per_image: None,
                    },
                },
                SIZE,
            );
        }
        after_copy(&device, &mut copy, &buffers);
        queue.submit([draw.finish(), copy.finish()]);
        // Bevy also submits its own screenshot/readback encoder after the graph.
        queue.submit([device.create_command_encoder(&Default::default()).finish()]);
        check_callbacks(&device, &buffers, epoch);
    }
}

fn marker(epoch: usize, plane: usize) -> f32 {
    (epoch * VIEWS * PLANES + plane) as f32
}

fn check_callbacks(device: &Device, buffers: &[Buffer], epoch: usize) {
    let (tx, rx) = mpsc::channel();
    for (view, buffer) in buffers.iter().enumerate() {
        let mapped = buffer.clone();
        let tx = tx.clone();
        buffer.slice(..).map_async(MapMode::Read, move |result| {
            result.unwrap();
            let bytes = mapped.slice(..).get_mapped_range().unwrap().to_vec();
            mapped.unmap();
            tx.send((view, bytes)).unwrap();
        });
    }
    let start = Instant::now();
    let mut remaining = buffers.len();
    while remaining > 0 {
        assert!(
            start.elapsed().as_secs() < 30,
            "mapping timeout at epoch {epoch}"
        );
        device.poll(PollType::Poll).unwrap();
        for (view, bytes) in rx.try_iter() {
            assert_eq!(bytes.len(), BYTES as usize * PLANES);
            for (plane, image) in bytes.chunks(BYTES as usize).enumerate() {
                let expected = marker(epoch, view * PLANES + plane);
                let values = image.as_chunks::<4>().0;
                if let Some(i) = values
                    .iter()
                    .position(|&v| f32::from_ne_bytes(v) != expected)
                {
                    panic!("epoch {epoch} view {view} plane {plane} float {i}: expected {expected}, received {}", f32::from_ne_bytes(values[i]));
                }
            }
            remaining -= 1;
        }
        std::thread::yield_now();
    }
}
