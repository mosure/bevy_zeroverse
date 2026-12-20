//! Draw through the actual presentation shader. No platform-specific panel is
//! required to verify math at the edge of a lens or above reference white.
use wgpu::{self as gpu, util::DeviceExt};

#[test]
#[ignore = "requires a wgpu adapter; runs on software Vulkan"]
fn grid_preserves_filtered_coverage_and_compresses_only_automatic_hdr_highlights() {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::PRIMARY),
        ..gpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // Use the same bindings without the unrelated UI view group.
    let source = include_str!("../camera_grid.wgsl").replace("@group(1)", "@group(0)")
        + r#"
        @group(0) @binding(2) var<uniform> tile_size: vec2<f32>;
        struct Vertex {
            @builtin(position) clip: vec4<f32>,
            @location(0) uv: vec2<f32>,
            @location(4) @interpolate(flat) size: vec2<f32>,
        }
        @vertex fn fullscreen(@builtin(vertex_index) i: u32) -> Vertex {
            let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
            return Vertex(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y, 0.0, 1.0), uv, tile_size);
        }
    "#;
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: None,
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    let format = gpu::TextureFormat::Rgba16Float;
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: gpu::VertexState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(gpu::FragmentState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let desc = |width, height, usage| gpu::TextureDescriptor {
        label: None,
        size: gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    };
    // A transparent bright neighbor must contribute no radiance.
    let input = [32., 0.25, 0.5, 1., 2., 4., 16., 64.];
    let pixels = input.map(|v| {
        [v, v * 0.5, v * 0.25, if v == 32. { 0. } else { 1. }]
            .map(|x| half::f16::from_f32(x).to_bits())
    });
    let source = device.create_texture_with_data(
        &queue,
        &desc(8, 1, gpu::TextureUsages::TEXTURE_BINDING),
        gpu::util::TextureDataOrder::default(),
        bytemuck::cast_slice(&pixels),
    );
    let render = |width, height, rgb: u32, headroom: f32| {
        let tile = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[width as f32, height as f32]),
            usage: gpu::BufferUsages::UNIFORM,
        });
        let params = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[rgb, headroom.to_bits()]),
            usage: gpu::BufferUsages::UNIFORM,
        });
        let bind = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(
                        &source.create_view(&Default::default()),
                    ),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: tile.as_entire_binding(),
                },
            ],
        });
        let out = device.create_texture(&desc(
            width,
            height,
            gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        ));
        let read = device.create_buffer(&gpu::BufferDescriptor {
            label: None,
            size: 256 * u64::from(height),
            usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &out.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations::default(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            out.as_image_copy(),
            gpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            out.size(),
        );
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..)
            .map_async(gpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device.poll(gpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        bytes
            .as_chunks::<256>()
            .0
            .iter()
            .flat_map(|row| bytemuck::cast_slice::<_, [u16; 4]>(&row[..width as usize * 8]))
            .map(|rgba| rgba.map(|v| half::f16::from_bits(v).to_f32()))
            .collect::<Vec<_>>()
    };
    // Verify both forms of aspect mismatch with the actual shader.
    // Annotation texels remain at the same positions as their RGB pixels.
    for rgb in [0, 1] {
        let original = render(8, 1, rgb, 0.);
        let wide = render(16, 1, rgb, 0.);
        assert_eq!(&wide[4..12], &original);
        assert!(wide[..4].iter().chain(&wide[12..]).all(|p| *p == [0.; 4]));
        let tall = render(8, 3, rgb, 0.);
        assert_eq!(&tall[8..16], &original);
        assert!(tall[..8].iter().chain(&tall[16..]).all(|p| *p == [0.; 4]));
    }
    let draw = |width, rgb, headroom| render(width, (width / 8u32).max(1), rgb, headroom);
    assert_eq!(draw(8, 0, 1.)[0], [32., 16., 8., 0.]);
    assert_eq!(draw(8, 1, 0.)[7][0], 64.);
    let enlarged = draw(16, 1, 0.);
    assert_eq!(enlarged[1], [0.25, 0.125, 0.0625, 0.25]);
    assert_eq!(enlarged[2], [0.25, 0.125, 0.0625, 0.75]);
    assert_eq!(enlarged[3][0], 0.3125);
    let reduced = draw(4, 1, 0.);
    assert_eq!(reduced[0], [0.25, 0.125, 0.0625, 0.5]);
    assert_eq!(reduced[2][0], 3.);
    for h in [1., 1.5, 3., 8.] {
        let linear = draw(8, 1, h);
        assert_eq!(linear[0], [0.; 4]);
        assert_eq!(linear[2][0], 0.5);
        assert!(linear.windows(2).all(|p| p[0][0] < p[1][0]));
        for [r, g, b, a] in &linear[1..] {
            assert!(*r <= h && *r == 2. * g && *r == 4. * b && *a == 1.);
        }
        assert!(linear[7][0] > 0.89 * h);
    }
}
