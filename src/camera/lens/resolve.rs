use super::runtime::*;
use bevy::{
    asset::{load_internal_asset, uuid_handle},
    prelude::*,
    render::{
        render_asset::RenderAssets,
        render_resource::{binding_types::*, *},
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
        texture::GpuImage,
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::{collections::HashMap, num::NonZeroU64, sync::atomic::Ordering};
mod face_poses;
use face_poses::FacePoses;
const SHADER: Handle<Shader> = uuid_handle!("c43e1c96-d9f3-408a-9477-c815481747f0");
#[derive(Debug, Clone, PartialEq, Eq, Hash, SystemSet)]
pub(crate) struct LensResolveLabel;
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Projection {
    lens: [[f32; 4]; 4],
    views: [[[f32; 4]; 4]; 6],
    regions: [[f32; 4]; 6],
    control: [f32; 4],
    bounds_min: [f32; 4],
    bounds_max: [f32; 4],
    preview: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    projection: Projection,
    colors: [[f32; 4]; 128],
    turbo: [[f32; 4]; 6],
}
struct Job {
    lens: LensCamera,
    gt: Option<crate::render::ground_truth::GroundTruthCamera>,
    active: bool,
    sources_ready: bool,
    request: u64,
    mode: u32,
    world: Mat4,
    bounds: [Vec3; 2],
    preview: [f32; 4],
}
#[derive(Resource, Default)]
pub(crate) struct LensJobs {
    views: Vec<Job>,
    pub(crate) ready: bool,
}
#[derive(Resource, Default)]
struct State {
    pipeline: Option<(CachedRenderPipelineId, BindGroupLayout)>,
    bindings: HashMap<bevy::asset::AssetId<Image>, Binding>,
}
struct Binding {
    key: ([TextureId; 6], [TextureId; 4]),
    group: BindGroup,
    uniform: Buffer,
    contents: Projection,
    present: bool,
}
pub(super) fn install(app: &mut App) {
    load_internal_asset!(app, SHADER, "resolve.wgsl", |source: &str, path| {
        Shader::from_wgsl(super::shader(source, ""), path)
    });
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render.init_resource::<State>().init_resource::<LensJobs>();
    render.add_systems(ExtractSchedule, extract);
    render.add_systems(
        Render,
        (prepare, check_sources)
            .chain()
            .in_set(RenderSystems::PrepareResources),
    );
    render.add_systems(
        RenderGraph,
        resolve
            .after(bevy::core_pipeline::schedule::camera_driver)
            .after(crate::render::co_visibility::CoVisibilityLabel)
            .before(crate::render::ssaa::SsaaResolveLabel)
            .in_set(LensResolveLabel)
            .in_set(RenderGraphSystems::Render),
    );
}
#[allow(clippy::type_complexity)]
fn extract(
    mut jobs: ResMut<LensJobs>,
    mode: Extract<Res<crate::render::RenderMode>>,
    config: Extract<Res<crate::app::BevyZeroverseConfig>>,
    bounds: Extract<Query<&crate::scene::SceneAabb>>,
    time: Extract<Res<Time>>,
    flow: Extract<Res<crate::render::optical_flow::FlowPreviewSettings>>,
    cameras: Extract<
        Query<(
            &LensCamera,
            &Camera,
            &GlobalTransform,
            Option<&crate::io::image_copy::ImageCopier>,
            Option<&crate::render::ground_truth::GroundTruthCamera>,
            Has<crate::render::anti_alias::LensPreviewAa>,
        )>,
    >,
) {
    use crate::render::RenderMode::*;
    jobs.views.clear();
    for (lens, camera, transform, copier, gt, preview_aa) in &cameras {
        jobs.views.push(Job {
            lens: lens.clone(),
            world: transform.to_matrix(),
            bounds: bounds
                .single()
                .map_or([Vec3::ZERO, Vec3::ONE], |b| [b.min, b.max]),
            preview: [
                config.depth_format as u32 as f32,
                flow.interval_seconds / time.delta_secs().max(0.000001),
                flow.full_scale_pixels,
                f32::from(preview_aa && copier.is_none()),
            ],
            gt: gt.cloned(),
            active: crate::sample::camera_activity::render_active(
                &config,
                camera.is_active,
                copier,
            ),
            sources_ready: false,
            request: copier.map_or(0, |c| c.requested_id()),
            mode: match **mode {
                Color => 0,
                Depth => 1,
                Normal => 2,
                Semantic => 3,
                Position => 4,
                CoVisibility => 5,
                OpticalFlow | MotionVectors => 6,
            },
        });
    }
}
fn prepare(
    jobs: Res<LensJobs>,
    mut state: ResMut<State>,
    images: Res<RenderAssets<GpuImage>>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if jobs.views.is_empty() {
        state.bindings.clear();
        return;
    }
    if state.pipeline.is_none() {
        let texture = || texture_2d(TextureSampleType::Float { filterable: false });
        let layout = BindGroupLayoutDescriptor::new(
            "angular_rgb",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    uniform_buffer_sized(
                        false,
                        NonZeroU64::new(std::mem::size_of::<Uniform>() as u64),
                    ),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                    texture(),
                ),
            ),
        );
        let id = cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("fisheye_rgb_resolve".into()),
            layout: vec![layout.clone()],
            vertex: VertexState {
                shader: SHADER,
                entry_point: Some("vertex".into()),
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
            ..default()
        });
        state.pipeline = Some((id, cache.get_bind_group_layout(&layout)));
    }
    for job in &jobs.views {
        if let Some(binding) = state.bindings.get_mut(&job.lens.output.id()) {
            binding.present = true;
        }
        if !job.active {
            continue;
        }
        let [Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)] =
            job.lens.faces.each_ref().map(|h| images.get(h))
        else {
            continue;
        };
        let faces = [f0, f1, f2, f3, f4, f5];
        let Some(output) = images.get(&job.lens.output) else {
            continue;
        };
        let a = job
            .gt
            .as_ref()
            .and_then(|g| images.get(&g.world_depth))
            .unwrap_or(faces[0]);
        let b = job
            .gt
            .as_ref()
            .and_then(|g| images.get(&g.normal_semantic))
            .unwrap_or(faces[0]);
        let flow = job
            .gt
            .as_ref()
            .and_then(|g| g.flow.as_ref())
            .and_then(|h| images.get(h))
            .unwrap_or(a);
        let key = (
            faces.map(|i| i.texture.id()),
            [
                a.texture.id(),
                b.texture.id(),
                flow.texture.id(),
                output.texture.id(),
            ],
        );
        let mut calibration = job.lens.calibration.clone();
        let mut preview = preview_parameters(job.mode, job.preview);
        if job.mode == 0 {
            // A fused output has native dimensions. Use the original
            // supersampled pixel lattice for K and all per-ray math.
            let size = output.texture_descriptor.size;
            let mut lattice = [size.width, size.height];
            if job.lens.direct_box {
                lattice = lattice.map(|n| n * 2);
                preview[0] = 2.;
            }
            let factor = lattice[0] as f32 / calibration.image_size[0] as f32;
            calibration.k[0] = calibration.k[0].map(|v| v * factor);
            calibration.k[1] = calibration.k[1].map(|v| v * factor);
            calibration.image_size = lattice;
        }
        let projection = Projection {
            lens: calibration.shader_parameters(),
            views: *face_views(),
            regions: job.lens.regions.map(|r| {
                [
                    r.min.x as f32,
                    r.min.y as f32,
                    r.max.x as f32,
                    r.max.y as f32,
                ]
            }),
            control: [
                job.lens.face_scale,
                job.mode as f32,
                job.lens.near,
                job.lens.far,
            ],
            bounds_min: job.bounds[0].extend(0.).to_array(),
            bounds_max: job.bounds[1].extend(0.).to_array(),
            preview,
        };
        if state
            .bindings
            .get(&job.lens.output.id())
            .is_none_or(|b| b.key != key)
        {
            let uniform = Uniform {
                projection,
                turbo: bevy_zeroverse_capture::depth::TURBO_COEFFICIENTS
                    .map(|c| [c[0], c[1], c[2], 0.]),
                colors: *semantic_colors(),
            };
            let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("angular_rgb_uniform"),
                contents: bytemuck::bytes_of(&uniform),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            let group = device.create_bind_group(
                "angular_rgb",
                &state.pipeline.as_ref().unwrap().1,
                &BindGroupEntries::sequential((
                    buffer.as_entire_binding(),
                    &faces[0].texture_view,
                    &faces[1].texture_view,
                    &faces[2].texture_view,
                    &faces[3].texture_view,
                    &faces[4].texture_view,
                    &faces[5].texture_view,
                    &a.texture_view,
                    &b.texture_view,
                    &flow.texture_view,
                )),
            );
            state.bindings.insert(
                job.lens.output.id(),
                Binding {
                    key,
                    uniform: buffer,
                    group,
                    contents: projection,
                    present: true,
                },
            );
        } else {
            let binding = state.bindings.get_mut(&job.lens.output.id()).unwrap();
            // Camera/world motion changes the rendered faces, not the lens
            // projection. Keep its calibration buffer resident across frames.
            // Byte equality also preserves signed zero and NaN payloads.
            if bytemuck::bytes_of(&binding.contents) != bytemuck::bytes_of(&projection) {
                queue.write_buffer(&binding.uniform, 0, bytemuck::bytes_of(&projection));
                binding.contents = projection;
            }
        }
    }
    // Keep temporarily inactive or uploading cameras. Release the resources
    // of removed cameras in this frame, including same-seed regeneration.
    state
        .bindings
        .retain(|_, binding| std::mem::take(&mut binding.present));
}

static FACE_VIEWS: std::sync::OnceLock<[[[f32; 4]; 4]; 6]> = std::sync::OnceLock::new();

pub(crate) fn face_views() -> &'static [[[f32; 4]; 4]; 6] {
    FACE_VIEWS
        .get_or_init(|| orientations().map(|r| Mat4::from_quat(r.inverse()).to_cols_array_2d()))
}

fn preview_parameters(mode: u32, preview: [f32; 4]) -> [f32; 4] {
    match mode {
        0 => [0., 0., 0., preview[3]],
        1 => [preview[0], 0., 0., 0.],
        6 => [0., preview[1], preview[2], 0.],
        // Frame duration is only a flow visualization input. It must not force
        // RGB/geometry/semantic uniform uploads as presentation FPS changes.
        _ => [0.; 4],
    }
}

fn semantic_colors() -> &'static [[f32; 4]; 128] {
    static COLORS: std::sync::OnceLock<[[f32; 4]; 128]> = std::sync::OnceLock::new();
    COLORS.get_or_init(|| {
        let mut colors = [[0.; 4]; 128];
        for label in crate::render::semantic::SemanticLabel::ALL {
            let id = crate::render::ground_truth::semantic_id(label) as usize;
            if id < 128 {
                colors[id] = label.color().to_linear().to_f32_array();
            }
        }
        colors
    })
}

fn check_sources(
    mut jobs: ResMut<LensJobs>,
    state: Res<State>,
    mut face_poses: Local<FacePoses>,
    cameras: Query<(
        &bevy::render::camera::ExtractedCamera,
        &bevy::render::view::ExtractedView,
        &bevy::render::view::ViewTarget,
    )>,
) {
    // At small rig sizes a direct scan costs less than constructing the index.
    // Count only active optical resolves, including in mixed projection rigs.
    let indexed = jobs
        .views
        .iter()
        .filter(|job| job.active && job.mode == 0)
        .nth(8)
        .is_some();
    if indexed {
        face_poses.rebuild(cameras.iter().filter_map(|(camera, view, _)| {
            let Some(bevy::camera::NormalizedRenderTarget::Image(image)) = &camera.target else {
                return None;
            };
            Some((image.handle.id(), view.world_from_view.to_matrix()))
        }));
    }
    let source_matches = |id, expected| {
        if indexed {
            return face_poses.matches(id, expected);
        }
        cameras.iter().any(|(camera, view, _)| {
            let Some(bevy::camera::NormalizedRenderTarget::Image(target)) = &camera.target else {
                return false;
            };
            target.handle.id() == id && view.world_from_view.to_matrix().abs_diff_eq(expected, 1e-5)
        })
    };
    let mut ready = true;
    for job in jobs
        .views
        .iter_mut()
        .filter(|job| job.active && job.mode == 0)
    {
        job.sources_ready = state.bindings.contains_key(&job.lens.output.id())
            && face_poses::ready(&job.lens.faces, job.world, orientations(), source_matches);
        ready &= job.sources_ready;
    }
    jobs.ready = ready;
}

fn resolve(world: &World, mut context: RenderContext) {
    #[cfg(not(target_arch = "wasm32"))]
    if crate::sample::render_settling::defer_camera_render(world) {
        return;
    }
    let state = world.resource::<State>();
    let Some((id, _)) = &state.pipeline else {
        return;
    };
    let cache = world.resource::<PipelineCache>();
    if let CachedPipelineState::Err(error) = cache.get_render_pipeline_state(*id) {
        crate::io::channels::report_capture_failure(format!("fisheye resolve pipeline: {error}"));
    }
    let Some(pipeline) = cache.get_render_pipeline(*id) else {
        return;
    };
    let images = world.resource::<RenderAssets<GpuImage>>();
    let jobs = &world.resource::<LensJobs>().views;
    for job in jobs {
        if !job.active || (job.mode == 0 && !job.sources_ready) {
            continue;
        }
        // Co-visibility has its own shared-palette preview. Numeric flow is
        // produced by its controlled-time history pass, never a screen warp.
        if job.mode == 5 {
            if job
                .gt
                .as_ref()
                .is_some_and(|g| g.rendered_frame() == Some(g.frame_id))
            {
                job.lens.completed.store(job.request, Ordering::Release);
            }
            continue;
        }
        if job.mode != 0
            && job
                .gt
                .as_ref()
                .is_none_or(|g| g.geometry_frame() != Some(g.frame_id))
        {
            continue;
        }
        let (Some(output), Some(binding)) = (
            images.get(&job.lens.output),
            state.bindings.get(&job.lens.output.id()),
        ) else {
            continue;
        };
        {
            let mut pass = context
                .command_encoder()
                .begin_render_pass(&RenderPassDescriptor {
                    label: Some("fisheye_rgb_resolve"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &output.texture_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: StoreOp::Store,
                        },
                    })],
                    ..default()
                });
            if job.mode != 0 {
                pass.set_viewport(
                    0.,
                    0.,
                    job.lens.calibration.image_size[0] as f32,
                    job.lens.calibration.image_size[1] as f32,
                    0.,
                    1.,
                );
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &binding.group, &[]);
            pass.draw(0..3, 0..1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::sample::camera_activity::record_resolve(world, true);
        if let Some(frame) = world.get_resource::<crate::scene::capture_ready::render::Frame>() {
            frame.lens(job.lens.output.id());
        }
        job.lens.completed.store(job.request, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_lens_resolve_validates_without_optional_shader_features() {
        let source = crate::camera::lens::shader(include_str!("resolve.wgsl"), "");
        let shader = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
        let params = shader
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Params"))
            .unwrap()
            .1;
        let wgpu::naga::TypeInner::Struct { members, span } = &params.inner else {
            panic!("expected the lens uniform structure");
        };
        assert_eq!(*span as usize, size_of::<Uniform>());
        let palette = members
            .iter()
            .find(|m| m.name.as_deref() == Some("colors"))
            .unwrap();
        assert_eq!(palette.offset as usize, size_of::<Projection>());
        assert_eq!(
            palette.offset as usize,
            std::mem::offset_of!(Uniform, colors)
        );
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&shader)
        .unwrap();
    }

    #[test]
    fn preview_uniforms_track_only_the_selected_modes_inputs() {
        let first = [2., 0.5, 64., 0.];
        let changed = [3., 1.5, 128., 0.];
        for mode in [0, 2, 3, 4, 5] {
            assert_eq!(preview_parameters(mode, first), [0.; 4]);
            assert_eq!(preview_parameters(mode, changed), [0.; 4]);
        }
        let lens_aa = [2., 0.5, 64., 1.];
        assert_eq!(preview_parameters(0, lens_aa), [0., 0., 0., 1.]);
        for mode in 1..=6 {
            assert_eq!(
                preview_parameters(mode, first),
                preview_parameters(mode, lens_aa)
            );
        }
        assert_eq!(preview_parameters(1, first), [2., 0., 0., 0.]);
        assert_eq!(preview_parameters(1, changed), [3., 0., 0., 0.]);
        assert_eq!(preview_parameters(6, first), [0., 0.5, 64., 0.]);
        assert_eq!(preview_parameters(6, changed), [0., 1.5, 128., 0.]);
    }

    #[test]
    fn cached_palette_matches_exported_semantics() {
        for label in crate::render::semantic::SemanticLabel::ALL {
            let id = crate::render::ground_truth::semantic_id(label) as usize;
            assert_eq!(
                semantic_colors()[id],
                label.color().to_linear().to_f32_array()
            );
        }
    }
}
