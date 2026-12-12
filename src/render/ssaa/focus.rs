//! Logical-sensor defocus. Read the depth attachments of the actual optical
//! draws after lens reprojection. No annotation renderer or host copy is needed.
use super::*;
use crate::{
    camera::lens::{CameraCalibration, LensCamera},
    render::sensor::DepthOfFieldProfile,
};
use bevy::{
    camera::NormalizedRenderTarget,
    render::{camera::ExtractedCamera, view::ViewDepthStencilTexture},
};
use std::collections::HashSet;

const SINGLE: Handle<Shader> = uuid_handle!("09170020-5040-47df-a8af-b9bf31dc97cd");
const MULTI: Handle<Shader> = uuid_handle!("7717a5ae-fbff-4d24-a48e-d1e05d33e233");

fn source(text: &str, multisampled: bool) -> String {
    let common = crate::camera::lens::shader(text, include_str!("../area_average.wgsl"));
    let (ty, load) = if multisampled {
        (
            "texture_depth_multisampled_2d",
            r#"
        var nearest = 0.0;
        for (var sample = 0u; sample < textureNumSamples(tex); sample++) {
            nearest = max(nearest, textureLoad(tex, xy, i32(sample)));
        }
        return nearest;"#,
        )
    } else {
        ("texture_depth_2d", "return textureLoad(tex, xy, 0);")
    };
    common
        .replace("SOURCE_DEPTH", ty)
        .replace("LOAD_REVERSE_Z", load)
}

pub(super) fn install(app: &mut App) {
    load_internal_asset!(app, SINGLE, "focus.wgsl", |s, p| Shader::from_wgsl(
        source(s, false),
        p
    ));
    load_internal_asset!(app, MULTI, "focus.wgsl", |s, p| Shader::from_wgsl(
        source(s, true),
        p
    ));
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<State>()
            .add_systems(Render, prepare.in_set(RenderSystems::PrepareBindGroups));
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    lens: [[f32; 4]; 4],
    faces: [[[f32; 4]; 4]; 5],
    regions: [[f32; 4]; 5],
    // near (physical depth attachment), face scale, 1/focus, max blur radius
    optics: [f32; 4],
    // thin-lens gains x/y, SSAA factor and wide-aperture row sums
    gains: [f32; 4],
    aperture: Aperture,
}

/// Horizontal chords of a unit-radius polygon. At height y the left edge is
/// the maximum of its left supporting lines, the right edge the minimum of
/// its right lines. Preparing them once avoids polygon tests on every texel.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Aperture {
    // Minimum/maximum vertex y, number of paired edge equations, padding.
    bounds: [f32; 4],
    // Each pair stores x-intercept and dx/dy for the left and right sides.
    edges: [[f32; 4]; 8],
}

fn aperture(profile: DepthOfFieldProfile) -> Aperture {
    let blades = profile.aperture_blades.clamp(3, 16);
    let step = std::f32::consts::TAU / blades as f32;
    let vertex = |i: u32| {
        let (y, x) = (profile.aperture_rotation_rad + (i as f32 + 0.5) * step).sin_cos();
        Vec2::new(x, y)
    };
    let mut aperture = Aperture {
        bounds: [1., -1., 0., 0.],
        edges: [[-1., 0., 1., 0.]; 8],
    };
    let mut count = [0; 2];
    let mut a = vertex(blades - 1);
    for i in 0..blades {
        let b = vertex(i);
        aperture.bounds[0] = aperture.bounds[0].min(b.y);
        aperture.bounds[1] = aperture.bounds[1].max(b.y);
        let delta = b - a;
        // The vertical bounds already clip horizontal edges. This also avoids
        // unstable intercepts for rotations within a tiny fraction of a pixel.
        if delta.y.abs() > 1e-5 {
            let side = usize::from(delta.y > 0.);
            let slope = delta.x / delta.y;
            let pair = &mut aperture.edges[count[side]];
            pair[side * 2] = a.x - a.y * slope;
            pair[side * 2 + 1] = slope;
            count[side] += 1;
        }
        a = b;
    }
    aperture.bounds[2] = count[0].max(count[1]) as f32;
    aperture
}

pub(super) struct Job {
    targets: [AssetId<Image>; 5],
    params: Params,
}
/// Waiting is distinct from an optically sharp camera. Cold resources must
/// never acknowledge a clean exposure for a requested blur.
pub(super) enum Plan {
    Sharp,
    Waiting,
    Draw(Box<Job>),
}
impl Plan {
    pub(super) fn requested(&self) -> bool {
        !matches!(self, Self::Sharp)
    }
    pub(super) fn for_view(
        profile: Option<DepthOfFieldProfile>,
        camera: &SsaaCamera,
        projection: Option<&Projection>,
        lens: Option<&LensCamera>,
    ) -> Self {
        let Some(profile) = profile else {
            return Self::Sharp;
        };
        let Some((perspective, _)) = projection.and_then(crate::camera::pinhole::parameters) else {
            return Self::Waiting;
        };
        let pinhole;
        let calibration = match lens {
            Some(lens) => &lens.calibration,
            None => {
                let Ok(calibration) = CameraCalibration::centered_pinhole(
                    camera.output_size.x,
                    camera.output_size.y,
                    perspective.fov,
                    perspective.aspect_ratio,
                ) else {
                    return Self::Waiting;
                };
                pinhole = calibration;
                &pinhole
            }
        };
        let gains = profile.resolve(calibration).coc_gain_px_m;
        if subpixel(gains, profile.focus_distance_m, perspective.near) {
            return Self::Sharp;
        }
        let radius_cap = (8. * camera.output_size.min_element() as f32 / 512.).clamp(1., 12.);
        // Far-background defocus predicts views where row sums can accelerate wide apertures.
        let row_sums = radius_cap >= 8. && gains[0] / profile.focus_distance_m >= 8.;
        Self::Draw(Box::new(Job {
            targets: std::array::from_fn(|i| lens.map_or(camera.source.id(), |l| l.faces[i].id())),
            params: Params {
                lens: calibration.shader_parameters(),
                faces: std::array::from_fn(|i| crate::camera::lens::face_views()[i]),
                regions: std::array::from_fn(|i| {
                    lens.map_or([0.; 4], |l| {
                        let r = l.face_regions()[i];
                        [r.min.x as f32, r.min.y as f32, 0., 0.]
                    })
                }),
                optics: [
                    perspective.near,
                    lens.map_or(1., |l| l.face_scale()),
                    profile.focus_distance_m.recip(),
                    radius_cap,
                ],
                gains: [
                    gains[0],
                    gains[1],
                    camera.factor as f32,
                    if row_sums { 1. } else { 0. },
                ],
                aperture: aperture(profile),
            },
        }))
    }
}

/// Bounds both endpoints of the reciprocal-depth interval, including clear
/// sky. The margin covers rounding in the packed lookup below.
fn subpixel(gain: [f32; 2], focus: f32, near: f32) -> bool {
    let inv = focus.recip();
    gain[0].max(gain[1]) * inv.max((near.recip() - inv).abs()) < 0.49
}

struct Pipeline {
    pack: CachedRenderPipelineId,
    id: CachedRenderPipelineId,
    layout: BindGroupLayout,
}
struct Binding {
    key: (TextureId, [TextureId; 5], Option<(TextureViewId, BufferId)>),
    multisampled: bool,
    size: UVec2,
    uniform: Buffer,
    params: Params,
    group: BindGroup,
    // The regular sensor pass immediately consumes this shared resolution slot.
    sensor: Option<(TextureView, BindGroup)>,
}
struct Packed {
    frame: TextureView,
    gather: BindGroup,
    rows: Option<RowSums>,
}
struct RowSums {
    target: TextureView,
    source: BindGroup,
    gather: BindGroup,
}
#[derive(Resource, Default)]
pub(super) struct State {
    pipelines: [Option<Pipeline>; 2],
    scratch: HashMap<UVec2, TextureView>,
    packed: HashMap<UVec2, Packed>,
    summarize: Option<CachedRenderPipelineId>,
    bindings: HashMap<TextureId, Binding>,
}
impl State {
    #[cfg(test)]
    pub(super) fn allocated(&self) -> bool {
        self.pipelines.iter().any(Option::is_some)
            || !self.packed.is_empty()
            || !self.scratch.is_empty()
    }
    /// None means a required attachment or shader is pending. A successful
    /// direct write needs no subsequent RGB pass.
    pub(super) fn encode<'a>(
        &'a self,
        cmd: &mut CommandEncoder,
        cache: &PipelineCache,
        output: &TextureView,
        key: TextureId,
    ) -> Option<Option<&'a BindGroup>> {
        let b = self.bindings.get(&key)?;
        let target = b.sensor.as_ref().map_or(output, |(v, _)| v);
        let pipe = self.pipelines[usize::from(b.multisampled)].as_ref()?;
        let pack = cache.get_render_pipeline(pipe.pack)?;
        let gather = cache.get_render_pipeline(pipe.id)?;
        let packed = self.packed.get(&b.size)?;
        // Require every pipeline before encoding the first pass of an exposure.
        let indexed = if b.params.gains[3] != 0. {
            Some((
                packed.rows.as_ref()?,
                cache.get_render_pipeline(self.summarize?)?,
            ))
        } else {
            None
        };
        draw(
            cmd,
            "rgb_focus_depth_and_color",
            &packed.frame,
            pack,
            &b.group,
            None,
            None,
        );
        let ready = if let Some((rows, pipeline)) = indexed {
            draw(
                cmd,
                "rgb_focus_aperture_rows",
                &rows.target,
                pipeline,
                &rows.source,
                None,
                None,
            );
            &rows.gather
        } else {
            &packed.gather
        };
        draw(
            cmd,
            "rgb_depth_of_field",
            target,
            gather,
            &b.group,
            Some(ready),
            None,
        );
        Some(b.sensor.as_ref().map(|(_, g)| g))
    }
}

fn packed_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "rgb_focus_packed",
        &BindGroupLayoutEntries::single(
            ShaderStages::FRAGMENT,
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
    )
}

fn gather_layout() -> BindGroupLayoutDescriptor {
    let texture = || texture_2d(TextureSampleType::Float { filterable: false });
    BindGroupLayoutDescriptor::new(
        "rgb_focus_gather",
        &BindGroupLayoutEntries::sequential(ShaderStages::FRAGMENT, (texture(), texture())),
    )
}

fn gather_group(
    device: &RenderDevice,
    cache: &PipelineCache,
    frame: &TextureView,
    rows: &TextureView,
) -> BindGroup {
    device.create_bind_group(
        "rgb_focus_gather",
        &cache.get_bind_group_layout(&gather_layout()),
        &BindGroupEntries::sequential((frame, rows)),
    )
}

fn intermediate(device: &RenderDevice, size: UVec2, label: &'static str) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&default())
}

fn five<T>([a, b, c, d, e]: [Option<T>; 5]) -> Option<[T; 5]> {
    Some([a?, b?, c?, d?, e?])
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    jobs: Res<Jobs>,
    mut state: ResMut<State>,
    images: Res<RenderAssets<GpuImage>>,
    bindings: Res<Bindings>,
    cameras: Query<(&ExtractedCamera, &ViewDepthStencilTexture)>,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    queue: Res<RenderQueue>,
) {
    if !jobs.0.iter().any(|j| j.focus_capable) {
        state.bindings.clear();
        state.scratch.clear();
        state.packed.clear();
        return;
    }
    let demand = jobs
        .0
        .iter()
        .any(|j| j.active && matches!(j.focus, Plan::Draw(_)));
    let mut depths = HashMap::new();
    if demand {
        for (camera, depth) in &cameras {
            let Some(NormalizedRenderTarget::Image(image)) = &camera.target else {
                continue;
            };
            if depth
                .texture()
                .usage()
                .contains(TextureUsages::TEXTURE_BINDING)
            {
                depths.insert(image.handle.id(), depth);
            }
        }
    }
    let mut live = HashSet::new();
    let mut sizes = HashSet::new();
    for j in jobs.0.iter().filter(|j| j.focus_capable) {
        if !j.active || !j.focus.requested() {
            // Retain shared intermediates, but let Bevy retire the view's
            // potentially large SSAA depth textures on idle / clean ticks.
            sizes.insert(j.camera.output_size);
            continue;
        }
        let Plan::Draw(focus) = &j.focus else {
            continue;
        };
        let (Some(image), Some(output)) = (images.get(&j.source), images.get(&j.camera.output))
        else {
            continue;
        };
        let key = output.texture.id();
        let regular = if j.focus_only() {
            None
        } else {
            let Some(binding) = bindings.0.get(&key) else {
                continue;
            };
            Some(binding)
        };
        let Some(faces) = five(focus.targets.map(|id| depths.get(&id).copied())) else {
            continue;
        };
        let multi = faces[0].texture().sample_count() > 1;
        let Some(views) = five(faces.map(|d| d.attachment.depth_stencil_views().depth_only_view()))
        else {
            continue;
        };
        let state = &mut *state;
        let pipe = state.pipelines[usize::from(multi)].get_or_insert_with(|| {
            let depth = if multi {
                texture_depth_2d_multisampled()
            } else {
                texture_depth_2d()
            };
            let layout = BindGroupLayoutDescriptor::new(
                "rgb_focus",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer_sized(false, NonZeroU64::new(size_of::<Params>() as u64)),
                        depth,
                        depth,
                        depth,
                        depth,
                        depth,
                    ),
                ),
            );
            let shader = if multi { MULTI } else { SINGLE };
            Pipeline {
                pack: queue_fragment(
                    &cache,
                    "rgb_focus_depth_and_color",
                    shader.clone(),
                    "prepare_focus",
                    vec![layout.clone()],
                ),
                id: queue_fragment(
                    &cache,
                    "rgb_depth_of_field",
                    shader,
                    "defocus",
                    vec![layout.clone(), gather_layout()],
                ),
                layout: cache.get_bind_group_layout(&layout),
            }
        });
        let size = j.camera.output_size;
        sizes.insert(size);
        let packed = state.packed.entry(size).or_insert_with(|| {
            let frame = intermediate(&device, size, "rgb_focus_color_and_inverse_range");
            let gather = gather_group(&device, &cache, &frame, &frame);
            Packed {
                frame,
                gather,
                rows: None,
            }
        });
        if focus.params.gains[3] != 0. {
            state.summarize.get_or_insert_with(|| {
                queue_fragment(
                    &cache,
                    "rgb_focus_aperture_rows",
                    SINGLE,
                    "summarize_rows",
                    vec![packed_layout()],
                )
            });
            packed.rows.get_or_insert_with(|| {
                let row_size = UVec2::new(size.x.div_ceil(2), size.y);
                let target = intermediate(&device, row_size, "rgb_focus_aperture_rows");
                let source = device.create_bind_group(
                    "rgb_focus_packed",
                    &cache.get_bind_group_layout(&packed_layout()),
                    &BindGroupEntries::single(&packed.frame),
                );
                let gather = gather_group(&device, &cache, &packed.frame, &target);
                RowSums {
                    target,
                    source,
                    gather,
                }
            });
        }
        let scratch = regular.map(|binding| {
            let view = state
                .scratch
                .entry(size)
                .or_insert_with(|| intermediate(&device, size, "rgb_focus_before_sensor"));
            (view, &binding.uniform)
        });
        let identity = (
            image.texture.id(),
            std::array::from_fn(|i| faces[i].texture().id()),
            scratch
                .as_ref()
                .map(|(view, buffer)| (view.id(), buffer.id())),
        );
        live.insert(key);
        if let Some(b) = state.bindings.get_mut(&key).filter(|b| b.key == identity) {
            if b.params != focus.params {
                queue.write_buffer(&b.uniform, 0, bytemuck::bytes_of(&focus.params));
                b.params = focus.params;
            }
            continue;
        }
        let uniform = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("rgb_focus_params"),
            contents: bytemuck::bytes_of(&focus.params),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let group = device.create_bind_group(
            "rgb_focus",
            &pipe.layout,
            &BindGroupEntries::sequential((
                &image.texture_view,
                uniform.as_entire_binding(),
                views[0],
                views[1],
                views[2],
                views[3],
                views[4],
            )),
        );
        let sensor = scratch.map(|(v, uniform)| {
            let group = device.create_bind_group(
                "rgb_sensor_after_focus",
                &cache.get_bind_group_layout(&source_layout()),
                &BindGroupEntries::sequential((&*v, uniform.as_entire_binding())),
            );
            (v.clone(), group)
        });
        state.bindings.insert(
            key,
            Binding {
                key: identity,
                multisampled: multi,
                size,
                uniform,
                params: focus.params,
                group,
                sensor,
            },
        );
    }
    state.bindings.retain(|id, _| live.contains(id));
    state.scratch.retain(|size, _| sizes.contains(size));
    state.packed.retain(|size, _| sizes.contains(size));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skip_only_when_every_visible_depth_including_sky_is_subpixel() {
        assert!(subpixel([0.016, 0.021], 3., 0.1));
        assert!(!subpixel([0.01, 0.12], 4., 0.1));
        assert!(!subpixel([0.24, 0.26], 0.5, 0.4));
    }
    #[test]
    fn scanline_areas_match_the_rotated_blades_including_horizontal_edges() {
        for blades in 3..=16 {
            for rotation in [0., 1e-6, 0.38, std::f32::consts::FRAC_PI_2] {
                let polygon = aperture(DepthOfFieldProfile {
                    focus_distance_m: 2.,
                    f_number: 1.4,
                    sensor_short_edge_mm: 24.,
                    aperture_blades: blades,
                    aperture_rotation_rad: rotation,
                });
                let [low, high, count, _] = polygon.bounds;
                let step = std::f64::consts::TAU / f64::from(blades);
                let mut heights: Vec<_> = (0..blades)
                    .map(|i| (f64::from(rotation) + (f64::from(i) + 0.5) * step).sin())
                    .collect();
                heights.sort_by(f64::total_cmp);
                assert!((f64::from(low) - heights[0]).abs() < 2e-6);
                assert!((f64::from(high) - heights[heights.len() - 1]).abs() < 2e-6);
                let mut area = 0.;
                // A convex polygon's chord width is linear between vertex heights.
                // Its midpoint gives the exact integral on each such interval.
                for interval in heights.windows(2) {
                    let height = interval[1] - interval[0];
                    if height < 1e-6 {
                        continue;
                    }
                    let y = (interval[0] + interval[1]) * 0.5;
                    let (mut left, mut right) = (-1_f64, 1_f64);
                    for &[x0, slope0, x1, slope1] in &polygon.edges[..count as usize] {
                        left = left.max(f64::from(x0) + f64::from(slope0) * y);
                        right = right.min(f64::from(x1) + f64::from(slope1) * y);
                    }
                    assert!(right >= left);
                    area += (right - left) * height;
                }
                let expected = 0.5 * f64::from(blades) * step.sin();
                assert!(
                    (area - expected).abs() < 1e-4,
                    "blades {blades}, angle {rotation}: {area} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn single_and_multisample_shaders_validate_on_core_webgpu() {
        for multi in [false, true] {
            let wgsl = source(include_str!("focus.wgsl"), multi);
            let shader = wgpu::naga::front::wgsl::parse_str(&wgsl)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&shader)
            .unwrap();
            let (_, p) = shader
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some("Focus"))
                .unwrap();
            let wgpu::naga::TypeInner::Struct { span, .. } = p.inner else {
                panic!()
            };
            assert_eq!(span as usize, size_of::<Params>());
        }
    }
}
