//! Bevy 0.20 selects SDR unconditionally in create_surfaces. Retain its window
//! extraction, camera graph and presentation. Own just the primary swap chain
//! for HDR and for Metal kiosk presentation. Linear HDR and SDR need no
//! additional display pass. Offscreen rendering never acquires a surface.
use super::{transfer::Transfer, BevyZeroverseConfig, DisplayOutput, DisplayStatus, DrawableMiss};
use bevy::{
    prelude::*,
    render::{
        camera::{ExtractedCamera, SortedCameras},
        renderer::{
            RenderAdapter, RenderDevice, RenderGraph, RenderGraphSystems, RenderInstance,
            RenderQueue,
        },
        sync_world::MainEntity,
        view::{
            cleanup_view_targets_for_resize, clear_view_attachments,
            window::{create_surfaces, prepare_windows, ExtractedWindow, SurfaceData},
            ViewTarget,
        },
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
    window::{Monitor, PrimaryWindow, RawHandleWrapper, WindowPosition},
};
use wgpu::{SurfaceColorSpace as Space, TextureFormat as Format};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Output {
    format: Format,
    space: Space,
    entry: Option<&'static str>,
    status: DisplayOutput,
}

const OUTPUTS: [Output; 3] = [
    Output {
        format: Format::Rgba16Float,
        space: Space::ExtendedSrgbLinear,
        entry: None,
        status: DisplayOutput::ScRgb,
    },
    Output {
        format: Format::Rgba16Float,
        space: Space::ExtendedSrgb,
        entry: Some("extended_srgb"),
        status: DisplayOutput::ExtendedSrgb,
    },
    Output {
        format: Format::Rgb10a2Unorm,
        space: Space::Bt2100Pq,
        entry: Some("bt2100_pq"),
        status: DisplayOutput::Pq,
    },
];

fn choose(caps: &wgpu::SurfaceCapabilities, display: wgpu::DisplayHdrInfo) -> Option<Output> {
    let headroom = display.headroom.and_then(|h| h.potential.or(h.current));
    if headroom
        .map(|h| h > 1.)
        .or_else(|| display.coarse.and_then(|c| c.high_dynamic_range))
        == Some(false)
    {
        return None;
    }
    OUTPUTS.into_iter().find(|o| {
        caps.color_spaces(o.format)
            .contains(o.space.to_color_spaces().unwrap())
    })
}

#[derive(Resource, Default)]
struct Request {
    hdr: bool,
    managed_sdr: bool,
    monitor: Option<Entity>,
    status: DisplayStatus,
    previous_miss: Option<DrawableMiss>,
    #[cfg(test)]
    simulate_miss: Option<DrawableMiss>,
}

impl Request {
    fn frame(&self, surface: &wgpu::Surface<'_>) -> wgpu::CurrentSurfaceTexture {
        #[cfg(test)]
        match self.simulate_miss {
            Some(DrawableMiss::Occluded) => return wgpu::CurrentSurfaceTexture::Occluded,
            Some(DrawableMiss::Timeout) => return wgpu::CurrentSurfaceTexture::Timeout,
            None => {}
        }
        surface.get_current_texture()
    }

    fn enabled(&self) -> bool {
        self.hdr || self.managed_sdr
    }
    fn output(
        &self,
        caps: &wgpu::SurfaceCapabilities,
        display: wgpu::DisplayHdrInfo,
    ) -> Option<Output> {
        if self.hdr {
            if let Some(output) = choose(caps, display) {
                return Some(output);
            }
        }
        // Match Bevy's preference for an sRGB surface. If none is offered,
        // let Bevy negotiate its ordinary SDR fallback.
        if !self.managed_sdr {
            return None;
        }
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, Format::Rgba8UnormSrgb | Format::Bgra8UnormSrgb))?;
        Some(Output {
            format,
            space: Space::Auto,
            entry: None,
            status: DisplayOutput::ManagedSdr,
        })
    }
}

fn extract(
    mut request: ResMut<Request>,
    args: Extract<Res<BevyZeroverseConfig>>,
    status: Extract<Res<DisplayStatus>>,
    windows: Extract<Query<&Window, With<PrimaryWindow>>>,
    monitors: Extract<Query<(Entity, &Monitor)>>,
) {
    request.hdr =
        args.hdr && args.render_mode == crate::render::RenderMode::Color && !args.room_schematic;
    request.managed_sdr = cfg!(target_os = "macos") && args.kiosk && !args.headless;
    if status.is_changed() {
        request.status = (**status).clone();
    }
    // This is the one rendezvous between consecutive main and render
    // updates. Reporting directly from acquire can overwrite an unread
    // miss when a slow render and the next fast retry straddle extraction.
    if let Some(miss) = request.previous_miss.take() {
        request.status.missed(miss);
    }
    if !request.enabled() {
        return;
    }
    if let Ok(window) = windows.single() {
        let WindowPosition::At(top_left) = window.position else {
            return;
        };
        let center = top_left + window.resolution.physical_size().as_ivec2() / 2;
        request.monitor = monitors
            .iter()
            .find(|(_, m)| {
                let pos = center - m.physical_position;
                pos.min_element() >= 0 && pos.cmplt(m.physical_size().as_ivec2()).all()
            })
            .map(|(entity, _)| entity);
    }
}

// WebGPU objects on an atomics-enabled browser build are thread-affine.
#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
type SurfaceState<'w> = ResMut<'w, State>;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
type SurfaceState<'w> = NonSendMut<'w, State>;
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    derive(Resource)
)]
#[derive(Default)]
struct State {
    attempted: Option<(Entity, Option<Entity>, bool)>,
    pending: bool,
    owner: Option<Owner>,
}

struct Owner {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    transfer: Option<Transfer>,
    output: Option<wgpu::TextureView>,
    timeouts: u8,
    headroom_read: Option<bevy::platform::time::Instant>,
    // Last to drop: keeps the raw window alive through surface destruction.
    handle: RawHandleWrapper,
}

pub(super) fn install(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    render.world_mut().init_non_send::<State>();
    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
    render.init_resource::<State>();
    render
        .init_resource::<Request>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Render,
            handoff
                .in_set(RenderSystems::PrepareViews)
                .before(cleanup_view_targets_for_resize)
                .before(create_surfaces),
        )
        .add_systems(
            Render,
            acquire
                .in_set(RenderSystems::PrepareViews)
                .after(handoff)
                .after(cleanup_view_targets_for_resize)
                .after(clear_view_attachments)
                .before(create_surfaces)
                .before(prepare_windows),
        )
        .add_systems(RenderGraph, encode.in_set(RenderGraphSystems::Finish));
}

fn clear_frame(window: &mut ExtractedWindow) {
    window.swap_chain_texture_view = None;
    window.swap_chain_texture = None;
    window.swap_chain_texture_format = None;
    window.swap_chain_texture_view_format = None;
}

fn handoff(
    mut commands: Commands,
    request: Res<Request>,
    mut state: SurfaceState,
    mut windows: Query<(Entity, &mut ExtractedWindow), With<PrimaryWindow>>,
) {
    let Ok((entity, mut window)) = windows.single_mut() else {
        if state.attempted.is_some() {
            *state = State::default();
            request.status.report(DisplayOutput::Pending);
        }
        return;
    };
    let desired = request
        .enabled()
        .then_some((entity, request.monitor, request.hdr));
    if desired == state.attempted {
        return;
    }
    let previous = state.attempted;
    state.attempted = desired;
    state.pending = request.enabled();
    request.status.report(DisplayOutput::Pending);
    // A rejected probe is already presenting through Bevy's SDR surface.
    if desired.is_none() && state.owner.is_none() {
        return;
    }
    clear_frame(&mut window);
    // Release Bevy's cached window ViewTargets before configure.
    window.size_changed = true;
    // Reconfigure the existing layer for a monitor or color-space change.
    // Creating a surface from the NSView again can attach another sublayer.
    if previous.is_none_or(|p| p.0 != entity) {
        state.owner = None;
    } else if !state.pending {
        if let Some(owner) = state.owner.take() {
            commands.entity(entity).insert(owner.handle);
        }
    }
    commands.entity(entity).remove::<SurfaceData>();
}

fn configure(
    device: &RenderDevice,
    surface: &wgpu::Surface<'_>,
    config: &wgpu::SurfaceConfiguration,
) {
    device.configure_surface(surface, config);
    // wgpu-hal 30 disables CAMetalLayer's timeout on *every* configure
    // and ignores the acquire timeout. Restore Metal's bounded wait before
    // asking for a drawable, including after resize and Outdated recovery.
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the live surface and its layer remain owned by wgpu. We
        // only change the layer's timeout policy, on the window thread, with
        // no acquired frame. Release both guards before calling wgpu again.
        if let Some(metal) = unsafe { surface.as_hal::<wgpu::hal::api::Metal>() } {
            metal
                .render_layer()
                .lock()
                .setAllowsNextDrawableTimeout(true);
        }
    }
}

fn window_requested(sorted: &SortedCameras, window: Entity) -> bool {
    sorted.0.iter().any(|c| {
        matches!(&c.target, Some(bevy::camera::NormalizedRenderTarget::Window(w)) if w.entity() == window)
            && matches!(c.output_mode, bevy::camera::CameraOutputMode::Write { .. })
    })
}

#[allow(clippy::too_many_arguments)] // Window, wgpu device and optional screenshot are separate Bevy resources.
fn acquire(
    mut commands: Commands,
    shots: Res<super::screenshot::Shots>,
    mut request: ResMut<Request>,
    mut state: SurfaceState,
    sorted: Res<SortedCameras>,
    mut windows: Query<
        (
            Entity,
            &MainEntity,
            &mut ExtractedWindow,
            Option<&RawHandleWrapper>,
        ),
        With<PrimaryWindow>,
    >,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    _main_thread: bevy::ecs::system::NonSendMarker,
    instance: Res<RenderInstance>,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
) {
    if !request.enabled() {
        return;
    }
    let Ok((entity, main, mut window, handle)) = windows.single_mut() else {
        return;
    };
    if state.pending {
        let had_owner = state.owner.is_some();
        let (surface, handle) = if let Some(owner) = state.owner.take() {
            (Some(owner.surface), owner.handle)
        } else if let Some(handle) = handle {
            let target = wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(handle.get_display_handle()),
                raw_window_handle: handle.get_window_handle(),
            };
            // SAFETY: the render-world handle is cloned into Owner until after the
            // surface drops. This system runs on the window thread like Bevy's.
            (
                unsafe { instance.create_surface_unsafe(target) }.ok(),
                handle.clone(),
            )
        } else {
            return;
        };
        state.pending = false;
        let owner = surface.and_then(|surface| {
            let caps = surface.get_capabilities(&adapter);
            let display = surface.display_hdr_info(&adapter);
            let headroom = display.headroom;
            let output = request.output(&caps, display)?;
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: output.format,
                color_space: output.space,
                width: window.physical_width,
                height: window.physical_height,
                present_mode: present_mode(window.present_mode),
                desired_maximum_frame_latency: window
                    .desired_maximum_frame_latency
                    .map_or(2, |v| v.get()),
                alpha_mode: caps
                    .alpha_modes
                    .first()
                    .copied()
                    .unwrap_or(wgpu::CompositeAlphaMode::Auto),
                view_formats: vec![],
            };
            let transfer = output.entry.map(|entry| {
                Transfer::new(
                    device.wgpu_device(),
                    [config.width, config.height],
                    config.format,
                    entry,
                )
            });
            configure(&device, &surface, &config);
            request.status.report(output.status);
            let headroom_read = headroom.filter(|_| request.status.active()).map(|h| {
                request.status.update_headroom(h.current);
                bevy::platform::time::Instant::now()
            });
            info!("Studio window {:?} / {:?}", output.format, output.space);
            Some(Owner {
                headroom_read,
                surface,
                config,
                transfer,
                output: None,
                timeouts: 0,
                handle: handle.clone(),
            })
        });
        if owner.is_some() {
            // Exactly one swapchain owner. Bevy still extracts and presents this window.
            commands.entity(entity).remove::<RawHandleWrapper>();
        } else {
            if had_owner {
                commands.entity(entity).insert(handle);
            }
            request.status.report(DisplayOutput::Sdr);
            info!("Studio using the standard SDR surface");
        }
        state.owner = owner;
    }
    let Some(owner) = &mut state.owner else {
        return;
    };
    let size = [window.physical_width, window.physical_height];
    if size != [owner.config.width, owner.config.height] || window.present_mode_changed {
        clear_frame(&mut window);
        owner.output = None;
        owner.timeouts = 0;
        [owner.config.width, owner.config.height] = size;
        owner.config.present_mode = present_mode(window.present_mode);
        configure(&device, &owner.surface, &owner.config);
        if let Some(t) = &mut owner.transfer {
            t.resize(device.wgpu_device(), size);
        }
    }
    if window.swap_chain_texture.is_some()
        || (!window.needs_initial_present && !window_requested(&sorted, main.id()))
    {
        return;
    }
    // Apple's available EDR changes with brightness, power and the active
    // monitor. Only revisit live HDR windows that report panel headroom.
    if let Some(last) = &mut owner.headroom_read {
        if last.elapsed() >= std::time::Duration::from_millis(500) {
            *last = bevy::platform::time::Instant::now();
            let display = owner.surface.display_hdr_info(&adapter);
            request
                .status
                .update_headroom(display.headroom.and_then(|h| h.current));
        }
    }
    owner.output = None;
    let frame = match request.frame(&owner.surface) {
        wgpu::CurrentSurfaceTexture::Success(frame)
        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
            owner.timeouts = 0;
            frame
        }
        wgpu::CurrentSurfaceTexture::Timeout => {
            request.previous_miss = Some(DrawableMiss::Timeout);
            clear_frame(&mut window);
            // Allow transient backpressure to clear. If a visible kiosk
            // exhausts consecutive drawable waits, re-arm the existing
            // layer once. Do not add another sublayer to the NSView or
            // repeatedly drain the device while a display is unavailable.
            owner.timeouts = owner.timeouts.saturating_add(1);
            if request.managed_sdr && owner.timeouts == 3 {
                warn!("Kiosk drawable timed out three times, reconfiguring the window surface");
                configure(&device, &owner.surface, &owner.config);
            }
            return;
        }
        wgpu::CurrentSurfaceTexture::Occluded => {
            owner.timeouts = 0;
            request.previous_miss = Some(DrawableMiss::Occluded);
            clear_frame(&mut window);
            return;
        }
        wgpu::CurrentSurfaceTexture::Outdated => {
            owner.timeouts = 0;
            request.previous_miss = Some(DrawableMiss::Timeout);
            clear_frame(&mut window);
            configure(&device, &owner.surface, &owner.config);
            return;
        }
        error => {
            warn!("Studio surface unavailable ({error:?}), returning to standard SDR");
            let owner = state.owner.take().unwrap();
            commands.entity(entity).insert(owner.handle);
            clear_frame(&mut window);
            request.status.report(DisplayOutput::Sdr);
            return;
        }
    };
    let composite = matches!(
        owner.config.color_space,
        Space::ExtendedSrgb | Space::Bt2100Pq
    ) || shots.pending();
    if !composite {
        owner.transfer = None;
    }
    if composite && owner.transfer.is_none() {
        owner.transfer = Some(Transfer::new(
            device.wgpu_device(),
            size,
            owner.config.format,
            "linear_copy",
        ));
    }
    let output = frame.texture.create_view(&Default::default());
    window.swap_chain_texture_view = Some(
        if let Some(t) = owner.transfer.as_ref().filter(|_| composite) {
            owner.output = Some(output);
            t.view.clone()
        } else {
            output.into()
        },
    );
    window.swap_chain_texture_view_format = Some(Transfer::source_format(owner.config.format));
    window.swap_chain_texture_format = Some(owner.config.format);
    window.swap_chain_texture = Some(frame.into());
}

fn present_mode(mode: bevy::window::PresentMode) -> wgpu::PresentMode {
    // These two wgpu policies include adapter-specific, supported fallbacks.
    match mode {
        bevy::window::PresentMode::Immediate
        | bevy::window::PresentMode::Mailbox
        | bevy::window::PresentMode::AutoNoVsync => wgpu::PresentMode::AutoNoVsync,
        _ => wgpu::PresentMode::AutoVsync,
    }
}

fn encode(
    mut state: SurfaceState,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    shots: Res<super::screenshot::Shots>,
    windows: Query<(&MainEntity, &ExtractedWindow), With<PrimaryWindow>>,
    views: Query<(&ViewTarget, &ExtractedCamera)>,
) {
    let Some(owner) = &mut state.owner else {
        return;
    };
    if let (Some(transfer), Some(output)) = (&owner.transfer, &owner.output) {
        // A pipeline still compiling can leave an acquired frame unwritten.
        // Bevy retains that drawable for the next update. Keep its transfer
        // destination too, and never encode stale colors or a stale screenshot.
        let Ok((id, window)) = windows.single() else {
            return;
        };
        if !window.needs_initial_present && !views.iter().any(|(target, camera)| {
            matches!(&camera.target, Some(bevy::camera::NormalizedRenderTarget::Window(w)) if w.entity() == id.id())
                && target.needs_present()
        }) {
            return;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Studio display transfer"),
        });
        transfer.encode(&mut encoder, output);
        queue.submit([encoder.finish()]);
        owner.output = None;
        super::screenshot::read(&shots, &device, &queue, transfer.view.texture());
    }
}

#[cfg(all(test, feature = "viewer", target_os = "linux"))]
mod window_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_window_prefers_supported_hdr_and_falls_back_to_native_srgb() {
        let mut caps = wgpu::SurfaceCapabilities {
            formats: vec![
                Format::Bgra8Unorm,
                Format::Bgra8UnormSrgb,
                Format::Rgba16Float,
            ],
            ..default()
        };
        let mut request = Request {
            hdr: true,
            managed_sdr: true,
            ..default()
        };
        let sdr = request.output(&caps, default()).unwrap();
        assert_eq!(sdr.format, Format::Bgra8UnormSrgb);
        assert_eq!(sdr.status, DisplayOutput::ManagedSdr);
        assert_eq!(sdr.entry, None);
        request.status.report(sdr.status);
        assert!(!request.status.active());
        caps.format_capabilities
            .push(wgpu::SurfaceFormatCapabilities {
                format: Format::Rgba16Float,
                color_spaces: Space::ExtendedSrgbLinear.to_color_spaces().unwrap(),
            });
        assert_eq!(request.output(&caps, default()), Some(OUTPUTS[0]));
        request.hdr = false;
        assert_eq!(request.output(&caps, default()), Some(sdr));
        caps.formats = vec![Format::Bgra8Unorm];
        assert!(request.output(&caps, default()).is_none());
        request.managed_sdr = false;
        assert!(!request.enabled());
    }

    #[test]
    fn only_writing_the_actual_window_requests_a_drawable() {
        use bevy::{
            camera::{CameraOutputMode, NormalizedRenderTarget},
            render::camera::SortedCamera,
            window::WindowRef,
        };
        let mut world = World::new();
        let a = world.spawn_empty().id();
        let b = world.spawn_empty().id();
        let mut cameras = SortedCameras(vec![SortedCamera {
            entity: b,
            order: 0,
            target: None,
            output_mode: CameraOutputMode::default(),
        }]);
        assert!(!window_requested(&cameras, a));
        cameras.0[0].target = Some(NormalizedRenderTarget::Window(
            WindowRef::Primary.normalize(Some(a)).unwrap(),
        ));
        assert!(!window_requested(&cameras, b));
        assert!(window_requested(&cameras, a));
        cameras.0[0].output_mode = CameraOutputMode::Skip;
        assert!(!window_requested(&cameras, a));
    }

    #[test]
    fn output_requires_a_supported_format_color_space_pair_and_display_headroom() {
        let mut caps = wgpu::SurfaceCapabilities::default();
        let mut display = wgpu::DisplayHdrInfo::default();
        assert_eq!(choose(&caps, display.clone()), None);
        for option in OUTPUTS.into_iter().rev() {
            caps.format_capabilities.insert(
                0,
                wgpu::SurfaceFormatCapabilities {
                    format: option.format,
                    color_spaces: option.space.to_color_spaces().unwrap(),
                },
            );
            assert_eq!(choose(&caps, display.clone()), Some(option));
        }
        display.coarse = Some(wgpu::DisplayCoarseRange {
            high_dynamic_range: Some(false),
            ..default()
        });
        assert_eq!(choose(&caps, display.clone()), None);
        display.headroom = Some(wgpu::DisplayHeadroom {
            current: Some(1.),
            potential: Some(2.4),
            reference: None,
        });
        assert_eq!(choose(&caps, display), Some(OUTPUTS[0]));
    }
}
