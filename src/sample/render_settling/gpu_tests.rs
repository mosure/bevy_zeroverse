//! Observe actual Core3d camera passes while a required GPU image is unavailable.
use super::*;
use crate::{headless, io::channels};
use bevy::{
    core_pipeline::schedule::Core3d,
    render::{
        pipelined_rendering::RenderExtractApp, render_asset::RenderAssets, renderer::CurrentView,
        texture::GpuImage,
    },
};
use std::time::{Duration, Instant};

#[derive(Resource)]
struct DelayedUpload {
    image: Option<AssetId<Image>>,
    withheld: Option<GpuImage>,
    waiting_ticks: u32,
    premature_draws: u32,
    resident_draws: u32,
}

const WAIT_TICKS: u32 = 8;

fn delay_upload(
    mut delay: ResMut<DelayedUpload>,
    mut images: ResMut<RenderAssets<GpuImage>>,
    cameras: Query<&ExtractedCamera>,
) {
    if cameras.is_empty() {
        return;
    }
    let Some(target) = cameras.iter().find_map(|c| match &c.target {
        Some(NormalizedRenderTarget::Image(target)) => Some(target.handle.id()),
        _ => None,
    }) else {
        return;
    };
    let image = *delay.image.get_or_insert(target);
    if delay.waiting_ticks == WAIT_TICKS {
        if let Some(upload) = delay.withheld.take() {
            images.insert(image, upload);
        }
    } else {
        if delay.withheld.is_none() {
            delay.withheld = images.remove(image);
        }
        delay.waiting_ticks += u32::from(delay.withheld.is_some());
    }
}

fn count_draw(
    view: Res<CurrentView>,
    cameras: Query<(), With<ExtractedCamera>>,
    mut delay: ResMut<DelayedUpload>,
) {
    if cameras.contains(view.0) {
        if delay.withheld.is_some() {
            delay.premature_draws += 1;
        } else {
            delay.resident_draws += 1;
        }
    }
}

#[test]
#[ignore = "requires a native Vulkan adapter; run in isolation"]
fn static_captures_wait_for_uploads_and_match_fully_warmed_views() {
    bevy::app::TaskPoolOptions::with_num_threads(2).create_default_pools();
    headless::setup_globals(Some(env!("CARGO_MANIFEST_DIR").into()));
    for generator in [
        ZeroverseSceneType::CornellCube,
        ZeroverseSceneType::Object,
        ZeroverseSceneType::Room,
        ZeroverseSceneType::SemanticRoom,
    ] {
        qualify(generator);
    }
}

fn qualify(generator: ZeroverseSceneType) {
    let config = BevyZeroverseConfig {
        headless: true,
        image_copiers: true,
        editor: false,
        keybinds: false,
        scene_type: generator.clone(),
        width: 96.,
        height: 64.,
        num_cameras: 2,
        playback_mode: PlaybackMode::Still,
        playback_steps: 1,
        ssaa_factor: 1,
        render_mode: RenderMode::Color,
        render_modes: vec![RenderMode::Color],
        ..default()
    };
    let mut app = headless::create_app(None, Some(config.clone()), false);
    app.finish();
    // Keep the render world directly inspectable after its actual camera passes.
    app.remove_sub_app(RenderExtractApp);
    app.cleanup();
    let render = app.sub_app_mut(RenderApp);
    render.insert_resource(DelayedUpload {
        image: None,
        withheld: None,
        waiting_ticks: 0,
        premature_draws: 0,
        resident_draws: 0,
    });
    render.add_systems(RenderGraph, delay_upload.in_set(RenderGraphSystems::Begin));
    render.add_systems(Core3d, count_draw);
    app.world_mut()
        .write_message(crate::scene::RegenerateSceneEvent);
    let cold = capture(&mut app, &config);
    let delay = app.sub_app(RenderApp).world().resource::<DelayedUpload>();
    assert_eq!(delay.waiting_ticks, WAIT_TICKS);
    assert_eq!(delay.premature_draws, 0, "{generator:?}");
    let cold_draws = delay.resident_draws;
    assert_eq!(cold_draws, config.num_cameras as u32, "{generator:?}");

    // Run the same scene, cameras and shaders through the full legacy startup
    // and settling delays. Disarm only the fast-path token in this control.
    app.add_systems(
        PostUpdate,
        (|mut fence: ResMut<RenderSettling>| fence.prepared = None)
            .after(prepare)
            .before(super::super::sample_stream),
    );
    app.insert_resource(super::super::StartupDelay::default());
    // A completed copier suppresses its old view. Start a fresh capture epoch
    // on the same textures so the reference actually draws every warm-up.
    let world = app.world_mut();
    for mut copier in world.query::<&mut ImageCopier>().iter_mut(world) {
        *copier = copier.recycled().unwrap();
    }
    app.sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<DelayedUpload>()
        .waiting_ticks = 0;
    let warmed = capture(&mut app, &config);
    let delay = app.sub_app(RenderApp).world().resource::<DelayedUpload>();
    let warm_draws = delay.resident_draws - cold_draws;
    eprintln!("{generator:?}: {WAIT_TICKS} unavailable ticks per capture, {} premature draws, {cold_draws} qualified vs {warm_draws} conservative resident draws", delay.premature_draws);
    assert_eq!(delay.waiting_ticks, WAIT_TICKS);
    assert_eq!(delay.premature_draws, 0, "{generator:?}");
    assert!(warm_draws >= 64 * config.num_cameras as u32);
    assert_eq!(cold.views.len(), config.num_cameras);
    assert_eq!(cold.views.len(), warmed.views.len());
    for (a, b) in cold.views.iter().zip(&warmed.views) {
        assert_eq!(a.world_from_view, b.world_from_view);
        assert_eq!(a.calibration, b.calibration);
        assert_eq!(a.color.len(), 96 * 64 * 16);
        assert!(a.color.iter().any(|&b| b != 0));
        assert!(
            a.color == b.color,
            "{generator:?} cold and settled RGB differ"
        );
    }
}

fn capture(app: &mut App, config: &BevyZeroverseConfig) -> crate::sample::Sample {
    let mut sampler = SamplerState::from_config(config);
    sampler.regenerate_scene = false;
    app.insert_resource(sampler);
    let started = Instant::now();
    loop {
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "capture stalled: {:?}",
            app.world().resource::<CaptureReadiness>()
        );
        headless::update_capture(app);
        if let Some(error) = crate::sample::failure::take_capture_failure(app.world_mut()) {
            panic!("unexpected capture failure: {error}");
        }
        if let Ok(sample) = channels::sample_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .try_recv()
        {
            return sample;
        }
    }
}
