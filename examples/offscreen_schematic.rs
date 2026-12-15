#![recursion_limit = "256"]
//! Render a qualified indoor room to a directly sampleable GPU texture, without Studio.
use bevy::{
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
};
use bevy_zeroverse::{
    annotation::schematic::{gpu::*, Overlay, RenderOptions},
    app::{viewer_app, BevyZeroverseConfig},
    camera::{Playback, PlaybackMode},
    scene::{
        capture_ready::{SceneCaptureReadyPlugin, SceneCaptureState},
        ZeroverseSceneType,
    },
};

fn main() {
    let mut app = viewer_app(
        None,
        Some(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_seed: Some(76104),
            num_cameras: 2,
            width: 128.,
            height: 128.,
            headless: true,
            editor: false,
            image_copiers: false,
            playback_mode: PlaybackMode::Still,
            regenerate_ms: 0,
            ..default()
        }),
    );
    app.add_plugins((SceneCaptureReadyPlugin, SchematicCapturePlugin))
        .add_systems(
            PostUpdate,
            draw_accepted_exposure.in_set(SchematicCaptureSystems),
        )
        .run();
}

fn draw_accepted_exposure(
    state: Res<SceneCaptureState>,
    clock: Res<Playback>,
    mut source: SchematicSource,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut renderer: Local<Option<SchematicRenderer>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(ready) = state.ready() else { return };
    // In a live viewer, return here unless the panel requested this exposure.
    let exposure = source
        .capture_for(ready, 1, clock.trajectory_progress())
        .unwrap();
    let renderer =
        renderer.get_or_insert_with(|| SchematicRenderer::new(device.wgpu_device(), &queue));
    let frame = renderer
        .render(&exposure, &RenderOptions::default(), &Overlay::default())
        .unwrap();
    // Bind frame.view on this queue, or use render_to for a caller-owned destination.
    info!(
        "schematic {:?}, {} pixels/metre",
        frame.stamp, frame.projection.pixels_per_metre
    );
    exit.write(AppExit::Success);
}
