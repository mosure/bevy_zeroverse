//! Exercise the same owned SDR swapchain as a Metal kiosk on a software
//! adapter. Run alone on a private X server. No native EDR panel required.
use super::*;
mod controls;
mod sun;
use crate::{app::presentation, scene::capture_ready::SceneCaptureState};
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use std::time::Duration;

#[derive(Resource, Default, Debug)]
struct Sequence {
    count: usize,
    settled: usize,
    pending: bool,
    first_grid: bool,
    first_presented: bool,
    live_updates: usize,
    retries: usize,
    progress: Option<f32>,
}

// Report a miss at acquisition, before obtaining a drawable. Discarding a
// real Vulkan image without presenting it can exhaust the test swapchain.
const MISSES: [DrawableMiss; 5] = [
    DrawableMiss::Occluded,
    DrawableMiss::Occluded,
    DrawableMiss::Timeout,
    DrawableMiss::Timeout,
    DrawableMiss::Timeout,
];

fn verify_handoff(
    playback: Res<crate::app::KioskPlayback>,
    clock: Res<crate::camera::Playback>,
    grid: Query<&Camera, With<crate::app::MaterialGridCameraMarker>>,
    rig: Query<&Camera, With<crate::camera::ZeroverseCamera>>,
    mut sequence: ResMut<Sequence>,
    mut commands: Commands,
) {
    if playback.display_only {
        assert!(grid.single().unwrap().is_active);
        assert!(!rig.single().unwrap().is_active, "redundant optical draw");
        if sequence.first_grid {
            assert!(sequence.first_presented && playback.paused());
            assert_eq!(sequence.progress, Some(clock.progress));
            sequence.retries += 1;
            return;
        }
        sequence.first_grid = true;
        // The material and its pipeline must already be usable on this
        // display-only frame, before a second scene draw can hide a miss.
        commands.spawn(Screenshot::primary_window()).observe(
            |shot: On<ScreenshotCaptured>, mut sequence: ResMut<Sequence>| {
                verify_image(&shot.image);
                sequence.first_presented = true;
            },
        );
    } else if sequence.first_grid {
        assert!(rig.single().unwrap().is_active);
        sequence.live_updates += 1;
    }
    sequence.progress = Some(clock.progress);
}

const SIZES: [UVec2; 3] = [
    UVec2::new(515, 311),
    UVec2::new(413, 257),
    UVec2::new(515, 311),
];

fn resize(
    time: Res<Time<Real>>,
    ready: Res<SceneCaptureState>,
    mut sequence: ResMut<Sequence>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    mut commands: Commands,
) {
    assert!(
        time.elapsed() < Duration::from_secs(90),
        "window failed to resume at {:?}, {:?}",
        ready.stage(),
        *sequence
    );
    if !sequence.first_presented
        || sequence.retries < MISSES.len()
        || sequence.pending
        || ready.ready().is_none()
        || sequence.count == SIZES.len()
    {
        return;
    }
    let Ok(mut window) = windows.single_mut() else {
        return;
    };
    let size = SIZES[sequence.count];
    if window.resolution.physical_size() != size {
        window.resolution.set_physical_resolution(size.x, size.y);
        sequence.settled = 0;
        return;
    }
    sequence.settled += 1;
    if sequence.settled < 4 {
        return;
    }
    sequence.pending = true;
    commands.spawn(Screenshot::primary_window()).observe(check);
}

fn check(
    event: On<ScreenshotCaptured>,
    status: Res<DisplayStatus>,
    mut sequence: ResMut<Sequence>,
    mut exit: MessageWriter<AppExit>,
) {
    assert_eq!(
        status.0.output.load(std::sync::atomic::Ordering::Relaxed),
        DisplayOutput::ManagedSdr as u8
    );
    let size = SIZES[sequence.count];
    assert_eq!(event.image.size(), size);
    assert!(sequence.first_grid && sequence.live_updates >= 2);
    verify_image(&event.image);
    sequence.pending = false;
    sequence.count += 1;
    if sequence.count == SIZES.len() {
        exit.write(AppExit::Success);
    }
}

fn verify_image(image: &Image) {
    let size = image.size();
    let data = image.data.as_ref().unwrap();
    assert_eq!(data.len(), (size.x * size.y * 4) as usize);
    let pixels = data.as_chunks::<4>().0;
    assert!(pixels.iter().filter(|p| p[1] > 32).count() > pixels.len() / 20);
    // A solid clear of any brightness, including one with letterboxing,
    // must fail. Check spatial contrast in the center of the frame instead
    // of requiring the portable lighting preset to contain deep shadows.
    let row = size.x as usize;
    let (mut sum, mut squares, mut n) = (0., 0., 0.);
    for line in pixels
        .chunks_exact(row)
        .skip(size.y as usize / 4)
        .take(size.y as usize / 2)
    {
        for p in &line[row / 4..3 * row / 4] {
            let g = f64::from(p[1]);
            sum += g;
            squares += g * g;
            n += 1.;
        }
    }
    let contrast = (squares / n - (sum / n).powi(2)).sqrt();
    eprintln!("Kiosk window {size:?} center contrast {contrast}");
    assert!(contrast > 8., "missing grid image");
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn cold_daylight_window_binds_gi_before_the_first_draw_and_keeps_the_room_visible() {
    use bevy::{
        core_pipeline::schedule::Core3d, light::IrradianceVolume, pbr::RenderViewLightProbes,
        render::renderer::CurrentView,
    };
    let mut cfg = presentation::parse_cli([
        "bevy_zeroverse",
        "--kiosk",
        "--indoor-seed",
        "90107",
        "--tonemapping",
        "linear",
    ])
    .unwrap();
    cfg.fullscreen = false;
    cfg.width = 384.;
    cfg.height = 256.;
    cfg.ssaa_factor = 1;
    cfg.indoor_gi_rays = 64;
    cfg.indoor_camera = Some(r#"{"motion_fraction":1,"lenses":{"probability":0}}"#.into());
    cfg.regenerate_ms = 300_000;
    let mut app = crate::app::viewer_app(None, Some(cfg));
    #[derive(Resource, Default)]
    struct Daylight {
        first_grid: bool,
        requested: usize,
        brightness: Vec<f32>,
    }
    // This room encloses the camera in one diffuse probe. Check the actual
    // camera schedule, including the offscreen draw used for the handoff.
    app.sub_app_mut(RenderApp).add_systems(
        Core3d,
        |view: Res<CurrentView>,
         cameras: Query<Has<RenderViewLightProbes<IrradianceVolume>>, With<ExtractedCamera>>| {
            if let Ok(bound) = cameras.get(view.0) {
                assert!(bound, "optical draw without the room's lighting");
            }
        },
    );
    app.init_resource::<Daylight>().add_systems(
        PostUpdate,
        (|time: Res<Time<Real>>,
          playback: Res<crate::app::KioskPlayback>,
          mut sequence: ResMut<Daylight>,
          mut commands: Commands| {
            assert!(
                time.elapsed() < Duration::from_secs(90),
                "no live daylight frames"
            );
            sequence.first_grid |= playback.display_only;
            if !sequence.first_grid || sequence.requested >= 4 {
                return;
            }
            sequence.requested += 1;
            commands.spawn(Screenshot::primary_window()).observe(
                |shot: On<ScreenshotCaptured>,
                 mut sequence: ResMut<Daylight>,
                 mut exit: MessageWriter<AppExit>| {
                    verify_image(&shot.image);
                    // Prior to the fix only a person and isolated props
                    // survived while the lit PBR pipelines compiled.
                    let pixels = shot.image.data.as_ref().unwrap().as_chunks::<4>().0;
                    let dark = pixels
                        .iter()
                        .filter(|p| p[..3].iter().all(|&v| v <= 9))
                        .count();
                    assert!(dark < pixels.len() / 2, "room vanished");
                    let green = pixels.iter().map(|p| u64::from(p[1])).sum::<u64>();
                    sequence.brightness.push(green as f32 / pixels.len() as f32);
                    if sequence.brightness.len() == 4 {
                        // Missing wall shadows more than doubled the brightness
                        // of the handoff frame, even with AA disabled.
                        let values = &sequence.brightness;
                        assert!(
                            values.iter().all(|v| (v - values[0]).abs() < 24.),
                            "sunlight flash at handoff: {values:?}"
                        );
                        exit.write(AppExit::Success);
                    }
                },
            );
        })
        .after(bevy::camera::CameraUpdateSystems),
    );
    assert_eq!(app.run(), AppExit::Success);
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn managed_sdr_window_presents_a_cold_dynamic_room_and_survives_resizes() {
    let mut cfg = presentation::parse_cli(["bevy_zeroverse", "--kiosk"]).unwrap();
    cfg.fullscreen = false;
    cfg.indoor_quality = crate::scene::procedural_indoor::IndoorQuality::Portable;
    cfg.indoor_seed = Some(72);
    cfg.width = 320.;
    cfg.height = 200.;
    cfg.ssaa_factor = 1;
    cfg.regenerate_ms = 0;
    let mut app = crate::app::viewer_app(None, Some(cfg));
    // Reproduce an acquired but unwritten window when a compositor pipeline
    // misses a draw. The next update must still write this same destination
    // and the screenshot must contain a real frame.
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    let withheld = Arc::new(AtomicBool::new(false));
    let probe = withheld.clone();
    app.sub_app_mut(RenderApp).add_systems(
        Render,
        (move |state: Res<State>,
               window: Query<&ExtractedWindow, With<PrimaryWindow>>,
               mut sorted: ResMut<SortedCameras>| {
            if !probe.load(Ordering::Relaxed)
                && window
                    .single()
                    .is_ok_and(|w| w.physical_width == SIZES[0].x && w.swap_chain_texture.is_some())
                && state.owner.as_ref().is_some_and(|o| o.output.is_some())
            {
                sorted.0.clear();
                probe.store(true, Ordering::Relaxed);
            }
        })
        .in_set(RenderSystems::Render)
        .before(bevy::render::renderer::render_system),
    );
    app.sub_app_mut(RenderApp).add_systems(
        ExtractSchedule,
        (|mut request: ResMut<Request>,
          sequence: Extract<Res<Sequence>>,
          mut issued: Local<usize>| {
            request.managed_sdr = true;
            request.hdr = false;
            if sequence.first_presented {
                request.simulate_miss = MISSES.get(*issued).copied();
                *issued += usize::from(request.simulate_miss.is_some());
            }
        })
        .after(extract),
    );
    app.init_resource::<Sequence>()
        .add_systems(Update, resize)
        .add_systems(
            PostUpdate,
            verify_handoff.after(bevy::camera::CameraUpdateSystems),
        );
    assert_eq!(app.run(), AppExit::Success);
    assert!(withheld.load(Ordering::Relaxed));
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn automated_window_holds_an_unready_grid_and_presents_the_next_seed() {
    use crate::scene::{
        capture_ready::SceneCaptureViews, procedural_indoor::layout::IndoorManifest,
    };
    let mut cfg = presentation::parse_cli(["bevy_zeroverse", "--kiosk"]).unwrap();
    cfg.fullscreen = false;
    cfg.indoor_quality = crate::scene::procedural_indoor::IndoorQuality::Portable;
    cfg.indoor_seed = Some(72);
    cfg.indoor_human_density = 0.;
    cfg.width = 256.;
    cfg.height = 160.;
    cfg.ssaa_factor = 1;
    cfg.regenerate_ms = 300_000;
    let mut app = crate::app::viewer_app(None, Some(cfg));
    // Withhold the first optical ticket while the real app keeps updating.
    // Restoration cannot depend on the normal five-minute display timer.
    app.insert_resource(SceneCaptureViews::only([usize::MAX]).unwrap());
    app.add_systems(
        PostUpdate,
        (|time: Res<Time<Real>>,
          room: Option<Res<IndoorManifest>>,
          playback: Res<crate::app::KioskPlayback>,
          grid: Query<&Camera, With<crate::app::MaterialGridCameraMarker>>,
          mut views: ResMut<SceneCaptureViews>,
          mut skipped: Local<bool>,
          mut requested: Local<bool>,
          mut commands: Commands| {
            assert!(
                time.elapsed() < Duration::from_secs(100),
                "room transition stalled"
            );
            let Some(room) = room else { return };
            if room.seed == 72 {
                assert!(playback.warming && !grid.single().unwrap().is_active);
                if playback.skip_unready && !*skipped {
                    *skipped = true;
                    // A late ticket for 72 must not open the grid.
                    *views = SceneCaptureViews::all();
                }
            } else if !playback.warming && !*requested {
                assert!(*skipped && grid.single().unwrap().is_active);
                assert_eq!(room.seed, 73);
                *requested = true;
                commands.spawn(Screenshot::primary_window()).observe(
                    |shot: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                        verify_image(&shot.image);
                        exit.write(AppExit::Success);
                    },
                );
            }
        })
        .after(bevy::camera::CameraUpdateSystems),
    );
    assert_eq!(app.run(), AppExit::Success);
}
