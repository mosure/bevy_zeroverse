//! Compare actual window pixels while a requested room cannot draw yet.
use super::*;
use crate::{
    app::{
        editor::{
            model::{EditorState, Page},
            Action, Actions,
        },
        CameraGridSource, KioskPlayback, MaterialGridCameraMarker,
    },
    scene::{
        capture_ready::{SceneCaptureReadyUpdate, SceneCaptureViews},
        procedural_indoor::{layout::IndoorManifest, IndoorQuality},
    },
};

#[derive(Default, Resource)]
struct Handoff {
    old: Option<AssetId<Image>>,
    pending: bool,
    held: Option<(Vec<u8>, Vec<u8>)>,
    released: bool,
}

fn check_pixels(
    shot: On<ScreenshotCaptured>,
    mut state: ResMut<Handoff>,
    mut actions: ResMut<Actions>,
    mut views: ResMut<SceneCaptureViews>,
    mut exit: MessageWriter<AppExit>,
) {
    // The final callback can run just before the last PostUpdate.
    state.pending = state.released;
    let image = &shot.image;
    let size = image.size().as_usizevec2();
    let data = image.data.as_ref().unwrap();
    let mut controls = Vec::new();
    let mut tile = Vec::new();
    for row in data
        .chunks_exact(size.x * 4)
        .skip(size.y / 3)
        .take(size.y / 3)
    {
        controls.extend_from_slice(&row[..size.x]);
        tile.extend_from_slice(&row[2 * size.x..3 * size.x]);
    }
    let green = tile.as_chunks::<4>().0.iter().map(|pixel| pixel[1]);
    assert!(
        green.clone().max().unwrap() - green.min().unwrap() > 15,
        "empty preview"
    );
    if let Some((old_controls, old_tile)) = &state.held {
        if state.released {
            assert!(tile != *old_tile, "successor never reached the screen");
            exit.write(AppExit::Success);
        } else {
            assert_eq!(
                tile.iter().zip(old_tile).filter(|(a, b)| a != b).count(),
                0,
                "changed unready image"
            );
            assert!(controls != *old_controls, "controls stopped rendering");
            *views = SceneCaptureViews::all();
            state.released = true;
        }
    } else {
        state.held = Some((controls, tile));
        actions.0.push(Action::Page(Page::Cameras));
    }
}

#[allow(clippy::too_many_arguments)]
fn advance(
    time: Res<Time<Real>>,
    room: Option<Res<IndoorManifest>>,
    playback: Res<KioskPlayback>,
    mut editor: ResMut<EditorState>,
    grid: Query<&Camera, With<MaterialGridCameraMarker>>,
    tiles: Query<&ImageNode, With<CameraGridSource>>,
    labels: Query<&Text>,
    mut actions: ResMut<Actions>,
    mut state: ResMut<Handoff>,
    mut views: ResMut<SceneCaptureViews>,
    mut commands: Commands,
) {
    assert!(
        time.elapsed() < Duration::from_secs(90),
        "Studio handoff stalled"
    );
    let Some(room) = room else { return };
    if room.seed == 72 {
        if !playback.warming && state.old.is_none() {
            assert!(grid.single().unwrap().is_active);
            state.old = Some(tiles.single().unwrap().image.id());
            *views = SceneCaptureViews::only([usize::MAX]).unwrap();
            actions.0.push(Action::Next);
        }
        return;
    }
    assert_eq!(room.seed, 73);
    if editor.view.viewport_only {
        // Reopen only after acquisition, when the previous camera has
        // already been despawned and its pool slot could have been reused.
        assert!(playback.warming);
        assert!(!grid.single().unwrap().is_active);
        editor.view.viewport_only = false;
        return;
    }
    assert!(grid.single().unwrap().is_active);
    let tile = tiles.single().unwrap().image.id();
    if playback.warming {
        assert_eq!(playback.studio_seed, Some(72));
        assert_eq!(Some(tile), state.old);
        assert!(labels.iter().any(|t| t.0 == "SHOWING SEED  72"));
        if state.released {
            return;
        }
    } else {
        assert!(state.released);
        assert_eq!(playback.studio_seed, Some(73));
        assert_ne!(Some(tile), state.old);
        assert!(labels.iter().any(|t| t.0 == "ACTIVE SEED  73"));
    }
    if !state.pending {
        state.pending = true;
        commands
            .spawn(Screenshot::primary_window())
            .observe(check_pixels);
    }
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn studio_redraws_controls_over_the_last_qualified_image_during_next() {
    check_handoff(false);
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn opening_studio_during_a_fullscreen_handoff_keeps_the_last_picture() {
    check_handoff(true);
}

fn check_handoff(viewport_only: bool) {
    let mut cfg = presentation::parse_cli(["bevy_zeroverse", "--kiosk"]).unwrap();
    cfg.fullscreen = false;
    cfg.indoor_quality = IndoorQuality::Portable;
    cfg.indoor_seed = Some(72);
    cfg.indoor_human_density = 0.;
    cfg.width = 256.;
    cfg.height = 160.;
    cfg.ssaa_factor = 2;
    cfg.indoor_camera = Some(r#"{"motion_fraction":1,"lenses":{"probability":0}}"#.into());
    cfg.regenerate_ms = 300_000;
    let mut app = crate::app::viewer_app(None, Some(cfg));
    app.world_mut()
        .resource_mut::<EditorState>()
        .view
        .viewport_only = viewport_only;
    app.init_resource::<Handoff>().add_systems(
        PostUpdate,
        advance
            .after(SceneCaptureReadyUpdate)
            .after(bevy::ui::UiSystems::Content),
    );
    assert_eq!(app.run(), AppExit::Success);
}
