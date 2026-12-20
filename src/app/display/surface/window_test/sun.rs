use super::*;
use crate::{
    app::{studio_shadows::cascades::observe_draws, KioskSunShadows},
    render::anti_alias::PreviewAa,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Resource, Default)]
struct Comparison {
    ready_frames: usize,
    pending: bool,
    changed: Arc<AtomicUsize>,
    reference: Vec<u8>,
    shared: bool,
}

fn check_window(
    shot: On<ScreenshotCaptured>,
    mut comparison: ResMut<Comparison>,
    mut policy: ResMut<KioskSunShadows>,
    mut exit: MessageWriter<AppExit>,
) {
    verify_image(&shot.image);
    let bytes = shot.image.data.as_ref().unwrap();
    let reused = comparison.changed.swap(0, Ordering::Relaxed);
    if comparison.reference.is_empty() {
        assert_eq!(reused, 0);
        comparison.reference.clone_from(bytes);
        *policy = KioskSunShadows::Shared;
    } else {
        let reference = &comparison.reference;
        assert_eq!(bytes.len(), reference.len());
        // Shifting the map by integral texels can change rasterization
        // rounding on a triangle edge. Check both average and tail error.
        let mut total = 0u64;
        let mut changed = 0;
        for (a, b) in reference.iter().zip(bytes) {
            let delta = a.abs_diff(*b);
            total += u64::from(delta);
            changed += usize::from(delta > 4);
        }
        eprintln!("Shadow pass sharing {policy:?} altered {changed} channels over four values, total delta {total}, {reused} reused views");
        assert!(total < bytes.len() as u64 / 20 && changed < bytes.len() / 1000);
        if comparison.shared {
            assert_eq!(reused, 0);
            exit.write(AppExit::Success);
            return;
        }
        assert!(reused > 0, "reference accidentally compared with itself");
        comparison.shared = true;
        *policy = KioskSunShadows::PerFace;
    }
    comparison.ready_frames = 0;
    comparison.pending = false;
}

#[test]
#[ignore = "requires its own X11 connection and wgpu adapter"]
fn fisheye_sun_shadows_reuse_draws_and_restore_independent_output() {
    let mut cfg = presentation::parse_cli([
        "bevy_zeroverse",
        "--kiosk",
        "--indoor-seed",
        "503",
        "--playback-speed",
        "0",
    ])
    .unwrap();
    cfg.fullscreen = false;
    cfg.width = 576.;
    cfg.height = 384.;
    cfg.ssaa_factor = 1;
    cfg.preview_aa = PreviewAa::Off;
    cfg.regenerate_ms = 300_000;
    let mut app = crate::app::viewer_app(None, Some(cfg));
    let changed = observe_draws(app.sub_app_mut(RenderApp));
    app.insert_resource(KioskSunShadows::PerFace)
        .insert_resource(Comparison {
            changed,
            ..default()
        })
        .add_systems(
            PostUpdate,
            |mut comparison: ResMut<Comparison>,
             time: Res<Time<Real>>,
             ready: Res<SceneCaptureState>,
             mut commands: Commands| {
                assert!(
                    time.elapsed() < Duration::from_secs(120),
                    "no stable kiosk image"
                );
                if comparison.pending || ready.ready().is_none() {
                    return;
                }
                comparison.ready_frames += 1;
                if comparison.ready_frames == 12 {
                    comparison.pending = true;
                    comparison.changed.store(0, Ordering::Relaxed);
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(check_window);
                }
            },
        );
    assert_eq!(app.run(), AppExit::Success);
}
