//! Native fixtures use the ordinary dataset sampler and lossless attachments.
use super::super::{
    indoor_generation_pending,
    layout::{IndoorLayout, IndoorManifest},
};
use crate::{
    app::BevyZeroverseConfig,
    camera::{
        CaptureCameraIndex, ExtrinsicsSampler, ExtrinsicsSamplerType, LookingAtSampler,
        PerspectiveSampler, TrajectorySampler, ZeroverseCamera,
    },
    headless::{create_app, setup_globals},
    render::RenderMode,
    sample::{CaptureFailure, Sample, SamplerState},
    scene::RegenerateSceneEvent,
};
use bevy::prelude::*;
use std::time::{Duration, Instant};

mod camera_independence;
mod chairs;
mod checkout;
mod desk_fan;
mod dynamic_preset;
mod elevator;
mod laundry;
mod locker;
mod office_lights;
mod screens;
mod tabletop;
mod washer;

/// Two synchronized cameras for independent depth and colour checks.
pub(in crate::scene::procedural_indoor) fn camera_config(
    seed: u64,
    layout: IndoorLayout,
) -> BevyZeroverseConfig {
    use crate::{
        render::{depth::DepthFormat, glass::AnnotationGlass},
        scene::ZeroverseSceneType,
    };
    BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 448.,
        height: 320.,
        playback_steps: 1,
        render_modes: vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic],
        annotation_glass: AnnotationGlass::Through,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    }
}

// The native headless sampler has one process-wide output channel.
pub(in crate::scene::procedural_indoor) static SAMPLER: std::sync::Mutex<()> =
    std::sync::Mutex::new(());

pub(in crate::scene::procedural_indoor) fn load(cfg: BevyZeroverseConfig) -> (App, IndoorManifest) {
    setup_globals(None);
    let mut app = create_app(None, Some(cfg), false);
    app.finish();
    app.cleanup();
    for _ in 0..4 {
        app.update();
    }
    let scene = regenerate(&mut app);
    (app, scene)
}

fn regenerate(app: &mut App) -> IndoorManifest {
    app.world_mut().write_message(RegenerateSceneEvent);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(180);
    let mut updates = 0;
    loop {
        app.update();
        updates += 1;
        assert!(
            app.world().resource::<CaptureFailure>().0.is_none(),
            "{:?}",
            app.world().resource::<CaptureFailure>().0
        );
        if !indoor_generation_pending(app.world()) {
            if let Some(s) = app.world().get_resource::<IndoorManifest>() {
                eprintln!(
                    "ROOM_LOAD seed={} updates={updates} seconds={:.3}",
                    s.seed,
                    started.elapsed().as_secs_f64()
                );
                break s.clone();
            }
        }
        assert!(Instant::now() < deadline, "room load timed out");
        // This test aims the camera before enabling the sampler and its
        // normal CPU wait. Both native jobs run independently. Avoid replaying
        // the entire render app while they work, especially on software Vulkan.
        // Leave the result in the job for the ordinary ECS readiness checks.
        #[cfg(feature = "multi_threaded")]
        {
            let until = (Instant::now() + Duration::from_secs(1)).min(deadline);
            if let Some(cpu) = app
                .world()
                .get_resource::<super::super::lighting::PendingLighting>()
            {
                while Instant::now() < until && !cpu.task.is_finished() {
                    std::thread::sleep(Duration::from_millis(2));
                }
                continue;
            }
            if let Some(mut pending) = app
                .world_mut()
                .get_resource_mut::<super::super::PendingIndoor>()
            {
                if let Some(job) = &mut pending.task {
                    while Instant::now() < until && !job.is_ready() {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    continue;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

pub(in crate::scene::procedural_indoor) fn aim(app: &mut App, shots: &[(Vec3, Vec3)], fov: f32) {
    let world = app.world_mut();
    for (index, mut c, projection) in world
        .query::<(
            &CaptureCameraIndex,
            &mut ZeroverseCamera,
            Option<&mut Projection>,
        )>()
        .iter_mut(world)
    {
        if let Some(&(eye, target)) = shots.get(index.0) {
            c.perspective_sampler = PerspectiveSampler::exact(fov);
            if let Some(mut p) = projection {
                if let Projection::Perspective(p) = &mut *p {
                    p.fov = fov.to_radians();
                }
            }
            c.trajectory = TrajectorySampler::Static {
                start: ExtrinsicsSampler {
                    position: ExtrinsicsSamplerType::Transform(Transform::from_translation(eye)),
                    looking_at: LookingAtSampler::Exact(target),
                    ..default()
                },
            };
        }
    }
}

pub(in crate::scene::procedural_indoor) fn capture(
    app: &mut App,
    timesteps: Vec<f32>,
    modes: Vec<RenderMode>,
) -> Sample {
    capture_from(app, 0., timesteps, modes)
}

pub(in crate::scene::procedural_indoor) fn capture_from(
    app: &mut App,
    start_progress: f32,
    timesteps: Vec<f32>,
    modes: Vec<RenderMode>,
) -> Sample {
    let started = Instant::now();
    app.insert_resource(SamplerState {
        enabled: true,
        regenerate_scene: false,
        frames: 1,
        start_progress,
        timesteps,
        warmup_frames: 12,
        render_modes: modes,
        ..default()
    });
    loop {
        app.update();
        assert!(
            app.world().resource::<CaptureFailure>().0.is_none(),
            "{:?}",
            app.world().resource::<CaptureFailure>().0
        );
        if let Ok(s) = crate::io::channels::sample_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .try_recv()
        {
            return s;
        }
        assert!(
            started.elapsed() < Duration::from_secs(300),
            "capture timed out"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Project the installed object in the same world frame as the capture.
/// Intersect raw triangles so the check is independent of annotation acceleration.
pub(in crate::scene::procedural_indoor) fn object_depth_errors(
    scene: &IndoorManifest,
    o: &super::super::layout::IndoorObject,
    view: &crate::sample::View,
    label: &crate::render::semantic::SemanticLabel,
) -> Vec<f32> {
    use super::super::objects;
    let frame = o.transform();
    let mesh = objects::build_manifest_object(scene, o);
    let triangles: Vec<_> = mesh
        .parts
        .values()
        .flat_map(|g| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| t.map(|k| frame.transform_point(Vec3::from(g.positions[k as usize]))))
        })
        .collect();
    labeled_depth_errors(view, &triangles, label.color().to_linear().to_f32_array())
}

/// Compare the interior of one semantic class to independent world-space
/// triangle hits at the exact exported pixel centers. Errors are in metres.
pub(in crate::scene::procedural_indoor) fn labeled_depth_errors(
    view: &crate::sample::View,
    triangles: &[[Vec3; 3]],
    label: [f32; 4],
) -> Vec<f32> {
    visible_labeled_depth_errors(view, triangles, label, &[], 5)
}

/// A visible semantic label can contain several different materials.
/// Test visibility against their triangles before consulting captured depth.
pub(in crate::scene::procedural_indoor) fn visible_labeled_depth_errors(
    view: &crate::sample::View,
    triangles: &[[Vec3; 3]],
    label: [f32; 4],
    occluders: &[[Vec3; 3]],
    stride: usize,
) -> Vec<f32> {
    use super::super::envelope::ray_triangle;
    let k = view.calibration.as_ref().unwrap();
    let [w, h] = k.image_size.map(|n| n as usize);
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let dep = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
    let mut errors = Vec::new();
    let eye = world.w_axis.truncate();
    for y in (2..h - 2).step_by(stride) {
        for x in (2..w - 2).step_by(stride) {
            let i = y * w + x;
            if [i, i - 1, i + 1, i - w, i + w]
                .iter()
                .any(|&j| sem[j] != label)
            {
                continue;
            }
            let pixel = [x as f32 + 0.5, y as f32 + 0.5];
            let dir = world
                .transform_vector3(Vec3::from_array(k.unproject(pixel, 1.).unwrap()))
                .normalize();
            if let Some(dist) = triangles
                .iter()
                .filter_map(|&t| ray_triangle(eye, dir, t))
                .min_by(f32::total_cmp)
            {
                if occluders
                    .iter()
                    .any(|&t| ray_triangle(eye, dir, t).is_some_and(|d| d < dist))
                {
                    continue;
                }
                assert!(dep[i][0] > 0. && rgb[i].iter().all(|v| v.is_finite()));
                let read = Vec3::from_array(k.unproject(pixel, dep[i][0]).unwrap()).length();
                errors.push((read - dist).abs());
            }
        }
    }
    errors.sort_by(f32::total_cmp);
    errors
}

pub(in crate::scene::procedural_indoor) fn save_color_gallery(
    sample: &Sample,
    cameras: usize,
    steps: &[usize],
    output_env: &str,
) {
    let Some(path) = std::env::var_os(output_env) else {
        return;
    };
    save_color_gallery_to(sample, cameras, steps, std::path::Path::new(&path));
}

pub(in crate::scene::procedural_indoor) fn save_color_gallery_to(
    sample: &Sample,
    cameras: usize,
    steps: &[usize],
    path: &std::path::Path,
) {
    let [w, h] = sample.views[0].calibration.as_ref().unwrap().image_size;
    let mut gallery = image::RgbImage::new(steps.len() as u32 * w, cameras as u32 * h);
    for (col, &step) in steps.iter().enumerate() {
        for camera in 0..cameras {
            let view = &sample.views[step * cameras + camera];
            for (i, p) in bytemuck::cast_slice::<u8, [f32; 4]>(&view.color)
                .iter()
                .enumerate()
            {
                let rgb = std::array::from_fn(|k| {
                    (crate::render::color::linear_to_srgb(p[k]).clamp(0., 1.) * 255.).round() as u8
                });
                gallery.put_pixel(
                    col as u32 * w + i as u32 % w,
                    camera as u32 * h + i as u32 / w,
                    image::Rgb(rgb),
                );
            }
        }
    }
    gallery.save(path).unwrap();
}

mod projection_screen;
mod teaching_board;

mod window_sash;
