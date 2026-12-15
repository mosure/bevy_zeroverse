//! Matched camera-space motion against the previous dynamic preset. Flow
//! measures imaged geometry independently of light changes and sensor noise.
use super::*;
use crate::camera::PlaybackMode;
use crate::human_motion::{HumanMotionConfig, HumanMotionEngine};
use crate::scene::procedural_indoor::{
    layout::IndoorLayout, motion::IndoorMotionConfig, reset_indoor_sequence, IndoorQuality,
};
use crate::scene::ZeroverseSceneType;

#[derive(Clone, Copy, Default)]
struct ImageMotion {
    travel: f64,
    moving: usize,
    pixels: usize,
}

#[test]
#[ignore = "matched optical flow across furnished rooms on software or hardware Vulkan"]
fn dynamic_preset_increases_visible_motion_with_stationary_cameras() {
    let _session = SAMPLER.lock().unwrap();
    use IndoorLayout::*;
    let rooms = [
        (84007, OpenOffice),
        (84001, Conference),
        (84003, Coworking),
        (84005, Cafeteria),
        (84009, LectureHall),
        (84011, Hallway),
    ];
    let old_people = HumanMotionConfig {
        engine: HumanMotionEngine::Procedural,
        fraction: 0.7,
        ..default()
    };
    let old_objects = IndoorMotionConfig {
        supported_person_fraction: 0.,
        screen_change_fraction: 0.45,
        light_change_fraction: 0.25,
        prop_pickup_fraction: 0.32,
        desk_fan_fraction: 0.5,
        window_sash_fraction: 0.22,
        operation_return_fraction: 0.4,
        projection_screen_fraction: 0.25,
        teaching_board_fraction: 0.18,
        washer_spin_fraction: 0.45,
        ..default()
    };
    let review_seed = std::env::var("ZEROVERSE_MOTION_REVIEW_SEED")
        .ok()
        .map(|s| s.parse::<u64>().unwrap());
    let views = 2;
    let steps = 9;
    let modes = |seed| {
        if review_seed == Some(seed) {
            vec![
                RenderMode::Color,
                RenderMode::Semantic,
                RenderMode::OpticalFlow,
            ]
        } else {
            vec![RenderMode::OpticalFlow]
        }
    };
    let config = |seed, layout, arm| BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        dynamic_scene: true,
        indoor_density: 0.65,
        indoor_human_density: if arm == 2 {
            crate::app::dynamics::KIOSK_DYNAMIC_PEOPLE_DENSITY
        } else {
            0.25
        },
        human_motion: (arm == 0).then(|| serde_json::to_string(&old_people).unwrap()),
        indoor_motion: (arm == 0).then(|| serde_json::to_string(&old_objects).unwrap()),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_quality: IndoorQuality::Portable,
        headless: true,
        initialize_scene: false,
        editor: false,
        gizmos: false,
        keybinds: false,
        rotation_augmentation: false,
        image_copiers: true,
        num_cameras: views,
        width: 128.,
        height: 96.,
        ssaa_factor: 1,
        playback_steps: steps,
        render_modes: modes(seed),
        ..default()
    };
    let (mut app, first) = load(config(rooms[0].0, rooms[0].1, 0));
    let mut first = Some(first);
    let mut totals = [ImageMotion::default(); 3];
    for (seed, layout) in rooms {
        let mut shots = Vec::new();
        let mut control_poses = Vec::new();
        let mut results = [ImageMotion::default(); 3];
        for (arm, result) in results.iter_mut().enumerate() {
            let scene = first.take().unwrap_or_else(|| {
                app.insert_resource(config(seed, layout, arm));
                reset_indoor_sequence(app.world_mut(), seed);
                regenerate(&mut app)
            });
            assert_eq!(scene.seed, seed);
            assert_eq!(
                scene.indoor_motion.as_ref().unwrap().policy.max_mechanisms,
                if arm == 0 { 24 } else { 48 }
            );
            if arm == 0 {
                shots = scene
                    .cameras
                    .iter()
                    .map(|c| {
                        let t = c.transform_at(0.);
                        (t.translation, t.translation + *t.forward())
                    })
                    .collect();
            }
            aim(&mut app, &shots, 72.);
            let positions = (1..steps)
                .map(|i| PlaybackMode::Smoothstep.map_progress(i as f32 / (steps - 1) as f32))
                .collect();
            let sample = capture(&mut app, positions, modes(seed));
            if review_seed == Some(seed) {
                save_motion_review(&sample, seed, arm, views);
            }
            assert_eq!(sample.views.len(), steps as usize * views);
            if arm == 0 {
                control_poses = sample.views[..views]
                    .iter()
                    .map(|v| (v.world_from_view, v.calibration.clone()))
                    .collect();
            }
            for (i, view) in sample.views.iter().enumerate() {
                let (pose, calibration) = &control_poses[i % views];
                assert_eq!(&view.world_from_view, pose);
                assert_eq!(&view.calibration, calibration);
                if i >= sample.views.len() - views {
                    continue;
                }
                let flow = rgba(&view.optical_flow);
                result.pixels += flow.len();
                for v in flow.filter(|v| v[2] == 1.) {
                    let length = v[0].hypot(v[1]);
                    assert!(length.is_finite());
                    result.travel += f64::from(length.min(24.));
                    result.moving += usize::from(length > 0.5);
                }
            }
            totals[arm].pixels += result.pixels;
            totals[arm].travel += result.travel;
            totals[arm].moving += result.moving;
        }
        eprintln!(
            "dynamic flow room {seed} {layout:?}, pixel travel {:?}, moving pixel counts {:?}",
            results.map(|m| m.travel.round()),
            results.map(|m| m.moving)
        );
    }
    let travel = totals.map(|m| m.travel / m.pixels as f64);
    let coverage = totals.map(|m| m.moving as f64 / m.pixels as f64);
    eprintln!("dynamic flow control / dynamic / kiosk, mean pixel travel {travel:?}, moving fractions {coverage:?}");
    assert!(travel[0] > 0. && travel[1] >= 2. * travel[0] && travel[2] >= 2. * travel[0]);
    assert!(coverage[1] > coverage[0] && coverage[2] > coverage[0]);
}

fn rgba(bytes: &[u8]) -> impl ExactSizeIterator<Item = [f32; 4]> + '_ {
    assert_eq!(bytes.len(), 128 * 96 * 16);
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|p| bytemuck::pod_read_unaligned(p))
}

fn save_motion_review(sample: &Sample, seed: u64, arm: usize, cameras: usize) {
    use crate::render::semantic::SemanticLabel;
    use std::collections::BTreeMap;
    let dir = std::path::PathBuf::from(format!("out/dynamic_activity/{seed}/{arm}"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut palette = BTreeMap::new();
    let key = |v: [f32; 4]| [v[0], v[1], v[2]].map(|c| (c * 255.).round() as u8);
    for label in SemanticLabel::ALL {
        palette.insert(
            key(label.color().to_linear().to_f32_array()),
            label.as_str(),
        );
    }
    let mut travel = BTreeMap::<_, f64>::new();
    std::fs::write(
        dir.join("room.json"),
        serde_json::to_vec(sample.indoor.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    for (i, view) in sample.views.iter().enumerate() {
        let mut rgb = image::RgbImage::new(128, 96);
        for (out, color) in rgb.pixels_mut().zip(rgba(&view.color)) {
            *out = image::Rgb([color[0], color[1], color[2]].map(|c| {
                (crate::render::color::linear_to_srgb(c).clamp(0., 1.) * 255.).round() as u8
            }));
        }
        rgb.save(dir.join(format!("view-{}-{:02}.png", i % cameras, i / cameras)))
            .unwrap();
        if i + cameras < sample.views.len() {
            for (f, s) in rgba(&view.optical_flow).zip(rgba(&view.semantic)) {
                if f[2] == 1. {
                    *travel
                        .entry(palette.get(&key(s)).copied().unwrap_or("unknown"))
                        .or_default() += f64::from(f[0].hypot(f[1]).min(24.));
                }
            }
        }
    }
    std::fs::write(
        dir.join("flow-by-class.json"),
        serde_json::to_vec_pretty(&travel).unwrap(),
    )
    .unwrap();
}
