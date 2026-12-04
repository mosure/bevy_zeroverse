//! Exercise the emitted image and its geometry targets through the real dataset sampler.
use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, ObjectKind},
            motion, objects,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB and geometry capture on software or hardware Vulkan"]
fn tv_and_laptop_pages_match_the_manifest_on_forward_and_reverse_seeks() {
    let _session = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(50802),
        indoor_density: 0.65,
        dynamic_scene: true,
        indoor_human_density: 0.,
        human_motion: Some("false".into()),
        // Isolate the real preset's screen changes against fixed lids, poses and illumination.
        indoor_motion: Some(
            r#"{
            "chair_fraction":0, "prop_fraction":0, "cart_fraction":0,
            "door_fraction":0, "cabinet_fraction":0, "appliance_fraction":0,
            "covering_fraction":0, "window_sash_fraction":0, "fan_fraction":0,
            "desk_fan_fraction":0, "washer_spin_fraction":0, "teaching_board_fraction":0,
            "projection_screen_fraction":0, "light_change_fraction":0
        }"#
            .into(),
        ),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        rotation_augmentation: false,
        num_cameras: 2,
        width: 224.,
        height: 160.,
        ssaa_factor: 1,
        playback_steps: 8,
        render_modes: modes.clone(),
        ..default()
    });
    let report = scene.indoor_motion.as_ref().unwrap();
    assert_eq!(report.version, 15);
    let tracks = [ObjectKind::Display, ObjectKind::Laptop].map(|kind| {
        report
            .appearance
            .screens
            .iter()
            .filter(|c| {
                let o = &scene.objects[c.object_id];
                !o.neighbor && o.kind == kind
            })
            .max_by_key(|c| c.followup.is_some())
            .copied()
            .expect("primary room has a changing screen of each type")
    });
    assert!(tracks.iter().any(|c| c.followup.is_some()));
    let shots = tracks.map(|c| {
        let o = &scene.objects[c.object_id];
        let (surface, _) = motion::display(o.kind).unwrap();
        let geometry = objects::build_manifest_object(&scene, o);
        let (_, face) = geometry
            .parts
            .iter()
            .find(|((s, _), _)| *s == surface)
            .unwrap();
        let center = face
            .positions
            .iter()
            .copied()
            .map(Vec3::from_array)
            .sum::<Vec3>()
            / face.positions.len() as f32;
        let normal = face
            .normals
            .iter()
            .copied()
            .map(Vec3::from_array)
            .sum::<Vec3>()
            .normalize();
        let target = o.transform().transform_point(center);
        (
            target + (o.transform().rotation * normal) * o.size.x * 0.90,
            target,
        )
    });
    aim(&mut app, &shots, 54.);
    let mut steps = vec![0.];
    for change in tracks {
        steps.push(change.at);
        if let Some(later) = change.followup {
            steps.push(later.at);
        }
    }
    steps.sort_by(f32::total_cmp);
    steps.dedup();
    let last_change = steps.len() - 1;
    // Hold the last page, then seek back to the first boundary and the initial page.
    steps.resize(6, 1.);
    steps.extend([steps[1], 0.]);
    let sample = capture(&mut app, steps[1..].to_vec(), modes);
    assert_eq!(sample.views.len(), steps.len() * 2);
    assert_eq!(
        sample.indoor.as_ref().unwrap().indoor_motion.as_ref(),
        Some(report)
    );
    for (camera, track) in tracks.iter().enumerate() {
        let first = &sample.views[camera];
        let label = [SemanticLabel::Television, SemanticLabel::Laptop][camera]
            .color()
            .to_linear()
            .to_f32_array();
        let [w, h] = first
            .calibration
            .as_ref()
            .unwrap()
            .image_size
            .map(|n| n as usize);
        let mask = bytemuck::cast_slice::<u8, [f32; 4]>(&first.semantic);
        let pixels: Vec<_> = (h / 4..3 * h / 4)
            .flat_map(|y| (w / 4..3 * w / 4).map(move |x| y * w + x))
            .filter(|&i| mask[i] == label)
            .collect();
        assert!(
            pixels.len() > 500,
            "camera {camera} sees {} device pixels",
            pixels.len()
        );
        let mut seen: [Option<Vec<[f32; 4]>>; 3] = [None, None, None];
        for (i, &t) in steps.iter().enumerate() {
            let v = &sample.views[2 * i + camera];
            assert!((v.trajectory_progress.unwrap() - t).abs() < 1e-6);
            assert_eq!(v.world_from_view, first.world_from_view);
            assert_eq!(v.calibration, first.calibration);
            assert!(
                first.depth == v.depth && first.normal == v.normal && first.semantic == v.semantic
            );
            let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
            let patch: Vec<_> = pixels.iter().map(|&i| rgb[i]).collect();
            let page = track.page_index_at(t);
            if let Some(reference) = &seen[page] {
                assert!(
                    reference == &patch,
                    "camera {camera} did not replay page {page} at {t}"
                );
            } else {
                for old in seen.iter().flatten() {
                    let changed = old
                        .iter()
                        .zip(&patch)
                        .filter(|(a, b)| (0..3).any(|k| (a[k] - b[k]).abs() > 0.02))
                        .count();
                    assert!(
                        changed > pixels.len() / 30,
                        "camera {camera} page {page}: {changed} changed texels of {}",
                        pixels.len()
                    );
                    eprintln!(
                        "camera {camera} page {page}, {changed}/{} device pixels changed",
                        pixels.len()
                    );
                }
                seen[page] = Some(patch);
            }
        }
        assert_eq!(
            seen.iter().flatten().count(),
            2 + usize::from(track.followup.is_some())
        );
    }
    let columns: Vec<_> = (0..=last_change).collect();
    save_color_gallery(&sample, 2, &columns, "ZEROVERSE_SCREEN_UPDATES_GALLERY");
}
