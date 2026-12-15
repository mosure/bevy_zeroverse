//! Check the installed bench and the background independently. A solid slab
//! behind an otherwise correctly placed row of slats must fail the gap check.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    sample::View,
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

fn check_openings(view: &View, back: Backrest, transform: Transform) {
    let k = view.calibration.as_ref().unwrap();
    let [w, h] = k.image_size.map(|v| v as usize);
    let local = transform.to_matrix().inverse() * Mat4::from_cols_array_2d(&view.world_from_view);
    let eye = local.w_axis.truncate();
    let depth = bytemuck::cast_slice::<_, [f32; 4]>(&view.depth);
    let pad_width = (back.width_m - (back.pieces - 1) as f32 * back.gap_m) / back.pieces as f32;
    let in_gap = |p: Vec3, index: usize| match back.style {
        BackrestStyle::OpenSlats => {
            let center = back.lower_edge_m + index as f32 * (back.slat_height() + back.gap_m)
                - 0.5 * back.gap_m;
            p.x.abs() < back.width_m * 0.22 && (p.y - center).abs() < back.gap_m * 0.32
        }
        BackrestStyle::DividedPads => {
            let center =
                -0.5 * back.width_m + index as f32 * (pad_width + back.gap_m) - 0.5 * back.gap_m;
            let height = (p.y - back.lower_edge_m) / back.face_height_m;
            let clear_of_rail = (0.14..0.29).contains(&height) || (0.68..0.90).contains(&height);
            (p.x - center).abs() < back.gap_m * 0.32 && clear_of_rail
        }
        _ => unreachable!(),
    };
    let (mut sampled, mut open) = (0, 0);
    for y in 0..h {
        for x in 0..w {
            let pixel = [x as f32 + 0.5, y as f32 + 0.5];
            let dir = local.transform_vector3(k.unproject(pixel, 1.).unwrap().into());
            let at = |z| eye + dir * ((z - eye.z) / dir.z);
            let (front, rear) = (at(back.depth_m), at(0.));
            if !(1..back.pieces).any(|i| in_gap(front, i) && in_gap(rear, i)) {
                continue;
            }
            let d = depth[y * w + x][0];
            sampled += 1;
            if d.is_finite() && d > 0. {
                let point = local.transform_point3(k.unproject(pixel, d).unwrap().into());
                open += usize::from(point.z < -0.006);
            }
        }
    }
    eprintln!(
        "{:?}: {open}/{sampled} aperture rays reached the background",
        back.style
    );
    assert!(sampled >= 12 && open as f32 >= sampled as f32 * 0.95);
}

#[test]
#[ignore = "native RGB, linear depth and semantics, including software Vulkan"]
fn installed_backrests_match_calibrated_faces_and_open_gaps() {
    let _guard = SAMPLER.lock().unwrap();
    for (seed, layout, id, style, gallery) in [
        (
            448008,
            IndoorLayout::Courtyard,
            5,
            BackrestStyle::OpenSlats,
            "ZV_BENCH_SLATS",
        ),
        (
            448018,
            IndoorLayout::Gymnasium,
            1,
            BackrestStyle::DividedPads,
            "ZV_BENCH_PADS",
        ),
    ] {
        let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
        let camera =
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;
        let (mut app, room) = load(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            indoor_layout: layout,
            indoor_seed: Some(seed),
            indoor_density: 0.65,
            indoor_human_density: 0.2,
            indoor_camera: Some(camera.into()),
            indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
            num_cameras: 2,
            width: 448.,
            height: 320.,
            render_modes: modes.clone(),
            playback_steps: 1,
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
        });
        let o = &room.objects[id];
        assert_eq!(o.kind, ObjectKind::Bench);
        let p = parameters(o);
        let b = Backrest::for_version(o, &p, room.generator_version).unwrap();
        assert_eq!(b.style, style);
        let tf = o.transform();
        let frame = tf * b.frame(p.seat_height);
        let target = tf.transform_point(Vec3::new(0., o.size.y * 0.61, 0.));
        let offsets = if style == BackrestStyle::DividedPads {
            // Look along opposite slots. From further to the side the thickness
            // of the pads correctly occludes these 13 mm openings.
            [Vec3::new(0.15, 0.20, 0.75), Vec3::new(-0.16, 0.25, 0.70)]
        } else {
            [Vec3::new(0.07, 0.23, 1.05), Vec3::new(-0.56, 0.29, 0.83)]
        };
        let shots = offsets.map(|d| (target + tf.rotation * d * o.size.x, target));
        aim(&mut app, &shots, 45.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let mesh = build_manifest_object(&room, o);
        let tris =
            mesh.parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(|ids| {
                        ids.map(|i| tf.transform_point(Vec3::from(g.positions[i as usize])))
                    })
                })
                .collect::<Vec<_>>();
        for view in &sample.views {
            let errs = labeled_depth_errors(
                view,
                &tris,
                SemanticLabel::Bench.color().to_linear().to_f32_array(),
            );
            assert!(errs.len() > 100);
            let p95 = errs[errs.len() * 95 / 100];
            eprintln!(
                "{seed}: {} bench pixels, p95 depth error {p95:.7} m",
                errs.len()
            );
            assert!(p95 < 0.0015);
            check_openings(view, b, frame);
        }
    }
}
