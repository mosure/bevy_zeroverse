use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            validation,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native furnished-room RGB, metric depth, normal and semantic capture"]
fn calibrated_meeting_views_resolve_both_the_screen_and_the_conference_bar() {
    let _guard = SAMPLER.lock().unwrap();
    let form = std::env::var("BAR_FORM").unwrap_or_else(|_| "central".into());
    let first = std::env::var("BAR_START")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7200);
    let layout = IndoorLayout::Conference;
    let seed = (first..first + 300)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, layout, 0.65, 0, 0.).is_ok_and(|room| {
                room.objects.iter().any(|o| {
                    o.kind == ObjectKind::VideoBar
                        && match form.as_str() {
                            "central" => {
                                Program::fit(o).optics == Optics::Central
                                    && o.variant & ABOVE_DISPLAY == 0
                            }
                            "offset" => Program::fit(o).optics == Optics::Offset,
                            "dual" => {
                                Program::fit(o).optics == Optics::Dual
                                    && o.variant & ABOVE_DISPLAY != 0
                            }
                            _ => panic!("unknown bar form"),
                        }
                }) && validation::validate_layout(&room).is_ok()
            })
        })
        .unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::Normal,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 2,
        playback_steps: 1,
        width: 512.,
        height: 320.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let o = room
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::VideoBar)
        .unwrap();
    let tv = &room.objects[o.interaction_target.unwrap()];
    let p = Program::fit(o);
    let tf = o.transform();
    let case = p.transform(o);
    let center = tf.transform_point(case.translation);
    let display = tv.position + tv.size.y * 0.5 * Vec3::Y;
    let front = tf.rotation * Vec3::Z;
    let across = tf.rotation * Vec3::X;
    let focus = center.lerp(display, 0.63);
    let shots = [
        (
            focus + front * (1.55 * tv.size.x) + across * (0.30 * tv.size.x) + Vec3::Y * 0.045,
            focus,
        ),
        (
            center + (front * 0.94 + across * 0.18) * o.size.x + Vec3::Y * 0.055,
            center,
        ),
    ];
    aim(&mut app, &shots, 57.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "BAR_VIEWS");
    let label = SemanticLabel::VideoBar.color().to_linear().to_f32_array();
    let tv_label = SemanticLabel::Television.color().to_linear().to_f32_array();
    let assembly = build_object(o);
    for (index, v) in sample.views.iter().enumerate() {
        let k = v.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&v.world_from_view);
        let camera = world.inverse();
        let local = tf.compute_affine().inverse();
        let eye = local.transform_point3(world.w_axis.truncate());
        let normal_view = camera.transform_vector3(tf.rotation * case.rotation * Vec3::Z);
        let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&v.depth);
        let normals = bytemuck::cast_slice::<u8, [f32; 4]>(&v.normal);
        let count = semantic.iter().filter(|&&s| s == label).count();
        assert!(
            count >= if index == 1 { 750 } else { 90 },
            "seed={seed} camera={index} bar pixels={count}"
        );
        if index == 0 {
            assert!(semantic.iter().filter(|&&s| s == tv_label).count() > 2500);
        }
        let mut probes = Vec::with_capacity(6);
        for sign in [-1., 1.] {
            let edge = p.window_center_x_m + sign * p.window_width_m * 0.5;
            let x = (edge + sign * o.size.x * 0.5) * 0.5;
            for y in [-0.09, 0.09] {
                probes.push((
                    case.transform_point(Vec3::new(x, y * o.size.y, 0.27 * o.size.z)),
                    true,
                ));
            }
        }
        probes.push((p.primary_lens(o), false));
        if let Some(x) = p.secondary_x_m {
            probes.push((
                case.transform_point(Vec3::new(
                    x,
                    0.,
                    mesh::lens_z(o, 0.72 * p.aperture_radius_m),
                )),
                false,
            ));
        }
        let mut worst = 0_f32;
        for (point, wing) in probes {
            let pixel = k
                .project(
                    camera
                        .transform_point3(tf.transform_point(point))
                        .to_array(),
                )
                .unwrap();
            assert!(k.in_image(pixel));
            let [x, y] = pixel.map(|v| v.floor() as usize);
            let i = y * k.image_size[0] as usize + x;
            assert_eq!(semantic[i], label, "seed {seed} view {index} at {pixel:?}");
            assert!(rgb[i].iter().all(|v| v.is_finite()) && depth[i][0] > 0.);
            if wing {
                assert!((Vec3::from_slice(&normals[i]) * 2. - Vec3::ONE).dot(normal_view) > 0.995);
            }
            let actual = local.transform_point3(
                world.transform_point3(Vec3::from_array(
                    k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                        .unwrap(),
                )),
            );
            let direction = (actual - eye).normalize();
            let (distance, _) = nearest(&assembly, eye, direction).unwrap();
            worst = worst.max((eye.distance(actual) - distance).abs());
        }
        assert!(
            worst < 0.006,
            "seed={seed} view={index} depth error {worst}"
        );
        eprintln!("bar capture seed={seed} view={index} form={:?} above={} width_m={:.3} grille={:?} bar_pixels={count} worst_mm={:.3}", p.optics, o.variant & ABOVE_DISPLAY != 0, o.size.x, p.facing, worst * 1000.);
    }
}
