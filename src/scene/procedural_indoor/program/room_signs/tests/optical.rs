use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, glass::AnnotationGlass, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "two calibrated native RGB, semantic, normal and depth views of installed suite identification"]
fn hallway_room_sign_capture_resolves_the_print_face_and_opaque_annotation() {
    let _guard = SAMPLER.lock().unwrap();
    let mount = if std::env::var("ROOM_SIGN_MOUNT").as_deref() == Ok("glass") {
        Mount::Glass
    } else {
        Mount::Wall
    };
    let policy = if std::env::var("ROOM_SIGN_SOLID").is_ok() {
        AnnotationGlass::Surface
    } else {
        AnnotationGlass::Through
    };
    let first = std::env::var("ROOM_SIGN_START_SEED")
        .ok()
        .map(|s| s.parse::<u64>().unwrap())
        .unwrap_or(0);
    let seed = (first..first + 64)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, IndoorLayout::Hallway, 0.65, 0, 0.)
                .unwrap()
                .program
                .unwrap()
                .room_signs
                .iter()
                .any(|p| p.mount == mount)
        })
        .unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Semantic,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Hallway,
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_seed: Some(seed),
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        num_cameras: 2,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        width: 480.,
        height: 320.,
        playback_steps: 1,
        rotation_augmentation: false,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        annotation_glass: policy,
        ..default()
    });
    let program = scene.program.as_ref().unwrap();
    let sign = program
        .room_signs
        .iter()
        .find(|s| s.mount == mount)
        .unwrap();
    let wall = &program.partitions[sign.partition];
    let right = Vec3::Y.cross(sign.normal);
    let face = sign.contact + sign.size.z * sign.normal;
    let door = wall.position(wall.door_center, sign.contact.y - 0.18);
    let target = face.lerp(door, 0.66);
    aim(
        &mut app,
        &[
            (
                target + sign.normal * 1.94 + right * 0.46 + Vec3::Y * 0.05,
                target,
            ),
            (
                face + sign.normal * 0.41 + right * 0.045 + Vec3::Y * 0.02,
                face,
            ),
        ],
        53.,
    );
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    assert_eq!(sample.annotation_glass, policy);
    assert_eq!(
        sample
            .indoor
            .as_ref()
            .unwrap()
            .program
            .as_ref()
            .unwrap()
            .room_signs,
        program.room_signs
    );
    save_color_gallery(&sample, 2, &[0], "ROOM_SIGN_CAPTURE");
    let mut max_err = 0f32;
    for (index, view) in sample.views.iter().enumerate() {
        let label = SemanticLabel::RoomSign.color().to_linear().to_f32_array();
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let count = sem.iter().filter(|&&p| p == label).count();
        assert!(
            count > if index == 1 { 2500 } else { 50 },
            "view {index}: {count} room sign pixels"
        );
        let d = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let normals = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let color = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let cam = world.inverse();
        let k = view.calibration.as_ref().unwrap();
        let n_view = cam.transform_vector3(sign.normal);
        if index == 1 {
            // Measure ink against the stock on the front face. Sampling inside
            // the bevel excludes contrast from the door, frame or room behind.
            let mut luminance = Vec::new();
            for row in 0..24 {
                for col in 0..48 {
                    let q = (Vec2::new((col as f32 + 0.5) / 48., (row as f32 + 0.5) / 24.)
                        - Vec2::splat(0.5))
                        * 0.90;
                    let point = face + right * q.x * sign.size.x + Vec3::Y * q.y * sign.size.y;
                    let px = k.project(cam.transform_point3(point).to_array()).unwrap();
                    assert!(k.in_image(px));
                    let [x, y] = px.map(|v| v.floor() as usize);
                    let i = y * k.image_size[0] as usize + x;
                    assert_eq!(sem[i], label);
                    luminance
                        .push(Vec3::from_slice(&color[i]).dot(Vec3::new(0.2126, 0.7152, 0.0722)));
                }
            }
            luminance.sort_by(f32::total_cmp);
            let low = luminance[luminance.len() * 3 / 100];
            let high = luminance[luminance.len() * 97 / 100];
            let contrast = (high - low) / (high + low + 0.0001);
            assert!(
                contrast > 0.15,
                "suite {} front print contrast {contrast:.3} ({low:.4}..{high:.4})",
                sign.number
            );
            eprintln!("close suite {} print contrast={contrast:.3}", sign.number);
        }
        for q in [Vec2::ZERO, Vec2::new(0.30, 0.25), Vec2::new(-0.30, -0.25)] {
            let point = face + right * q.x * sign.size.x + Vec3::Y * q.y * sign.size.y;
            let pixel = k.project(cam.transform_point3(point).to_array()).unwrap();
            assert!(k.in_image(pixel));
            let [x, y] = pixel.map(|v| v.floor() as usize);
            let i = y * k.image_size[0] as usize + x;
            assert_eq!(sem[i], label);
            assert!((Vec3::from_slice(&normals[i]) * 2. - Vec3::ONE).dot(n_view) > 0.998);
            let actual = world.transform_point3(Vec3::from_array(
                k.unproject([x as f32 + 0.5, y as f32 + 0.5], d[i][0])
                    .unwrap(),
            ));
            max_err = max_err.max((actual - face).dot(sign.normal).abs());
            assert!(color[i][..3].iter().all(|v| v.is_finite()));
        }
        eprintln!(
            "seed={seed} suite={} zone={} mount={mount:?} glass={policy:?} view={index} pixels={count} max_depth_error_m={max_err:.8}",
            sign.number, sign.zone
        );
    }
    assert!(max_err < 0.00075);
}
