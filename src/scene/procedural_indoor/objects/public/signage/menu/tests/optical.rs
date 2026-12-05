use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{
            aim, capture, load, save_color_gallery, SAMPLER,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native RGB, semantic and depth of a customer-facing menu and its service area"]
fn actual_guest_views_agree_on_menu_ink_semantics_and_depth() {
    let _guard = SAMPLER.lock().unwrap();
    let (layout, form) = match std::env::var("MENU_FORM").as_deref() {
        Ok("landscape") => (IndoorLayout::Cafeteria, MenuForm::LandscapePrint),
        Ok("portrait") => (IndoorLayout::Restaurant, MenuForm::PortraitPrint),
        _ => (IndoorLayout::Cafe, MenuForm::FoldingChalkboard),
    };
    let first = std::env::var("MENU_START")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let seed = (first..first + 128)
        .find(|&seed| {
            IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).is_ok_and(|s| {
                s.objects.iter().any(|o| {
                    MenuStand::for_object(o, s.generator_version).is_some_and(|m| m.form == form)
                })
            })
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, s) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 2,
        width: 640.,
        height: 400.,
        playback_steps: 1,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        keybinds: false,
        gizmos: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let o = s.objects.iter().find(|o| MenuStand::tagged(o)).unwrap();
    let stand = MenuStand::for_object(o, s.generator_version).unwrap();
    let geom = build_object(o);
    let surface = &geom.parts[&(
        Surface::PrintedPaper,
        format!("information_stand#finish{}#uv_local", stand.slot()),
    )];
    let face = surface
        .positions
        .as_chunks::<4>()
        .0
        .iter()
        .find(|q| {
            let [a, b, c, _] = q.map(Vec3::from_array);
            (b - a).cross(c - a).z > 0.
        })
        .unwrap()
        .map(|v| o.transform().transform_point(Vec3::from_array(v)));
    let center = face.iter().sum::<Vec3>() * 0.25;
    let forward = o.transform().rotation * Vec3::Z;
    let right = o.transform().rotation * Vec3::X;
    let counter = s.objects[o.interaction_target.unwrap()].position;
    let extent = face[0].distance(face[2]);
    let eye = center + forward * (0.86 * extent + 0.16) + Vec3::Y * (0.42 * extent) + right * 0.09;
    let wide = o.position + forward * 1.78 + Vec3::Y * 1.55 + right * 0.12;
    aim(
        &mut app,
        &[
            (wide, center.lerp(counter.with_y(1.12), 0.16)),
            (eye, center),
        ],
        55.,
    );
    let sample = capture(&mut app, vec![], modes);
    save_color_gallery(&sample, 2, &[0], "MENU_CAPTURE");
    let reference =
        crate::scene::procedural_indoor::materials::paper::menus::pixels(stand, s.material_seed());
    // Reproject the actual printed pixels. A blank fallback material or a
    // mirrored page can have perfectly valid depth and semantics.
    let close = &sample.views[1];
    let k = close.calibration.as_ref().unwrap();
    let inv = Mat4::from_cols_array_2d(&close.world_from_view).inverse();
    let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&close.color);
    let mut moments = [0.0_f64; 6];
    for y in (57..244).step_by(2) {
        for x in (9..247).step_by(2) {
            let uv = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / 256.;
            let point = face[3] + (face[2] - face[3]) * uv.x + (face[0] - face[3]) * uv.y;
            let Some(pixel) = k.project(inv.transform_point3(point).to_array()) else {
                continue;
            };
            if !k.in_image(pixel) {
                continue;
            }
            let [px, py] = pixel.map(|v| v.floor() as usize);
            let captured = rgb[py * k.image_size[0] as usize + px];
            let offset = 4 * (y * 256 + x);
            let luminance = |r: f64, g: f64, b: f64| 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let a = luminance(
                reference[offset].into(),
                reference[offset + 1].into(),
                reference[offset + 2].into(),
            );
            let b = luminance(captured[0].into(), captured[1].into(), captured[2].into());
            for (sum, value) in moments.iter_mut().zip([1., a, b, a * a, b * b, a * b]) {
                *sum += value;
            }
        }
    }
    let [n, x, y, xx, yy, xy] = moments;
    let contrast = (n * xy - x * y) / ((n * xx - x * x) * (n * yy - y * y)).sqrt();
    assert!(
        n > 5000. && contrast > 0.30,
        "{layout:?}/{seed} print samples {n}, correlation {contrast}"
    );
    let normal = (face[1] - face[0]).cross(face[2] - face[0]).normalize();
    let mut errors = Vec::new();
    for view in &sample.views {
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let [u, v] = k
            .project(world.inverse().transform_point3(center).to_array())
            .unwrap();
        assert!(k.in_image([u, v]));
        let [x, y] = [u, v].map(|f| f.floor() as usize);
        let i = y * k.image_size[0] as usize + x;
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        assert_eq!(
            sem[i],
            SemanticLabel::InformationStand
                .color()
                .to_linear()
                .to_f32_array()
        );
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let hit = world.transform_point3(Vec3::from_array(
            k.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                .unwrap(),
        ));
        let error = (hit - center).dot(normal).abs();
        assert!(error < 0.005, "{layout:?} {seed}: {error} m");
        errors.push(error);
    }
    eprintln!(
        "{layout:?} {seed} {form:?}, sign {}, counter {:?}, RGB/ink correlation {contrast:.3}, metric plane errors {errors:?}",
        o.id, o.interaction_target
    );
}
