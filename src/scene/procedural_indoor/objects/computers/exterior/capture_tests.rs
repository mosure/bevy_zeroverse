use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "render rear covers in a furnished conference room with the native dataset sampler"]
fn rear_enclosures_keep_calibrated_laptop_semantics_depth_and_normals() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Normal,
        RenderMode::Depth,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Conference,
        indoor_seed: Some(159),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 4,
        rotation_augmentation: false,
        width: 384.,
        height: 384.,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        ..default()
    });
    // Four unobstructed rear sightlines in one furnished room, including
    // the shorter, steeper view over the chair behind the plain laptop.
    let fixtures = [
        (76, CoverStyle::Plain, Vec3::new(0.12, 0.75, -1.4)),
        (84, CoverStyle::AntennaWindow, Vec3::new(0.35, 0.42, -1.75)),
        (71, CoverStyle::FormedPanel, Vec3::new(0.35, 0.42, -1.75)),
        (82, CoverStyle::MakerPlate, Vec3::new(0.35, 0.42, -1.75)),
    ];
    let mut selected = Vec::new();
    let mut shots = Vec::new();
    for (id, style, offset) in fixtures {
        let o = scene
            .objects
            .iter()
            .find(|o| o.id == id && o.kind == ObjectKind::Laptop)
            .unwrap();
        let p = parameters(o);
        let cover = p.enclosure(o, scene.generator_version).unwrap().rear_cover;
        assert_eq!(cover.style, style);
        let face = p.lid_face(o, scene.generator_version).unwrap();
        let height = face.active_size_m.y + face.top_bezel_m + face.chin_m;
        let tilt = p.hinge_radians - FRAC_PI_2;
        let rear = -o.size.z * 0.5 + tilt.sin().max(0.) * height + 0.008;
        let lid = o.transform()
            * Transform::from_xyz(0., p.chassis_m + 0.004, rear)
                .with_rotation(Quat::from_rotation_x(-tilt));
        let target = lid.transform_point(Vec3::Y * height * 0.46);
        shots.push((target + lid.rotation * (offset * o.size.x), target));
        selected.push((o, p, cover, lid, height));
    }
    aim(&mut app, &shots, 40.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), selected.len());
    save_color_gallery(&sample, selected.len(), &[0], "LAPTOP_ROOM_VIEWS");
    let label = SemanticLabel::Laptop.color().to_linear().to_f32_array();
    for ((o, p, cover, lid, height), v) in selected.iter().zip(&sample.views) {
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&v.semantic);
        let d = bytemuck::cast_slice::<u8, [f32; 4]>(&v.depth);
        let n = bytemuck::cast_slice::<u8, [f32; 4]>(&v.normal);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        assert_eq!(
            (sem.len(), d.len(), n.len(), rgb.len()),
            (384 * 384, 384 * 384, 384 * 384, 384 * 384)
        );
        let (center, recess) = cover
            .inset
            .map_or((Vec2::ZERO, 0.), |i| (i.center_m, i.depth_m));
        let fitted = lid.transform_point(Vec3::new(
            center.x,
            height * 0.5 - center.y,
            -p.lid_m * 0.5 + recess,
        ));
        let outward = lid.rotation * Vec3::NEG_Z;
        let world = Mat4::from_cols_array_2d(&v.world_from_view);
        let from_world = world.inverse();
        let calibration = v.calibration.as_ref().unwrap();
        let pixel = calibration
            .project(from_world.transform_point3(fitted).to_array())
            .unwrap();
        assert!(calibration.in_image(pixel));
        let [x, y] = pixel.map(|q| q.floor() as usize);
        let i = y * 384 + x;
        assert_eq!(sem[i], label, "cover centre of object {}", o.id);
        let observed = world.transform_point3(Vec3::from_array(
            calibration
                .unproject([x as f32 + 0.5, y as f32 + 0.5], d[i][0])
                .unwrap(),
        ));
        let plane_error = (observed - fitted).dot(outward).abs();
        let normal = Vec3::from_slice(&n[i]) * 2. - Vec3::ONE;
        let expected = from_world.transform_vector3(outward).normalize();
        assert!(
            plane_error < 0.00065 && normal.dot(expected) > 0.998,
            "object {} {:?} depth plane error {} m; normal agreement {}",
            o.id,
            cover.style,
            plane_error,
            normal.dot(expected)
        );
        let mut near = 0;
        for (i, c) in sem.iter().enumerate() {
            if *c == label && d[i][0] < 1. {
                assert!(d[i][0] > 0.);
                assert!(rgb[i][..3].iter().chain(&n[i][..3]).all(|v| v.is_finite()));
                near += 1;
            }
        }
        eprintln!(
            "object {} {:?}: {} laptop pixels within 1 m, centre plane error {plane_error:.6} m",
            o.id, cover.style, near
        );
        assert!(near > 8000);
    }
}
