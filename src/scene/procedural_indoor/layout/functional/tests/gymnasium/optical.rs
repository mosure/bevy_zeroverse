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
#[ignore = "native lossless RGB, depth and semantic captures of a furnished sports hall"]
fn gym_equipment_survives_rgb_depth_and_semantic_capture() {
    let _session = SAMPLER.lock().unwrap();
    let gym_use = match std::env::var("GYM_SETUP").as_deref() {
        Ok("volleyball") => GymUse::Volleyball,
        Ok("mats") => GymUse::MatClass,
        Ok("multipurpose") => GymUse::Multipurpose,
        _ => GymUse::BasketballPractice,
    };
    let humans = if gym_use == GymUse::MatClass {
        0.65
    } else {
        0.
    };
    let sample_ball = |o: &&IndoorObject| {
        !o.neighbor && matches!(o.kind, ObjectKind::Basketball | ObjectKind::Volleyball)
    };
    let seed = (72100..72228)
        .find(|&seed| {
            let room = IndoorManifest::generate_with_humans(
                seed,
                IndoorLayout::Gymnasium,
                0.65,
                0,
                humans,
            )
            .unwrap();
            let occupied_class = room.floor_style == 2 && room.humans.iter().any(|h| {
                h.pose == crate::scene::procedural_indoor::humans::HumanPoseKind::StandingStretching
            });
            room.program.as_ref().unwrap().gym_use == Some(gym_use)
                && (gym_use != GymUse::MatClass || occupied_class)
                && room.objects.iter().any(|o| sample_ball(&o))
                && (gym_use != GymUse::BasketballPractice
                    || room.program.as_ref().unwrap().free_throw_marks.len() == 2)
        })
        .unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Semantic, RenderMode::Depth];
    let cameras = r#"{"primary_room":false,"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Gymnasium,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: humans,
        indoor_camera: Some(cameras.into()),
        width: 640.,
        height: 400.,
        num_cameras: 2,
        playback_steps: 1,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        rotation_augmentation: false,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let c = room.program.as_ref().unwrap().volleyball.unwrap();
    let corner = c.world(Vec2::new(0.48 * c.width, 0.51 * c.length));
    let wide = if gym_use == GymUse::BasketballPractice {
        let goal = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::BasketballGoal)
            .unwrap();
        let f = goal.transform().rotation * Vec3::Z;
        let eye = goal.position + f * 9.8 + Vec3::Y.cross(f) * 2.6;
        (eye.with_y(3.2), (goal.position + f * 1.9).with_y(1.6))
    } else {
        (corner.extend(3.5).xzy(), c.center.extend(0.82).xzy())
    };
    let ball = room.objects.iter().find(sample_ball).unwrap();
    let center = ball.position + Vec3::Y * ball.size.y * 0.5;
    let inward = (c.center - ball.position.xz()).normalize();
    let eye = center + inward.extend(0.32).xzy() * 1.30;
    aim(&mut app, &[wide, (eye, center)], 59.);
    let result = capture(&mut app, vec![], modes);
    assert_eq!(result.views.len(), 2);
    save_color_gallery(&result, 2, &[0], "GYM_CAPTURE");
    let view = &result.views[1];
    let cal = view.calibration.as_ref().unwrap();
    let world = Mat4::from_cols_array_2d(&view.world_from_view);
    let projected = cal
        .project(world.inverse().transform_point3(center).to_array())
        .unwrap();
    assert!(cal.in_image(projected));
    let [x, y] = projected.map(|v| v.floor() as usize);
    let i = y * cal.image_size[0] as usize + x;
    let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
    let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
    let color = SemanticLabel::SportsEquipment
        .color()
        .to_linear()
        .to_f32_array();
    assert!(sem[i][..3]
        .iter()
        .zip(color)
        .all(|(&actual, wanted)| (actual - wanted).abs() < 1e-4));
    let pos = world.transform_point3(Vec3::from(
        cal.unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
            .unwrap(),
    ));
    assert!((pos.distance(center) - ball.size.y * 0.5).abs() < 0.005);
    for v in &result.views {
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&v.color);
        assert!(rgb.iter().all(|p| p.iter().all(|v| v.is_finite())));
        assert!(rgb.iter().any(|p| p[0] > 0.1));
    }
    println!(
        "Gymnasium {seed} {gym_use:?} verified ball {} at {:?}",
        ball.id, ball.position
    );
}
