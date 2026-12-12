//! Real camera rays through the same stocked desk, from the reader and the rear.
use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{aim, capture, load, SAMPLER},
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless sampler, supports software Vulkan"]
fn punched_score_capture_sees_paper_stock_and_the_room_through_uncovered_holes() {
    let _guard = SAMPLER.lock().unwrap();
    let target = |o: &IndoorObject| {
        o.kind == ObjectKind::MusicStand && !o.neighbor && {
            let s = Stand::sample(o);
            s.punches.is_some_and(|p| p.columns >= 4) && s.pages.is_some() && !s.spread
        }
    };
    let layout = IndoorLayout::RehearsalRoom;
    let seed = 20;
    let modes = vec![
        RenderMode::Color,
        RenderMode::Depth,
        RenderMode::Normal,
        RenderMode::Position,
        RenderMode::Semantic,
        RenderMode::CoVisibility,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 3,
        playback_steps: 1,
        width: 320.,
        height: 320.,
        depth_format: DepthFormat::Linear,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        render_modes: modes.clone(),
        ..default()
    });
    let o = room.objects.iter().find(|o| target(o)).unwrap();
    let s = Stand::sample(o);
    let tf = o.transform().mul_transform(s.desk_transform());
    let center = tf.transform_point(Vec3::Y * s.desk_height_m * 0.50);
    let shots = [
        Vec3::new(0.11, 0.028, 0.76),
        Vec3::new(-0.12, 0.04, -0.81),
        Vec3::new(0.22, 0.09, -0.90),
    ]
    .map(|offset| (center + tf.rotation * offset, center));
    aim(&mut app, &shots, 47.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 3);
    let paper_label = SemanticLabel::Paper.color().to_linear().to_f32_array();
    let metal = SemanticLabel::MusicStand.color().to_linear().to_f32_array();
    let p = s.pages.unwrap();
    let punch = s.punches.unwrap();
    let w = o.size.x - 0.008;
    let pitch = punch.pitch(w, s.desk_height_m);
    let rgba = bytemuck::cast_slice::<u8, [f32; 4]>;
    let [lo, hi] = sample.aabb.map(Vec3::from_array);
    let mut image = image::RgbImage::new(960, 320);
    for (camera, view) in sample.views.iter().enumerate() {
        let (colors, labels, depths, points, normals, covis) = (
            rgba(&view.color),
            rgba(&view.semantic),
            rgba(&view.depth),
            rgba(&view.position),
            rgba(&view.normal),
            rgba(&view.co_visibility),
        );
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let inverse = world.inverse();
        let cal = view.calibration.as_ref().unwrap();
        let into_desk = tf.rotation.inverse();
        let eye = into_desk * (world.w_axis.truncate() - tf.translation);
        let mut counts = [0_usize; 4];
        let mut aligned = 0;
        for (i, color) in colors.iter().enumerate() {
            assert!(color.iter().all(|v| v.is_finite()));
            let pixel = Vec2::new((i % 320) as f32 + 0.5, (i / 320) as f32 + 0.5);
            let rgb = std::array::from_fn(|k| {
                (crate::render::color::linear_to_srgb(color[k]).clamp(0., 1.) * 255.).round() as u8
            });
            image.put_pixel(
                camera as u32 * 320 + i as u32 % 320,
                i as u32 / 320,
                image::Rgb(rgb),
            );
            let ray = into_desk
                * world.transform_vector3(Vec3::from_array(
                    cal.unproject(pixel.to_array(), 1.).unwrap(),
                ));
            let plane = eye - ray * (eye.z / ray.z);
            if plane.x.abs() > w * 0.5 - 0.012
                || !(0.018..s.desk_height_m - 0.010).contains(&plane.y)
            {
                continue;
            }
            let ij = (plane.xy() + Vec2::X * w * 0.5) / pitch;
            let offset = (ij - ij.floor() - 0.5) * pitch / punch.half_opening_m;
            let bore = offset.length_squared() < 0.44;
            let web = offset.length_squared() > 1.60;
            let paper_edge = (plane.x - p.bearing_x_m + p.wings_m[0])
                .min(p.bearing_x_m + p.wings_m[1] - plane.x)
                .min(plane.y - pages::LEDGE_Y)
                .min(pages::LEDGE_Y + p.height_m - plane.y);
            if paper_edge.abs() < 0.017 || (!bore && !web) {
                continue;
            }
            assert_eq!(points[i][3], 1., "room beyond a desk should be bounded");
            let point = lo + (hi - lo) * Vec3::new(points[i][0], points[i][1], points[i][2]);
            let local = into_desk * (point - tf.translation);
            // Near the centre upright the real mounting hardware can precede the tray.
            if local.z * eye.z.signum() > 0.020 {
                continue;
            }
            let view_point = inverse.transform_point3(point);
            let projected = Vec2::from(cal.project(view_point.to_array()).unwrap());
            assert!(projected.distance(pixel) < 1.1 && (depths[i][0] + view_point.z).abs() < 0.004);
            assert!(normals[i].iter().all(|n| n.is_finite()));
            aligned += 1;
            if bore && paper_edge < 0. {
                assert!(
                    -local.z * eye.z.signum() > 0.017,
                    "camera {camera} uncovered hole hit {local:?}"
                );
                counts[0] += 1;
            } else if paper_edge > 0. && (bore || eye.z > 0.) {
                assert_eq!(
                    labels[i], paper_label,
                    "camera {camera} paper over stand {}, hit {local:?}",
                    o.id
                );
                assert!((-0.001..0.026).contains(&local.z));
                counts[1] += 1;
                if camera > 0 && (covis[i][0] as u32 & (1 << (3 - camera))) != 0 {
                    counts[3] += 1;
                }
            } else if web {
                assert_eq!(labels[i], metal, "camera {camera} web hit {local:?}");
                assert!(local.z.abs() < 0.020);
                counts[2] += 1;
            }
        }
        eprintln!("room {seed} stand {}, camera {camera}: {} open, {} paper, {} metal, {} co-visible rear paper, {aligned} calibrated pixels",o.id,counts[0],counts[1],counts[2],counts[3]);
        assert!(
            counts[0] > 220
                && counts[1] > 120
                && counts[2] > 900
                && (camera == 0 || counts[3] > 65)
        );
    }
    if let Some(path) = std::env::var_os("ZEROVERSE_MUSIC_DESK_PNG") {
        image.save(path).unwrap();
    }
}
