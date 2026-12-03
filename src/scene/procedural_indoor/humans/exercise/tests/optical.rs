use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{semantic::SemanticLabel, RenderMode},
    scene::{
        procedural_indoor::motion::capture_tests::{aim, capture, load, SAMPLER},
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native headless optical capture, including software Vulkan"]
fn occupied_exercise_station_has_rgb_semantics_and_fitted_pose() {
    capture_station(false);
}

#[test]
#[ignore = "native calibrated lower-body views at a furnished exercise station"]
fn exercise_legwear_is_visible_from_two_views_of_the_same_person() {
    capture_station(true);
}

fn capture_station(legwear: bool) {
    let _guard = SAMPLER.lock().unwrap();
    let layout = if std::env::var_os("ZEROVERSE_REVIEW_MAT").is_some() {
        IndoorLayout::YogaStudio
    } else {
        IndoorLayout::CyclingStudio
    };
    let pose = if layout == IndoorLayout::YogaStudio {
        HumanPoseKind::StandingStretching
    } else {
        HumanPoseKind::Cycling
    };
    let seed = (93000..93128)
        .find(|&seed| {
            let s = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 1.).unwrap();
            if !s.humans.iter().any(|h| h.pose == pose) {
                return false;
            }
            if layout == IndoorLayout::YogaStudio {
                return true;
            }
            let frames: std::collections::BTreeSet<_> = s
                .objects
                .iter()
                .filter(|o| !o.neighbor && o.kind == ObjectKind::StationaryBike)
                .map(|o| o.variant)
                .collect();
            frames.len() > 1
                && s.humans
                    .iter()
                    .any(|h| h.pose == HumanPoseKind::StandingStretching)
        })
        .expect("occupied studio with the requested equipment mix");
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_human_density: 1.,
        indoor_density: 0.65,
        initialize_scene: false,
        editor: false,
        headless: true,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        num_cameras: 2,
        playback_steps: 1,
        width: 384.,
        height: 384.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        depth_format: if legwear {
            crate::render::depth::DepthFormat::Linear
        } else {
            Default::default()
        },
        render_modes: modes.clone(),
        ..default()
    });
    let (h, close) = scene
        .humans
        .iter()
        .filter(|h| h.pose == pose)
        .find_map(|h| {
            let target = h.transform().transform_point(h.joints[0]).with_y(0.98);
            for distance in [2.20, 1.80, 2.60] {
                for step in 0..16 {
                    let theta = 1.0 + step as f32 * TAU / 16.;
                    let eye = target
                        + h.transform().rotation
                            * Vec3::new(theta.sin() * distance, 0.39, -theta.cos() * distance);
                    if scene.camera_clear(eye)
                        && scene.camera_view_clear(eye, target)
                        && !scene.humans.iter().filter(|p| p.id != h.id).any(|p| {
                            let (lo, hi) = p.bounds();
                            crate::scene::procedural_indoor::layout::segment_hits_box(
                                eye, target, lo, hi,
                            )
                        })
                    {
                        return Some((h, eye));
                    }
                }
            }
            None
        })
        .expect("clear sightline to an occupied station");
    let tf = h.transform();
    let target = tf.transform_point(h.joints[0]).with_y(0.98);
    let p = &scene.functional_programs()[0];
    let route = &p.reservations[0];
    let centre = (route.min + route.max) * 0.5;
    let interval = scene
        .humans
        .iter()
        .find(|p| p.pose == HumanPoseKind::StandingStretching && p.id != h.id);
    let wide_target = if layout == IndoorLayout::CyclingStudio {
        centre.lerp(interval.expect("occupied interval bay").position.xz(), 0.58)
    } else {
        centre
    };
    let end = if wide_target.y < centre.y || (wide_target == centre && h.position.z < centre.y) {
        route.max.y - 0.68
    } else {
        route.min.y + 0.68
    };
    let mut shots = [
        (close, target),
        (
            Vec3::new(centre.x, 2.22, end),
            Vec3::new(wide_target.x, 0.82, wide_target.y),
        ),
    ];
    if legwear {
        let along = (close - target).with_y(0.).normalize();
        let leg = [13, 17]
            .into_iter()
            .max_by(|&a, &b| {
                tf.transform_point(h.joints[a + 1])
                    .dot(along)
                    .total_cmp(&tf.transform_point(h.joints[b + 1]).dot(along))
            })
            .unwrap();
        let [hip, knee, ankle] = [leg, leg + 1, leg + 2].map(|i| tf.transform_point(h.joints[i]));
        shots = [
            (hip.lerp(knee, 0.66), 0.65, 0.27),
            (knee.lerp(ankle, 0.51), 0.82, -0.26),
        ]
        .map(|(look, distance, angle)| {
            let position = look + Quat::from_rotation_y(angle) * along * distance + Vec3::Y * 0.12;
            (position, look)
        });
        let g = &h.appearance.as_ref().unwrap().garment;
        println!(
            "actor {} {:?} at hem {:.3}, program {:?}",
            h.id, h.pose, g.trouser_coverage, g.legwear
        );
    }
    aim(&mut app, &shots, if legwear { 47. } else { 61. });
    let sample = capture(&mut app, vec![], modes);
    let actor = sample
        .human_instance_ids
        .iter()
        .position(|&id| id == h.id as i64)
        .unwrap();
    let mesh = build_human(h);
    for (bone, local) in sample.human_poses[actor]
        .bone_positions
        .iter()
        .zip(&mesh.local_joints)
    {
        assert!(Vec3::from(*bone).distance(tf.transform_point(*local)) < 0.001);
    }
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let station = &scene.objects[h.exercise_support().unwrap().station()];
    let equipment = SemanticLabel::from_label(station.kind.class_name())
        .unwrap()
        .color()
        .to_linear()
        .to_f32_array();
    let mut image = image::RgbImage::new(768, 384);
    let mut views = 0;
    for (camera, v) in sample.views.iter().enumerate() {
        assert_eq!(v.calibration.as_ref().unwrap().image_size, [384; 2]);
        let mut hits = [0, 0];
        let rgb: &[[f32; 4]] = bytemuck::cast_slice(&v.color);
        let labels: &[[f32; 4]] = bytemuck::cast_slice(&v.semantic);
        let depth: &[[f32; 4]] = bytemuck::cast_slice(&v.depth);
        for (i, linear) in rgb.iter().enumerate() {
            assert!(linear.iter().all(|v| v.is_finite()));
            for (j, label) in [person, equipment].into_iter().enumerate() {
                if labels[i] == label {
                    assert!(depth[i][0].is_finite());
                    hits[j] += 1;
                }
            }
            image.put_pixel(
                camera as u32 * 384 + i as u32 % 384,
                i as u32 / 384,
                image::Rgb(std::array::from_fn(|c| {
                    (crate::render::color::linear_to_srgb(linear[c]).clamp(0., 1.) * 255.).round()
                        as u8
                })),
            );
        }
        if legwear {
            let centre = 192 * 384 + 192;
            let expected = shots[camera].0.distance(shots[camera].1);
            assert!(
                labels[centre] == person && (depth[centre][0] - expected).abs() < 0.20,
                "camera {camera} misses its leg, expected {expected:.3}, depth {:.3}, label {:?}",
                depth[centre][0],
                labels[centre]
            );
            assert!(hits[0] > 4800);
        }
        views += usize::from(hits[0] > 1000 && hits[1] > 200);
        println!("{layout:?} seed {seed}, actor {}, camera {camera}: person and equipment pixels {hits:?}", h.id);
    }
    assert_eq!(sample.views.len(), 2);
    assert!(legwear || views > 0);
    if let Some(path) = std::env::var_os("ZEROVERSE_EXERCISE_PNG") {
        image.save(path).unwrap();
    }
}
