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

struct Subject {
    door: DoorInstallation,
    plate: FittedDoorPlate,
    grip_center: Vec3,
    radius: f32,
    shots: [(Vec3, Vec3); 2],
}

fn subject(room: &IndoorManifest) -> Option<Subject> {
    for d in room.door_installations().into_iter().filter(|d| d.id > 0) {
        if !(0.15..0.82).contains(&d.program.opening)
            || !matches!(d.program.panel, DoorPanel::Flush | DoorPanel::VisionLite)
        {
            continue;
        }
        let Some(set) = d.program.push_pull else {
            continue;
        };
        let j = Joinery::sample(&d.program);
        for plate in d.push_plates() {
            let leaf = d.leaves()[plate.leaf_index];
            let fit = Fit::new(&d, leaf, plate.leaf_index, &j);
            let tf = plate.leaf_transform;
            let normal = tf.rotation * (Vec3::Z * plate.side);
            let lateral = tf.rotation * (Vec3::X * fit.side);
            let center = tf.transform_point(
                plate
                    .bounds
                    .center()
                    .extend(plate.base_z + plate.side * plate.gauge_m),
            );
            let offset = match set.pull {
                PullForm::Offset { inset_m } => fit.side * inset_m,
                _ => 0.,
            };
            let grip_center = tf.transform_point(
                (fit.mount + Vec2::X * offset).extend(-plate.base_z - plate.side * j.projection),
            );
            for stand in [1.15, 0.87, 0.66] {
                let shots = [(center, normal), (grip_center, -normal)].map(|(target, outward)| {
                    (
                        target + outward * stand + lateral * 0.23 + Vec3::Y * 0.085,
                        target + lateral * 0.09,
                    )
                });
                if shots
                    .iter()
                    .zip([center, grip_center])
                    .all(|((from, _), target)| {
                        let wall_blocks = room
                            .program
                            .iter()
                            .flat_map(|p| &p.partitions)
                            .flat_map(|p| p.obstacles(room.room_size.y))
                            .any(|(lo, hi)| {
                                crate::scene::procedural_indoor::layout::segment_hits_box(
                                    *from, target, lo, hi,
                                )
                            });
                        room.camera_clear(*from)
                            && !wall_blocks
                            && !room.objects.iter().flat_map(|o| o.obstacle_bounds()).any(
                                |(lo, hi)| {
                                    crate::scene::procedural_indoor::layout::segment_hits_box(
                                        *from, target, lo, hi,
                                    )
                                },
                            )
                    })
                {
                    return Some(Subject {
                        door: d,
                        plate,
                        grip_center,
                        radius: set.grip_radius_m,
                        shots,
                    });
                }
            }
        }
    }
    None
}

#[test]
#[ignore = "native lossless door hardware RGB, semantics, normals and depth from opposite rooms"]
fn passage_plate_and_opposing_grip_match_calibrated_room_views() {
    check_room(24118, false, "PASSAGE_CAPTURE");
}

#[test]
#[ignore = "native lossless capture with a jamb partly occluding the push face"]
fn passage_jamb_hides_only_the_occluded_part_of_the_hand_plate() {
    check_room(24004, true, "PASSAGE_JAMB_CAPTURE");
}

fn check_room(seed: u64, expect_occlusion: bool, gallery: &str) {
    let _session = SAMPLER.lock().unwrap();
    let layout = IndoorLayout::Hallway;
    let settings = r#"{"primary_room":false,"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#;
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
        indoor_camera: Some(settings.into()),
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
        // The jamb test compares a single calibrated pixel-centre ray at the silhouette.
        // The unobstructed views use the capture client's normal automatic SSAA.
        ssaa_factor: u32::from(expect_occlusion),
        render_modes: modes.clone(),
        ..default()
    });
    let s = subject(&room).unwrap();
    aim(&mut app, &s.shots, 48.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], gallery);
    let p = s.plate;
    let tf = p.leaf_transform;
    let push_normal = tf.rotation * (Vec3::Z * p.side);
    let hardware = SemanticLabel::DoorHardware
        .color()
        .to_linear()
        .to_f32_array();
    let frame_color = SemanticLabel::DoorFrame.color().to_linear().to_f32_array();
    let mut built = Assembly::default();
    s.door.build(&mut built, true);
    let frame: Vec<_> = built
        .parts
        .iter()
        .filter(|((_, l), _)| l.starts_with("door_frame#"))
        .flat_map(|(_, g)| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|idx| Vec3::from(g.positions[idx as usize])))
        })
        .collect();
    for (i, view) in sample.views.iter().enumerate() {
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let cam = world.inverse();
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let normals = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let mut max_error = 0_f32;
        let mut min_dot = 1_f32;
        let mut frame_hits = 0;
        for y in -6..=6 {
            for x in -3..=3 {
                let pt = if i == 0 {
                    let uv = p.bounds.center()
                        + p.bounds.size() * Vec2::new(x as f32 / 9., y as f32 / 16.);
                    tf.transform_point(uv.extend(p.base_z + p.side * p.gauge_m))
                } else {
                    s.grip_center + tf.rotation * Vec3::new(x as f32 * 0.0008, y as f32 * 0.002, 0.)
                };
                let pixel = k.project(cam.transform_point3(pt).to_array()).unwrap();
                assert!(k.in_image(pixel));
                let [col, row] = pixel.map(|v| v.floor() as usize);
                let idx = row * k.image_size[0] as usize + col;
                assert!(rgb[idx].iter().all(|v| v.is_finite()));
                let actual = world.transform_point3(Vec3::from(
                    k.unproject([col as f32 + 0.5, row as f32 + 0.5], depth[idx][0])
                        .unwrap(),
                ));
                let eye = world.w_axis.truncate();
                let ray = world
                    .transform_vector3(Vec3::from(
                        k.unproject([col as f32 + 0.5, row as f32 + 0.5], 1.)
                            .unwrap(),
                    ))
                    .normalize();
                let t_frame = frame
                    .iter()
                    .filter_map(|&tri| {
                        crate::scene::procedural_indoor::envelope::ray_triangle(eye, ray, tri)
                    })
                    .min_by(f32::total_cmp);
                let nearer_than_hardware =
                    eye.distance(pt) - if i == 0 { 0.001 } else { s.radius + 0.001 };
                if let Some(t) = t_frame.filter(|&t| t < nearer_than_hardware) {
                    assert_eq!(sem[idx], frame_color, "seed {seed} frame at {col},{row}");
                    assert!(actual.distance(eye + ray * t) < 0.0008);
                    frame_hits += 1;
                    continue;
                }
                assert_eq!(
                    sem[idx], hardware,
                    "seed {seed}, face {i}, pixel {col},{row}"
                );
                if i == 0 {
                    max_error = max_error.max((actual - pt).dot(push_normal).abs());
                    let n = Vec3::from_slice(&normals[idx]) * 2. - Vec3::ONE;
                    min_dot = min_dot.min(n.dot(cam.transform_vector3(push_normal)));
                } else {
                    let separation = (actual - pt).dot(-push_normal);
                    assert!(
                        (s.radius * 0.45..s.radius + 0.002).contains(&separation),
                        "pull radius {}, actual {separation}",
                        s.radius
                    );
                }
            }
        }
        assert!(max_error < 0.0008 && min_dot > 0.995);
        assert!(frame_hits < 46);
        assert_eq!(frame_hits > 0, expect_occlusion && i == 0);
        eprintln!("passage optical room={seed} face={i} hardware_samples={} frame_hits={frame_hits} max_plane_error_m={max_error:.7} min_plane_normal_dot={min_dot:.6}", 91-frame_hits);
    }
}
