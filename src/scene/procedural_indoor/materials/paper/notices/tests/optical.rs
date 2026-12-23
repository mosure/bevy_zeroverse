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
    form: Posting,
    /// World-space corners of the two printed quads from the generated mesh.
    faces: [[Vec3; 4]; 2],
    shots: [(Vec3, Vec3); 2],
}

fn subject(scene: &IndoorManifest) -> Option<Subject> {
    for board in scene
        .objects
        .iter()
        .filter(|o| o.kind == ObjectKind::NoticeBoard && !o.neighbor)
    {
        let placements = pinups::placements_at(
            board,
            &equipment::parameters_at(board, scene.generator_version),
            scene.generator_version,
        );
        let forms = Posting::for_board(&placements, scene.generator_version);
        let mut notes: Vec<_> = placements.into_iter().enumerate().collect();
        if notes.len() < 3 {
            continue;
        }
        notes.sort_by_key(|(index, n)| {
            (
                matches!(
                    forms[*index],
                    Posting::EventPoster | Posting::MonthPlanner | Posting::WeeklyRota
                ),
                (n.size.element_product() * 10000.) as u32,
            )
        });
        let tf = board.transform();
        let normal = tf.rotation * Vec3::Z;
        let board_face = equipment::board_section::parameters(board).face_z_m;
        let center = tf.transform_point(Vec3::new(0., board.size.y * 0.5, board_face));
        for (index, note) in notes
            .into_iter()
            .rev()
            .filter(|(_, n)| n.size.max_element() >= 0.17)
        {
            let page = tf.transform_point(note.center.extend(board_face));
            let right = (tf.rotation * Quat::from_rotation_z(note.yaw)) * Vec3::X;
            for sign in [-1., 1.] {
                let eye = center
                    + normal * (board.size.x * 0.92 + 0.55)
                    + tf.rotation * Vec3::X * sign * 0.28;
                let close =
                    page + normal * (note.size.y * 1.7).clamp(0.61, 0.82) + right * sign * 0.19;
                let shots = [(eye, center), (close, page)];
                // Only the lens occupies space at the camera. The line of sight can approach the wall.
                if shots.iter().all(|(from, _)| {
                    scene.camera_clear(*from)
                        && !scene
                            .objects
                            .iter()
                            .filter(|o| o.id != board.id)
                            .flat_map(IndoorObject::obstacle_bounds)
                            .any(|(lo, hi)| {
                                crate::scene::procedural_indoor::layout::segment_hits_box(
                                    *from, page, lo, hi,
                                )
                            })
                }) {
                    let a = build_object_at_version(board, None, scene.generator_version);
                    let label = format!("paper#finish{}#uv_local", slot(board, index / TILES));
                    let mesh = &a.parts[&(Surface::PrintedPaper, label)];
                    let start = index % TILES * 8;
                    let faces = std::array::from_fn(|f| {
                        std::array::from_fn(|v| {
                            tf.transform_point(Vec3::from(mesh.positions[start + 4 * f + v]))
                        })
                    });
                    return Some(Subject {
                        faces,
                        form: forms[index],
                        shots,
                    });
                }
            }
        }
    }
    None
}

#[test]
#[ignore = "native calibrated RGB, semantic, normal and metric depth on posted paper"]
fn furnished_noticeboard_print_and_annotations_follow_the_same_sheet() {
    let _guard = SAMPLER.lock().unwrap();
    let layout = if std::env::var_os("NOTICE_CLASSROOM").is_some() {
        IndoorLayout::Classroom
    } else {
        IndoorLayout::OpenOffice
    };
    let seed = (18000..18256)
        .find(|&s| {
            IndoorManifest::generate_with_humans(s, layout, 0.65, 0, 0.)
                .is_ok_and(|scene| subject(&scene).is_some())
        })
        .expect("a populated board with two clear camera locations");
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::Normal,
    ];
    let (mut app, scene) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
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
    let s = subject(&scene).unwrap();
    aim(&mut app, &s.shots, 52.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "NOTICE_CAPTURE");
    for (i, view) in sample.views.iter().enumerate() {
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let cam = world.inverse();
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let normals = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let paper = SemanticLabel::Paper.color().to_linear().to_f32_array();
        let mut measured = Vec::new();
        let mut max_error = 0_f32;
        let mut min_normal = 1_f32;
        for y in 0..27 {
            // Sample both the lifted hem and the attached part, away from edges and pin heads.
            let (face, v) = if y < 6 {
                (s.faces[0], 0.25 + y as f32 * 0.50 / 5.)
            } else {
                (s.faces[1], 0.22 + (y - 6) as f32 * 0.45 / 20.)
            };
            let horizontal = face[1] - face[0];
            let vertical = face[3] - face[0];
            let normal = horizontal.cross(vertical).normalize();
            for x in 0..37 {
                let u = 0.10 + x as f32 / 36. * 0.80;
                let pt = face[0] + horizontal * u + vertical * v;
                let px = k.project(cam.transform_point3(pt).to_array()).unwrap();
                assert!(k.in_image(px));
                let [col, row] = px.map(|v| v.floor() as usize);
                let index = row * k.image_size[0] as usize + col;
                assert_eq!(sem[index], paper, "{layout:?} {seed} view {i} at {u} {v}");
                let actual = world.transform_point3(Vec3::from_array(
                    k.unproject([col as f32 + 0.5, row as f32 + 0.5], depth[index][0])
                        .unwrap(),
                ));
                max_error = max_error.max((actual - face[0]).dot(normal).abs());
                let n = Vec3::from_slice(&normals[index]) * 2. - Vec3::ONE;
                min_normal = min_normal.min(n.dot(cam.transform_vector3(normal)));
                measured.push(Vec3::from_slice(&rgb[index]).dot(Vec3::new(0.2126, 0.7152, 0.0722)));
            }
        }
        measured.sort_by(f32::total_cmp);
        let low = measured[measured.len() / 100];
        let high = measured[measured.len() * 96 / 100];
        let contrast = (high - low) / (high + low + 1.0e-5);
        eprintln!("print optics layout={layout:?} seed={seed} view={i} form={:?} samples={} depth_error_m={max_error:.7} normal_dot={min_normal:.6} contrast={contrast:.3}",s.form,measured.len());
        assert!(max_error < 0.00085 && min_normal > 0.995);
        if i == 1 {
            assert!(contrast > 0.12, "ink was not resolved on installed paper");
        }
    }
}
