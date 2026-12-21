use super::*;
use crate::scene::procedural_indoor::{
    architecture::{
        facade::glazing_at_version,
        interior_glazing::{partition_height, shared_facade},
    },
    envelope::ray_triangle,
    layout::{IndoorLayout, IndoorManifest},
    objects::Assembly,
};

#[test]
fn square_cuts_keep_the_highlight_metric_uvs_and_winding() {
    for run in [Run::Rail, Run::Post] {
        let axis = match run {
            Run::Rail => Vec3::X,
            Run::Post => Vec3::Y,
        };
        for (width, depth) in [(0.0012, 0.002), (0.004, 0.022), (0.072, 0.11)] {
            let size = match run {
                Run::Rail => Vec3::new(1.78, width, depth),
                Run::Post => Vec3::new(width, 1.78, depth),
            };
            let tf = Transform::from_xyz(-7.1, 2.15, 4.3).with_rotation(Quat::from_euler(
                EulerRot::XYZ,
                0.28,
                1.1,
                -0.37,
            ));
            let mut g = Geometry::default();
            let mut old = Geometry::default();
            Joint {
                butt: true,
                charts: None,
            }
            .cut(&mut g, run, size, tf, 0.002, 0.004);
            Joint {
                butt: false,
                charts: None,
            }
            .cut(&mut old, run, size, tf, 0.002, 0.004);
            assert!(2 * g.indices.len() < old.indices.len());
            assert!(g.positions.len() < old.positions.len());
            let direction = tf.rotation * axis;
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
                let [u, v, w] = tri.map(|i| Vec2::from_array(g.uvs[i as usize]));
                let n = (b - a).cross(c - a);
                assert!(n.length() > 1e-9);
                assert!((u - v).perp_dot(u - w).abs() > 1e-9);
                for &index in tri {
                    let j = index as usize;
                    let p = Vec3::from_array(g.positions[j]);
                    let normal = Vec3::from_array(g.normals[j]);
                    assert!(normal.is_normalized() && normal.dot(n) > 0.);
                    assert!(((p - tf.translation).dot(direction).abs() - 0.89).abs() < 2e-6);
                }
                assert!((u.distance(v) - a.distance(b)).abs() < 3e-6);
                assert!((v.distance(w) - b.distance(c)).abs() < 3e-6);
            }
        }
    }
}

#[test]
fn adjacent_members_use_distinct_texture_cuts_that_stay_attached_to_a_moving_sash() {
    let scene =
        IndoorManifest::generate_with_humans(7200140, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
    let mut facade = shared_facade(&scene, partition_height(&scene));
    let cuts = |f: &Facade, version: u32, tf: Transform| {
        let mut joint = Joint::for_version(version, f);
        std::array::from_fn::<_, 3, _>(|_| {
            let mut member = Geometry::default();
            joint.cut(
                &mut member,
                Run::Post,
                Vec3::new(0.038, 1.4, 0.055),
                tf,
                0.002,
                0.004,
            );
            member
        })
    };
    let plain = cuts(&facade, 529, Transform::IDENTITY);
    let installed = cuts(&facade, 530, Transform::IDENTITY);
    let hinged = cuts(
        &facade,
        530,
        Transform::from_xyz(1., 3., -0.4).with_rotation(Quat::from_rotation_y(-0.42)),
    );
    assert_eq!(plain[0].uvs, plain[1].uvs);
    assert_ne!(installed[0].uvs, installed[1].uvs);
    assert_ne!(installed[1].uvs, installed[2].uvs);
    for ((a, b), c) in plain.iter().zip(&installed).zip(&hinged) {
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.indices, b.indices);
        assert_ne!(b.positions, c.positions);
        assert_eq!(b.uvs, c.uvs);
        let offset = Vec2::from(b.uvs[0]) - Vec2::from(a.uvs[0]);
        assert!(a
            .uvs
            .iter()
            .zip(&b.uvs)
            .all(|(&old, &new)| { (Vec2::from(new) - Vec2::from(old)).distance(offset) < 1e-6 }));
    }
    facade.joinery.as_mut().unwrap().identity ^= 1;
    let other = cuts(&facade, 530, Transform::IDENTITY);
    assert_ne!(installed[0].uvs, other[0].uvs);
}

#[test]
fn stationary_window_joints_close_the_previous_light_leaks() {
    let scene =
        IndoorManifest::generate_with_humans(7200140, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
    let f = shared_facade(&scene, partition_height(&scene));
    let mut positions = vec![];
    let fw = f.frame_width;
    let sash = f.joinery.as_ref().unwrap().seal_width_m * 2.;
    // Sample inside the old 1 mm rail-end and 2 mm stile-end gaps.
    for o in &f.openings {
        for y in [o.min.y + fw * 0.5, o.max.y - fw * 0.5] {
            for x in [o.min.x + fw + 0.0005, o.max.x - fw - 0.0005] {
                positions.push(Vec2::new(x, y));
            }
        }
        for (lo, hi) in f.pane_rectangles(o) {
            for y in [lo.y + 0.001, hi.y - 0.001] {
                for x in [lo.x + sash * 0.5, hi.x - sash * 0.5] {
                    positions.push(Vec2::new(x, y));
                }
            }
            for y in [lo.y + sash * 0.5, hi.y - sash * 0.5] {
                for x in [lo.x + sash + 0.0005, hi.x - sash - 0.0005] {
                    positions.push(Vec2::new(x, y));
                }
            }
        }
    }
    assert!(positions.len() >= 64);
    for version in [FITTED_SECTIONS - 1, FITTED_SECTIONS, MILLED] {
        let mut a = Assembly::default();
        glazing_at_version(&mut a, Transform::IDENTITY, &f, version);
        for &p in &positions {
            for side in [-1., 1.] {
                let eye = p.extend(-f.recess + side * 0.35);
                let ray = -Vec3::Z * side;
                let covered = a.parts.values().any(|mesh| {
                    mesh.indices.as_chunks::<3>().0.iter().any(|tri| {
                        ray_triangle(
                            eye,
                            ray,
                            tri.map(|i| Vec3::from_array(mesh.positions[i as usize])),
                        )
                        .is_some()
                    })
                });
                assert_eq!(
                    covered,
                    version >= FITTED_SECTIONS,
                    "version {version}, {p:?} from {side}"
                );
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
#[ignore = "native lossless close-up of both ends of an entry-side glazing rail"]
fn fitted_corner_shows_the_frame_on_both_sides_of_the_shared_wall() {
    use crate::{
        render::{glass::AnnotationGlass, semantic::SemanticLabel},
        scene::procedural_indoor::motion::capture_tests::{
            aim, camera_config, capture, load, save_color_gallery, visible_labeled_depth_errors,
            SAMPLER,
        },
    };
    let _guard = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(7200140, IndoorLayout::Mixed);
    cfg.annotation_glass = AnnotationGlass::Surface;
    cfg.ssaa_factor = 1;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let shell = room.envelope.as_ref().unwrap();
    let edge = (0..shell.footprint.len())
        .find(|&i| shell.shared_edge(i, room.room_size))
        .unwrap();
    let wall = shell.wall_transform(edge);
    let f = shared_facade(&room, partition_height(&room));
    let o = &f.openings[0];
    let n = wall.rotation * Vec3::Z;
    let targets = [
        o.min.x + f.frame_width + 0.0005,
        o.max.x - f.frame_width - 0.0005,
    ]
    .map(|x| wall.transform_point(Vec3::new(x, o.min.y + f.frame_width * 0.50, -f.recess)));
    let shots = [
        (targets[0] + n * 0.30, targets[0]),
        (targets[1] - n * 0.30, targets[1]),
    ];
    aim(&mut app, &shots, 26.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_SECTION_PNG");
    let expected = SemanticLabel::Window.color().to_linear().to_f32_array();
    let mut stock = Assembly::default();
    glazing_at_version(&mut stock, wall, &f, room.generator_version);
    let label = f.frame_label();
    let triangles: Vec<_> = stock
        .parts
        .iter()
        .filter(|((_, name), _)| name == &label)
        .flat_map(|(_, mesh)| {
            mesh.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| tri.map(|idx| Vec3::from(mesh.positions[idx as usize])))
        })
        .collect();
    let joinery = f.joinery.as_ref().unwrap();
    assert!(joinery.face_bead_fraction > 0.);
    // The room-side shot looks directly at the crown of the moulding.
    // The corridor side sees the plain back of the very same rail.
    for (view, relief) in sample.views.iter().zip([joinery.face_bead_depth_m, 0.]) {
        let errors = visible_labeled_depth_errors(view, &triangles, expected, &[], 8);
        assert!(errors.len() > 200);
        let p99 = errors[errors.len() * 99 / 100];
        eprintln!("rail relief={relief} samples={} p99={p99} m", errors.len());
        assert!(p99 < 0.0001);
        let plane = 0.30 - f.frame_depth * 0.5 - relief;
        let [w, h] = view
            .calibration
            .as_ref()
            .unwrap()
            .image_size
            .map(|v| v as usize);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        for y in h / 2 - 4..h / 2 + 4 {
            for x in w / 2 - 1..=w / 2 {
                let i = w * y + x;
                assert_eq!(sem[i], expected);
                assert!(
                    (depth[i][0] - plane).abs() < 0.0001,
                    "pixel ({x},{y}) depth={} plane={plane}",
                    depth[i][0]
                );
            }
        }
    }
}

#[test]
fn integral_face_beads_keep_the_measured_width_without_a_second_skin() {
    for run in [Run::Rail, Run::Post] {
        let (axis, across) = match run {
            Run::Rail => (Vec3::X, Vec3::Y),
            Run::Post => (Vec3::Y, Vec3::X),
        };
        for width in [0.02, 0.0335, 0.08] {
            let size = axis * 1.372 + across * width + Vec3::Z * 0.064;
            for depth in [0.002, 0.0031, 0.008] {
                for fraction in [0.18, 0.39, 0.52] {
                    let mut mesh = Geometry::default();
                    let bead = Vec2::new(fraction * width, depth);
                    Joint {
                        butt: true,
                        charts: None,
                    }
                    .frame(
                        &mut mesh,
                        run,
                        size,
                        Transform::IDENTITY,
                        Some(bead),
                    );
                    // Two separate rounded strips used 96 triangles, plus
                    // a hidden plane across the base of the applied strip.
                    assert!(mesh.indices.len() < 96 * 3);
                    let point = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
                    for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
                        let normal = (point(b) - point(a)).cross(point(c) - point(a));
                        let uv = |i: u32| Vec2::from_array(mesh.uvs[i as usize]);
                        assert!((uv(b) - uv(a)).perp_dot(uv(c) - uv(a)).abs() > 1e-9);
                        for index in [a, b, c] {
                            let n = Vec3::from_array(mesh.normals[index as usize]);
                            assert!(n.is_normalized() && n.dot(normal) > 0.);
                        }
                        assert!((point(a).distance(point(b)) - uv(a).distance(uv(b))).abs() < 1e-6);
                    }
                    for j in -50i32..=50 {
                        let x = j as f32 * bead.x / 100.;
                        let eye = axis * 0.34 + across * x + Vec3::Z;
                        let mut hits = mesh
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(|tri| ray_triangle(eye, Vec3::NEG_Z, tri.map(point)))
                            .collect::<Vec<_>>();
                        hits.sort_by(f32::total_cmp);
                        hits.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
                        assert_eq!(hits.len(), 2, "{size:?} {bead:?} {x} {hits:?}");
                        assert!((hits[1] - 1.032).abs() < 1e-6);
                        let height = 0.968 - hits[0];
                        assert!((0.5 * depth - 1e-6..=depth + 1e-6).contains(&height));
                        if j == 0 {
                            assert!((height - depth).abs() < 1e-6);
                        }
                        if j.abs() == 50 {
                            assert!((height - depth * 0.5).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }
}
