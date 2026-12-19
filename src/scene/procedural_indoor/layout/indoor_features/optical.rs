//! Calibrated views from clear positions on each side of an installation.
//! Use real placed objects, including their final surface and support IDs.
use super::*;
use crate::{
    render::semantic::SemanticLabel,
    scene::procedural_indoor::{
        cameras::clearance::Clearance,
        materials::art::mural::Mural,
        motion::capture_tests::{aim, camera_config, capture, load, object_depth_errors, SAMPLER},
        objects::audit,
        objects::presentation::artwork,
        plants::landscape::optical::{wall_depth, wall_mesh},
    },
};

pub(in crate::scene::procedural_indoor::layout) fn angles(
    room: &IndoorManifest,
    o: &IndoorObject,
) -> Option<[(Vec3, Vec3); 2]> {
    let center = o.position + Vec3::Y * (0.5 * o.size.y);
    let size = (o.size.x * 0.83).max(1.19 * o.size.y).max(0.52);
    let tf = o.transform();
    let clearance = Clearance::default();
    let mut obstacles = room.camera_obstacles();
    obstacles.extend(room.humans.iter().map(|h| h.bounds()));
    obstacles.extend(
        room.objects
            .iter()
            .filter(|v| v.id != o.id)
            .flat_map(IndoorObject::obstacle_bounds),
    );
    let open = |eye: Vec3| {
        if !clearance.point_clear(room, eye) {
            return false;
        }
        // Clear endpoints may straddle a return in a concave room.
        let delta = center - eye;
        if room.envelope.as_ref().is_some_and(|shell| {
            shell
                .ray_hit_before(
                    room.room_size,
                    [room.door_x, room.entry_width(), room.entry_height()],
                    eye,
                    delta.normalize(),
                    delta.length() * 0.99,
                )
                .is_some()
        }) {
            return false;
        }
        let inv = delta.recip();
        !obstacles.iter().any(|&(a, b)| {
            let min = (a - eye) * inv;
            let max = (b - eye) * inv;
            let entry = min.min(max).max_element().max(0.);
            let exit = min.max(max).min_element().min(0.99);
            entry < exit
        })
    };
    let choose = |hand: f32, width: f32| {
        for mul in [1., 0.81, 1.18, 0.68, 1.38] {
            let distance = size * width * mul;
            for u in [0.27, 0.54, 0.79, 0.15] {
                let lateral = tf.rotation * Vec3::new(u * hand * distance, 0., distance);
                let eye = center + lateral;
                let y = if o.support.is_some() {
                    eye.y + (distance * 0.28).min(0.38)
                } else {
                    eye.y * 0.74 + 1.58 * 0.26
                };
                for h in [y, y + 0.27, y - 0.21, 1.59, 1.83] {
                    if open(eye.with_y(h)) {
                        return Some((eye.with_y(h), center));
                    }
                }
            }
        }
        None
    };
    Some([choose(1., 1.)?, choose(-1., 1.42)?])
}

#[test]
#[ignore = "lossless photographic, semantic and linear depth samples in real indoor rooms"]
fn indoor_living_wall_relief_standing_frame_and_split_canvas_match_both_views() {
    let _guard = SAMPLER.lock().unwrap();
    for seed in [
        317211, 317185, 317182, 317215, 317330, 317382, 317218, 317246,
    ] {
        let mut cfg = camera_config(seed, IndoorLayout::Mixed);
        cfg.indoor_human_density = 0.45;
        let modes = cfg.render_modes.clone();
        let (mut app, s) = load(cfg);
        let o = s
            .objects
            .iter()
            .find(|o| {
                !o.neighbor
                    && match seed {
                        317211 => garden::stock(o).is_some(),
                        317185 => relief::applies(o) && o.variant == relief::ROUNDELS,
                        317182 => artwork::stand::applies(o),
                        317215 => artwork::canvas_set(o).is_some() && o.size.x * o.size.y > 2.,
                        317382 => artwork::weaving::applies(o),
                        317218 => garden::stock(o).is_some() && s.partition_art_backed(o),
                        317246 => artwork::canvas_set(o).is_some() && s.partition_art_backed(o),
                        _ => o.kind == ObjectKind::Sculpture && o.support.is_some(),
                    }
            })
            .unwrap_or_else(|| panic!("missing work in {seed}"));
        let eyes = angles(&s, o).unwrap_or_else(|| panic!("no paired sightline {seed}"));
        aim(&mut app, &eyes, 57.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), 2);
        let green = garden::stock(o).map(|_| wall_mesh(o, s.generator_version));
        for (view, v) in sample.views.iter().enumerate() {
            let eye = Mat4::from_cols_array_2d(&v.world_from_view)
                .w_axis
                .truncate();
            assert!(eye.distance(eyes[view].0) < 1e-4 && s.camera_clear(eye));
            if let Some(mesh) = &green {
                let (pixels, n, hits) = wall_depth(v, o, mesh);
                eprintln!("{seed} view {view}: {pixels} plant pixels {hits}/{n} agree");
                assert!(pixels > 350 && n >= 32 && hits * 10 >= n * 9);
            } else {
                let label = if o.kind == ObjectKind::Sculpture {
                    SemanticLabel::Sculpture
                } else {
                    SemanticLabel::Picture
                };
                let errors = object_depth_errors(&s, o, v, &label);
                assert!(
                    errors.len() > 45,
                    "{seed} view {view} {} matches",
                    errors.len()
                );
                let p95 = errors[errors.len() * 95 / 100];
                eprintln!(
                    "{seed} view {view} {label:?} {} matches p95 {p95} m",
                    errors.len()
                );
                assert!(p95 < 0.001);
            }
        }
    }
}

fn mural_bay(scene: &IndoorManifest, m: Mural) -> IndoorObject {
    let e = scene.envelope.as_ref().unwrap();
    // The mural is a finish on an existing wall. Use a temporary envelope
    // only to pick sight lines, then intersect the real plaster triangles.
    let mut bay = audit::fixture(ObjectKind::WallArt, scene.seed);
    let tf = e.wall_transform(m.edge);
    bay.position = tf.transform_point(Vec3::new(0., m.bottom, 0.035));
    bay.yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
    bay.id = usize::MAX;
    bay.size = Vec3::new(m.width, m.top - m.bottom, 0.06);
    bay
}

#[test]
fn a_clear_view_of_a_mural_stays_inside_the_recessed_facade() {
    let scene =
        IndoorManifest::generate_with_humans(317485, IndoorLayout::Mixed, 0.65, 0, 0.45).unwrap();
    let bay = mural_bay(&scene, Mural::sample(&scene).unwrap());
    let e = scene.envelope.as_ref().unwrap();
    let eyes = angles(&scene, &bay).expect("two angles on the painted bay");
    for (eye, center) in eyes {
        assert!(scene.camera_clear(eye));
        assert!(polygon::segment_inside(
            &e.footprint,
            eye.xz(),
            center.xz(),
            0.
        ));
    }
}

#[test]
#[ignore = "lossless capture of painted wall with a real aperture under a sloping ceiling"]
fn mural_keeps_the_wall_depth_and_semantics_from_both_sides_of_the_bay() {
    use crate::scene::procedural_indoor::{
        envelope::construction, materials::Surface, motion::capture_tests::labeled_depth_errors,
    };
    let _guard = SAMPLER.lock().unwrap();
    let seed = 317282;
    let mut cfg = camera_config(seed, IndoorLayout::Mixed);
    cfg.indoor_human_density = 0.45;
    let modes = cfg.render_modes.clone();
    let (mut app, scene) = load(cfg);
    let m = Mural::sample(&scene).unwrap();
    let e = scene.envelope.as_ref().unwrap();
    assert!(e.ceiling_drop.length() > 0.1);
    let w = e.walls.iter().find(|w| w.edge == m.edge).unwrap();
    assert!(w.aperture_bounds().next().is_some());
    let bay = mural_bay(&scene, m);
    let eyes = angles(&scene, &bay).unwrap();
    let shell = construction::build(&scene);
    let g = &shell.parts[&(Surface::Art, format!("wall#finish{}", m.slot))];
    let triangles = g
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|v| Vec3::from_array(g.positions[v as usize])))
        .collect::<Vec<_>>();
    aim(&mut app, &eyes, 57.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    for (view, (eye, _)) in sample.views.iter().zip(eyes) {
        assert!(scene.camera_clear(eye));
        let errors = labeled_depth_errors(
            view,
            &triangles,
            SemanticLabel::Wall.color().to_linear().to_f32_array(),
        );
        assert!(errors.len() > 100, "{} hits", errors.len());
        let p95 = errors[errors.len() * 95 / 100];
        eprintln!("mural {seed}, {} wall hits, p95 {p95} m", errors.len());
        assert!(p95 < 0.001);
    }
}

#[test]
#[ignore = "offscreen RGB, semantic class and metric depth on both sides of a real exhibit"]
fn double_sided_hangings_keep_picture_and_backing_surfaces_aligned() {
    let _guard = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(336499, IndoorLayout::Gallery);
    cfg.indoor_human_density = 0.45;
    let modes = cfg.render_modes.clone();
    let (mut app, scene) = load(cfg);
    let (o, eyes) = scene
        .objects
        .iter()
        .find_map(|o| {
            if o.kind != ObjectKind::ExhibitionPanel {
                return None;
            }
            let mut back = o.clone();
            back.yaw += std::f32::consts::PI;
            Some((o, [angles(&scene, o)?[0], angles(&scene, &back)?[0]]))
        })
        .expect("clear approaches to both faces");
    aim(&mut app, &eyes, 58.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    for (view, (eye, _)) in sample.views.iter().zip(eyes) {
        assert!(scene.camera_clear(eye));
        let actual = Mat4::from_cols_array_2d(&view.world_from_view)
            .w_axis
            .truncate();
        assert!(actual.distance(eye) < 1e-4);
        for label in [SemanticLabel::Picture, SemanticLabel::RoomDivider] {
            let errors = object_depth_errors(&scene, o, view, &label);
            assert!(errors.len() > 40, "{label:?} {} matches", errors.len());
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!("{label:?} {} matches p95 {p95} m", errors.len());
            assert!(p95 < 0.001);
        }
    }
}
