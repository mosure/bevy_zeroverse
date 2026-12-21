use super::*;
use crate::{
    render::{glass::AnnotationGlass, semantic::SemanticLabel},
    scene::procedural_indoor::{
        layout::IndoorLayout,
        motion::capture_tests::{
            aim, camera_config, capture, load, save_color_gallery, visible_labeled_depth_errors,
            SAMPLER,
        },
        program::hallway::front_normal,
    },
};

#[test]
#[ignore = "native lossless RGB, semantic and metric depth on a furnished glazed frontage"]
fn fitted_transom_and_closed_jamb_reveal_match_the_captured_first_surface() {
    let _session = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(7202844, IndoorLayout::Hallway);
    cfg.ssaa_factor = 1;
    cfg.annotation_glass = AnnotationGlass::Surface;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let p = room.program.as_ref().unwrap();
    let (wall, joints) = p.partitions[3].fitted_to_junctions(&p.partitions, room.generator_version);
    let h = room.room_size.y;
    let band = Band::fit(
        &wall,
        wall.panel_spans()[0],
        h,
        InteriorGlazing::for_scene(&room),
        &joints,
    );
    assert!(band.columns >= 2 && wall.door_overlight.is_none() && wall.arch_rise == 0.);
    let side = front_normal(&p.zones[0], &wall).unwrap();
    let n = if wall.axis == 0 { Vec3::X } else { Vec3::Z } * side;
    let bar = wall.position(
        band.post(1).element_sum() * 0.5,
        band.cross.unwrap().element_sum() * 0.5,
    );
    // On the strip between the old lintel and its adjoining pier.
    let reveal = wall.position(
        wall.door_center + wall.door_width * 0.5 + JAMB_CUT * 0.5,
        wall.door_height + 0.48,
    );
    let shots = [(bar + n * 1.19, bar), (reveal + n * 0.98, reveal)];
    aim(&mut app, &shots, 50.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_FRONTAGE_PNG");
    let mut a = Assembly::default();
    wall.build_with_finishes(h, &mut a, p.finishes.as_ref(), &joints, None);
    for (view, (tag, kind, target)) in sample.views.iter().zip([
        ("window", SemanticLabel::Window, bar),
        ("wall", SemanticLabel::Wall, reveal),
    ]) {
        let mesh: Vec<_> = a
            .parts
            .iter()
            .filter(|((_, name), _)| name.split('#').next() == Some(tag))
            .flat_map(|(_, g)| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|tri| tri.map(|i| Vec3::from_array(g.positions[i as usize])))
            })
            .collect();
        let expected = kind.color().to_linear().to_f32_array();
        let errors = visible_labeled_depth_errors(view, &mesh, expected, &[], 5);
        assert!(errors.len() > 300);
        let p99 = errors[errors.len() * 99 / 100];
        eprintln!("{tag} samples={} p99={p99} m", errors.len());
        assert!(p99 < 0.001);
        let k = view.calibration.as_ref().unwrap();
        let [w, h] = k.image_size.map(|x| x as usize);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let dep = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        for y in h / 2 - 1..=h / 2 {
            for x in w / 2 - 1..=w / 2 {
                let index = y * w + x;
                assert_eq!(sem[index], expected);
                let point = world.transform_point3(Vec3::from(
                    k.unproject([x as f32 + 0.5, y as f32 + 0.5], dep[index][0])
                        .unwrap(),
                ));
                let depth = n.dot(point - target);
                assert!(
                    depth > 0.035 && depth <= wall.thickness * 0.5 + 0.0001,
                    "{kind:?} centre depth={depth}"
                );
            }
        }
    }
}

#[test]
#[ignore = "native lossless views of an etched divider from opposite sides"]
fn both_faces_of_a_privacy_strip_keep_the_metric_glass_surface() {
    let _session = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(7201463, IndoorLayout::Mixed);
    cfg.ssaa_factor = 1;
    cfg.annotation_glass = AnnotationGlass::Surface;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let g = InteriorGlazing::for_scene(&room).unwrap();
    let film = g.divider_film.unwrap();
    let wall = &room.program.as_ref().unwrap().partitions[0];
    let pane = wall
        .fitted_panes(&room)
        .into_iter()
        .find(|p| p.contains(Vec2::new(-7.57, film.band_m.element_sum() * 0.5)))
        .unwrap();
    let target = wall.position(pane.center().x, film.band_m.element_sum() * 0.5);
    let n = Vec3::X;
    let distance = 0.75;
    let shots = [
        (target + n * distance, target),
        (target - n * distance, target),
    ];
    aim(&mut app, &shots, 56.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_BOTH_PNG");
    let expected = SemanticLabel::Window.color().to_linear().to_f32_array();
    for view in &sample.views {
        let [w, h] = view
            .calibration
            .as_ref()
            .unwrap()
            .image_size
            .map(|v| v as usize);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depths = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        // Trace a vertical strip crossing several etched and clear bands.
        for y in h / 4..3 * h / 4 {
            let i = y * w + w / 2;
            assert_eq!(sem[i], expected);
            assert!((depths[i][0] - (distance - PANE_THICKNESS_M * 0.5)).abs() < 0.0001);
        }
    }
}

#[test]
#[ignore = "native calibrated parallax at the return behind an interior window"]
fn divider_bearing_and_adjacent_glass_capture_at_their_distinct_planes() {
    let _session = SAMPLER.lock().unwrap();
    let mut cfg = camera_config(7_200_052, IndoorLayout::Mixed);
    cfg.ssaa_factor = 1;
    cfg.annotation_glass = AnnotationGlass::Surface;
    let modes = cfg.render_modes.clone();
    let (mut app, room) = load(cfg);
    let walls = &room.program.as_ref().unwrap().partitions;
    let (wall, branch) = (&walls[0], &walls[1]);
    assert_eq!((wall.axis, branch.axis), (0, 1));
    assert!((branch.start - wall.coordinate).abs() < 0.0001);
    let y = wall.sill + 0.56 * wall.glazing_height(room.room_size.y);
    let target = wall.position(branch.coordinate, y);
    let panes = wall.fitted_panes(&room);
    let shots = [
        (target - Vec3::X, target),
        (target - Vec3::X + Vec3::Z * 0.52, target),
    ];
    aim(&mut app, &shots, 51.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_BEARING_PNG");
    let expected = SemanticLabel::Window.color().to_linear().to_f32_array();
    for view in &sample.views {
        let k = view.calibration.as_ref().unwrap();
        let [w, h] = k.image_size.map(|v| v as usize);
        let z = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let sem = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let eye = world.transform_point3(Vec3::ZERO);
        let mut seen = [0, 0];
        for x in 0..w {
            let i = h / 2 * w + x;
            let at = [x as f32 + 0.5, (h / 2) as f32 + 0.5];
            let ray = world.transform_vector3(Vec3::from(k.unproject(at, 1.).unwrap()));
            // Classify analytically at each design plane, independently of
            // what the renderer reports. Exclude edges occluded by the bead.
            let cross = |d: f32| eye + ray * ((wall.coordinate - d * 0.5 - eye.x) / ray.x);
            let glass = cross(PANE_THICKNESS_M);
            let (slot, plane) =
                if (cross(wall.thickness).z - branch.coordinate).abs() < branch.thickness * 0.45 {
                    (0, wall.thickness)
                } else if (glass.z - branch.coordinate).abs() < 0.45
                    && panes.iter().any(|r| {
                        r.contains(glass.zy() - Vec2::splat(0.075))
                            && r.contains(glass.zy() + Vec2::splat(0.075))
                    })
                {
                    (1, PANE_THICKNESS_M)
                } else {
                    continue;
                };
            let p = world.transform_point3(Vec3::from(k.unproject(at, z[i][0]).unwrap()));
            assert_eq!(sem[i], expected);
            assert!((p.x - wall.coordinate + plane * 0.5).abs() < 0.0001);
            seen[slot] += 1;
        }
        eprintln!("post and adjacent glass centre-row hits {seen:?}");
        assert!(seen[0] >= 12 && seen[1] >= 40);
    }
}
