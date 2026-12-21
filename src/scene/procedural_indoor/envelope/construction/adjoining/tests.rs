use super::*;
use crate::scene::procedural_indoor::{envelope::tests::ray_triangle, layout::IndoorLayout};

fn skirting_top(scene: &IndoorManifest) -> f32 {
    if !scene
        .adjoining_elevation
        .as_ref()
        .is_some_and(|e| e.continue_skirting)
    {
        return 0.;
    }
    TrimProgram::for_scene(scene)
        .and_then(|trim| trim.base.as_ref().map(|s| trim.joint_m + s.height_m))
        .unwrap_or(0.)
}

fn hits(mesh: &Geometry, origin: Vec3, direction: Vec3) -> Vec<f32> {
    let mut hits: Vec<_> = mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|t| {
            ray_triangle(
                origin,
                direction,
                t.map(|i| Vec3::from(mesh.positions[i as usize])),
            )
        })
        .collect();
    hits.sort_by(f32::total_cmp);
    hits.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    hits
}

#[test]
fn adjoining_panes_replace_wall_stock_and_close_their_openings_at_the_archived_recess() {
    let mut apertures = 0;
    let mut high_sills = 0;
    let mut closed = 0;
    let mut edges = std::collections::BTreeSet::new();
    for seed in 44300..44396 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let e = scene.envelope.as_ref().unwrap();
        let elevation = scene.adjoining_elevation.as_ref().unwrap();
        let Some(w) = &elevation.windows else {
            closed += 1;
            continue;
        };
        w.validate(&scene).unwrap();
        let (p, q) = w.endpoints(&scene).unwrap();
        let frame = polygon::wall_frame(p, q);
        let outward = frame.rotation * Vec3::NEG_Z;
        edges.insert((outward.x.round() as i8, outward.z.round() as i8));
        let mut a = Assembly::default();
        perimeter(
            &mut a,
            &scene,
            e,
            &scene.adjoining_space().footprint(scene.room_size),
            Mural::placements(&scene)[1],
        );
        let plaster = &a.parts[&(Surface::Paint, "wall#exterior".into())];
        let base = skirting_top(&scene);
        // With cladding, the first hit below the sill is a board or the
        // bottom of a joint. The outer face and jambs remain plaster.
        let through_wall = |origin| {
            let mut layers: Vec<_> = a
                .parts
                .iter()
                .filter(|((_, tag), _)| tag.starts_with("wall#") && tag.ends_with("#exterior"))
                .flat_map(|(_, g)| hits(g, origin, outward))
                .collect();
            layers.sort_by(f32::total_cmp);
            layers
        };
        let relief =
            AdjoiningPanels::sample(&scene, &scene.adjoining_space().footprint(scene.room_size))
                .filter(|p| p.edge == w.edge || p.return_edge == Some(w.edge))
                .map_or(0., |p| p.board.joint_depth_m);
        for o in &w.facade.openings {
            apertures += 1;
            high_sills += usize::from(o.min.y > 1.5);
            let label = format!(
                "window#glazing{}#exterior",
                o.glazing.as_ref().unwrap().identity
            );
            let pane = &a.parts[&(Surface::Glass, label)];
            for (lo, hi) in w.facade.pane_rectangles(o) {
                assert!(hi.y - lo.y < 3.6, "{seed}: oversize undivided glass unit");
                let x = lo.lerp(hi, 0.43);
                let from = frame.transform_point(x.extend(0.23));
                assert!(through_wall(from).is_empty(), "{seed}: uncut opening");
                let t = hits(pane, from, outward);
                assert_eq!(t.len(), 2, "{seed}: missing glass face");
                assert!((t[1] - t[0] - o.glazing.as_ref().unwrap().thickness_m).abs() < 1e-5);
                assert!(t[0] > 0.23 && t[1] < 0.23 + e.wall_thickness());
            }
            let y = (o.min.y + o.max.y) * 0.5;
            let jamb =
                frame.transform_point(Vec3::new(o.min.x + 0.09, y, -0.5 * e.wall_thickness()));
            let side = hits(plaster, jamb, frame.rotation * Vec3::NEG_X);
            assert!((side[0] - 0.09).abs() < 1e-5, "{seed}: open jamb");
            // The back of a projecting baseboard is another closed solid.
            // Test the wall in the space between it and the sill.
            assert!(o.min.y > base + 0.04);
            let below = frame.transform_point(Vec3::new(
                (o.min.x + o.max.x) * 0.5,
                (base + o.min.y) * 0.5,
                0.23,
            ));
            let t = through_wall(below);
            assert_eq!(t.len(), 2, "{seed}: {t:?}");
            assert!((0.23 - 1e-5..=0.23 + relief + 1e-5).contains(&t[0]));
            assert!((t[1] - 0.23 - e.wall_thickness()).abs() < 1e-5);
        }
    }
    assert!(
        (20..64).contains(&closed) && apertures >= 45 && high_sills > 4 && edges.len() >= 3,
        "{closed} sealed, {apertures} openings, {high_sills} clerestories, {edges:?}"
    );
}

#[test]
fn the_skirting_is_one_closed_run_at_both_kinds_of_corner() {
    use crate::scene::procedural_indoor::layout::{AdjoiningReturn, AdjoiningSpace};
    use std::collections::BTreeMap;
    let trim = (0..100)
        .map(TrimProgram::sample)
        .find(|t| t.base.is_some())
        .unwrap();
    for positive_x in [false, true] {
        let bay = AdjoiningSpace {
            depth_m: 2.7,
            side_return: Some(AdjoiningReturn {
                positive_x,
                split_x_m: 0.7,
                extra_depth_m: 1.4,
            }),
            ..default()
        };
        let size = Vec3::new(8., 3., 7.);
        let mut a = Assembly::default();
        skirting::build(
            &mut a,
            &bay.footprint(size),
            trim.joint_m,
            trim.base.as_ref().unwrap(),
            None,
            0,
        );
        let mesh = a.parts.values().next().unwrap();
        let nearest = mesh
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        assert!((nearest - size.z * 0.5 - SHARED_WALL_THICKNESS_M - 0.002).abs() < 1e-6);
        // Spatial welding ignores the necessary normal and UV splits along a
        // mitre. Every edge must occur twice with opposite orientation.
        let mut incidence = BTreeMap::new();
        for t in mesh.indices.as_chunks::<3>().0 {
            let p = t.map(|i| Vec3::from(mesh.positions[i as usize]));
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            assert!(cross.is_finite() && cross.length_squared() > 1e-14);
            assert!(cross.dot(Vec3::from(mesh.normals[t[0] as usize])) > 0.);
            let pos = p.map(|v| v.to_array().map(|x| x.to_bits()));
            for i in 0..3 {
                let (a, b) = (pos[i], pos[(i + 1) % 3]);
                let (pair, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
                let counter = incidence.entry(pair).or_insert((0, 0));
                counter.0 += 1;
                counter.1 += sign;
            }
        }
        assert!(incidence.values().all(|v| *v == (2, 0)));
    }
}

#[test]
fn adjoining_finishes_are_cut_to_stock_and_do_not_move_the_wall_plane() {
    use crate::scene::procedural_indoor::{
        materials::{art, finish_slot},
        objects::part_label,
    };
    let mut returns = 0;
    let mut glazed = 0;
    let mut plain = 0;
    let mut stocks = std::collections::BTreeSet::new();
    let mut murals = 0;
    let mut samples = 0;
    for seed in 74124..74316 {
        let mut scene =
            IndoorManifest::furnished_fixture(543, seed, IndoorLayout::Mixed, 0.65, 0.).unwrap();
        let outline = scene.adjoining_space().footprint(scene.room_size);
        let selection = AdjoiningPanels::sample(&scene, &outline);
        let [main, work] = Mural::placements(&scene);
        assert!(main.is_none() || work.is_none());
        scene.generator_version = 542;
        assert_eq!(AdjoiningPanels::sample(&scene, &outline), None);
        assert_eq!(Mural::placements(&scene), [main, None]);
        scene.generator_version = 543;
        assert_eq!(Mural::placements(&scene), [main, work]);
        assert_eq!(AdjoiningPanels::sample(&scene, &outline), selection);
        if selection.is_none() && work.is_none() {
            plain += 1;
            continue;
        }
        let mut a = Assembly::default();
        perimeter(
            &mut a,
            &scene,
            scene.envelope.as_ref().unwrap(),
            &outline,
            work,
        );
        let window = scene.adjoining_elevation.as_ref().unwrap().windows.as_ref();
        if let Some(m) = work {
            assert!(m.edge > 0 && window.is_none_or(|w| w.edge != m.edge));
            assert_eq!(
                art::sheets::formats(&scene)[m.slot],
                art::sheets::Format::Plaster(m.aspect())
            );
            let tf = polygon::wall_frame(outline[m.edge], outline[(m.edge + 1) % outline.len()]);
            let g = &a.parts[&(Surface::Art, format!("wall#finish{}", m.slot))];
            assert!(!g.positions.is_empty());
            for (&point, uv) in g.positions.iter().zip(&g.uvs) {
                let local = tf.rotation.inverse() * (Vec3::from(point) - tf.translation);
                assert!(local.z.abs() < 3e-5 && local.y >= m.bottom - 3e-5);
                assert!((uv[0] - 0.5 - local.x / m.width).abs() < 1e-5);
                assert!((uv[1] - (m.top - local.y) / (m.top - m.bottom)).abs() < 1e-5);
            }
            murals += 1;
        }
        let Some(run) = selection else { continue };
        assert!(run.edge > 0);
        assert!(run.board.valid());
        stocks.insert(format!("{:?}", run.board.stock));
        let length = |e: usize| outline[e].distance(outline[(e + 1) % outline.len()]);
        let base = skirting_top(&scene);
        let mut cost = 0;
        if let Some(side) = run.return_edge {
            returns += 1;
            assert!(side > 0 && side.abs_diff(run.edge) == 1);
            // Compare groove locations unfolded around the turn, modulo one panel.
            let before = side.min(run.edge);
            let after = side.max(run.edge);
            let phase = |e| run.at(e, &outline).unwrap().phase;
            let wraps = phase(after) - phase(before)
                + 0.5 * (length(before) + length(after)) / run.board.module_width_m;
            assert!((wraps - wraps.round()).abs() < 1e-5);
        }
        for (edge, (p, q)) in polygon::edges(&outline).enumerate() {
            let Some(s) = run.at(edge, &outline) else {
                continue;
            };
            cost += (length(edge) / s.module_width_m).ceil() as usize + 1;
            let glass = window.filter(|w| w.edge == edge);
            let label = format!(
                "wall#finish{}{}",
                s.finish_slot,
                if glass.is_some() { "#exterior" } else { "" }
            );
            assert_eq!(part_label(&label), "wall");
            assert_eq!(finish_slot(s.stock.surface(), &label), Some(s.finish_slot));
            let board = &a.parts[&(s.stock.surface(), label)];
            let frame = polygon::wall_frame(p, q);
            let out = frame.rotation * Vec3::NEG_Z;
            if let Some(w) = glass {
                glazed += 1;
                for hole in &w.facade.openings {
                    let eye = frame.transform_point(hole.min.lerp(hole.max, 0.41).extend(0.15));
                    assert!(hits(board, eye, out).iter().all(|&t| t > 0.20));
                }
            }
            let max_y = scene.ceiling_height(p).min(scene.ceiling_height(q));
            for f in [0.18, 0.37, 0.79] {
                let x = (f - 0.5) * length(edge);
                let top = s.height_m.min(max_y);
                for y in [base + 0.47 * (top - base), top + 0.41 * (max_y - top)] {
                    if max_y - y < 0.01
                        || glass.is_some_and(|w| {
                            w.facade.openings.iter().any(|hole| {
                                x > hole.min.x - 0.01
                                    && x < hole.max.x + 0.01
                                    && y > hole.min.y - 0.01
                                    && y < hole.max.y + 0.01
                            })
                        })
                    {
                        continue;
                    }
                    let eye = frame.transform_point(Vec3::new(x, y, 0.18));
                    let layers: Vec<_> = a
                        .parts
                        .iter()
                        .filter(|((_, l), _)| part_label(l) == "wall")
                        .flat_map(|((surface, label), g)| {
                            hits(g, eye, out)
                                .into_iter()
                                .filter(|&d| d < 0.21)
                                .map(move |d| (d, *surface, label))
                        })
                        .collect();
                    assert_eq!(
                        layers.len(),
                        1,
                        "seed {seed}, wall {edge} at {x}/{y} {layers:?}"
                    );
                    let (d, surface, label) = layers[0];
                    assert!((0.17997..=0.18003 + s.joint_depth_m).contains(&d));
                    if y < top && (d - 0.18).abs() < 1e-5 {
                        assert_eq!(surface, s.stock.surface());
                        assert_eq!(finish_slot(surface, label), Some(s.finish_slot));
                    }
                    samples += 1;
                }
            }
        }
        assert!(cost <= 36);
    }
    eprintln!("adjoining stock={stocks:?} returns={returns} window runs={glazed} plain={plain} murals={murals} rays={samples}");
    assert_eq!(stocks.len(), 3);
    assert!(returns > 6 && glazed > 4 && plain > 32 && murals > 5 && samples > 220);
}
