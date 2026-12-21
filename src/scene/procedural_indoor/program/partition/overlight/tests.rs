use super::*;
use crate::scene::procedural_indoor::{
    architecture::doors::DoorProgram, envelope::ray_triangle, objects::part_label,
};
use std::collections::BTreeSet;

fn fixture(axis: usize) -> Partition {
    Partition {
        access: Default::default(),
        axis,
        coordinate: 0.,
        start: -2.7,
        end: 2.7,
        door_center: 0.16,
        door_width: 1.43,
        door_height: 2.15,
        arch_rise: 0.,
        door: Some(DoorProgram::sample(67, DoorMechanism::Paired)),
        thickness: 0.14,
        sill: 0.83,
        glazing_fraction: 0.56,
        mullion_pitch: 0.98,
        transom_fraction: None,
        door_overlight: Some(DoorOverlight {
            bottom_m: 2.24,
            top_m: 2.67,
            frame_width_m: 0.039,
            frame_depth_m: 0.071,
            frame_offset_m: -0.022,
            glass_gauge: SheetGauge::Eight,
            division: OverlightDivision::Triple([0.29, 0.66]),
        }),
    }
}

#[test]
fn fitted_panes_and_seals_fill_the_aperture_and_match_first_surfaces() {
    for axis in [0, 1] {
        let w = fixture(axis);
        for division in [
            OverlightDivision::Single,
            OverlightDivision::Pair(0.45),
            OverlightDivision::Triple([0.29, 0.66]),
        ] {
            let mut wall = w.clone();
            let light = DoorOverlight {
                division,
                ..w.door_overlight.unwrap()
            };
            wall.door_overlight = Some(light);
            let mut mesh = Assembly::default();
            wall.build(3.2, &mut mesh);
            let n = if axis == 0 { Vec3::X } else { Vec3::Z };
            let mut panes = 0;
            let mut area = 0.;
            light.pieces(&wall, 3.2, |kind, c, s| {
                assert!(s.cmpgt(Vec3::ZERO).all() && c.is_finite());
                let (width, depth) = if axis == 0 { (s.z, s.x) } else { (s.x, s.z) };
                area += width * s.y;
                if kind == Part::Pane {
                    panes += 1;
                    assert_eq!(depth, light.glass_gauge.metres());
                }
                for side in [-1., 1.] {
                    let origin = c + n * side * 0.35;
                    let ray = -n * side;
                    let (dist, (surface, label)) = mesh
                        .parts
                        .iter()
                        .filter_map(|(key, g)| {
                            g.indices
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .filter_map(|tri| {
                                    ray_triangle(
                                        origin,
                                        ray,
                                        tri.map(|i| Vec3::from_array(g.positions[i as usize])),
                                    )
                                })
                                .min_by(f32::total_cmp)
                                .map(|d| (d, key))
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap();
                    assert_eq!(part_label(label), kind.label(), "{kind:?} {origin:?}");
                    assert_eq!(*surface == Surface::GlassInterior, kind == Part::Pane);
                    assert!(
                        (dist - (0.35 - depth * 0.5)).abs() < 2e-5,
                        "{kind:?} depth {dist}"
                    );
                }
            });
            assert_eq!(panes, division.panes());
            let full =
                (wall.door_width + 2. * JAMB_CUT) * (3.2 - wall.door_height - FRAME_WIDTH_M * 0.5);
            assert!(
                (area - full).abs() < 2e-5,
                "unfilled or overlapping section"
            );
        }
    }
}

#[test]
fn wood_rails_and_mullions_follow_the_actual_length_of_each_member() {
    let mut finish = InteriorGlazing::sample(17);
    finish.frame = Surface::WoodEdge;
    for wall_axis in [0, 1] {
        let wall = fixture(wall_axis);
        let light = wall.door_overlight.unwrap();
        let mut a = Assembly::default();
        light.build(
            &wall,
            3.2,
            &mut a,
            Some(&finish),
            super::super::frontage::PROFILED,
        );
        let label = format!("door_frame#finish{}", finish.joinery.frame_finish_slot);
        let g = &a.parts[&(Surface::WoodEdge, label)];
        let along = if wall_axis == 0 { Vec3::Z } else { Vec3::X };
        let normal = if wall_axis == 0 { Vec3::X } else { Vec3::Z };
        let mut faces = [0; 2];
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| i as usize);
            if Vec3::from_array(g.normals[a]).dot(normal) < 0.99 {
                continue;
            }
            let p = [a, b, c].map(|i| Vec3::from_array(g.positions[i]));
            let s = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            let vertical = s.y > s.dot(along);
            let length = if vertical { Vec3::Y } else { along };
            for (i, j) in [(a, b), (b, c), (c, a)] {
                let edge = Vec3::from_array(g.positions[j]) - Vec3::from_array(g.positions[i]);
                assert!(((g.uvs[j][1] - g.uvs[i][1]).abs() - edge.dot(length).abs()).abs() < 1e-5);
            }
            faces[usize::from(vertical)] += 1;
        }
        assert!(faces.iter().all(|&n| n >= 4));
    }
}

#[test]
fn legacy_headers_stay_opaque_and_bad_fittings_are_rejected() {
    let mut scene =
        IndoorManifest::generate_with_humans(55, IndoorLayout::Hallway, 0.48, 0, 0.).unwrap();
    scene.envelope = None;
    scene.ceiling_installation = None;
    scene.room_size.y = 3.2;
    let wall = fixture(0);
    let fitted = wall.door_overlight.unwrap();
    assert!(fitted.valid_in(&scene, &wall));
    for bad in [
        DoorOverlight {
            division: OverlightDivision::Triple([0.6, 0.3]),
            ..fitted
        },
        DoorOverlight {
            top_m: 3.3,
            ..fitted
        },
        DoorOverlight {
            bottom_m: wall.door_height,
            ..fitted
        },
        DoorOverlight {
            frame_offset_m: 0.12,
            ..fitted
        },
        DoorOverlight {
            glass_gauge: SheetGauge::Four,
            ..fitted
        },
    ] {
        assert!(!bad.valid_in(&scene, &wall));
    }
    scene.layout = IndoorLayout::LockerRoom;
    assert!(!fitted.valid_in(&scene, &wall));
    let mut archived = serde_json::to_value(&wall).unwrap();
    archived.as_object_mut().unwrap().remove("door_overlight");
    let old: Partition = serde_json::from_value(archived).unwrap();
    assert!(
        old.door_overlight.is_none()
            && serde_json::to_value(&old)
                .unwrap()
                .get("door_overlight")
                .is_none()
    );
    let mut mesh = Assembly::default();
    old.build(3.2, &mut mesh);
    let g = &mesh.parts[&(Surface::Paint, "wall".to_owned())];
    let origin = old.position(old.door_center, 2.5) + Vec3::X;
    assert!(g.indices.as_chunks::<3>().0.iter().any(|tri| ray_triangle(
        origin,
        Vec3::NEG_X,
        tri.map(|i| Vec3::from_array(g.positions[i as usize]))
    )
    .is_some()));
    scene.generator_version = VERSION - 1;
    scene.layout = IndoorLayout::Hallway;
    scene.program.as_mut().unwrap().partitions = vec![old];
    install_overlights(&mut scene);
    assert!(scene.program.unwrap().partitions[0]
        .door_overlight
        .is_none());
}

#[test]
fn soffit_over_one_end_of_the_frame_limits_the_entire_opening() {
    use crate::scene::procedural_indoor::envelope::FloorPatch;
    let mut room =
        IndoorManifest::generate_with_humans(94080, IndoorLayout::Hallway, 0.6, 0, 0.).unwrap();
    let wall = fixture(0);
    let light = wall.door_overlight.unwrap();
    let e = room.envelope.as_mut().unwrap();
    e.mezzanine = None;
    e.ceiling_drop = Vec2::ZERO;
    e.soffits.clear();
    room.room_size.y = 3.5;
    room.ceiling_installation = None;
    assert!(light.valid_in(&room, &wall));
    // This soffit covers the right jamb, with the centerline entirely clear.
    let end = wall.door_center + wall.door_width * 0.5;
    room.envelope.as_mut().unwrap().soffits.push(FloorPatch {
        min: Vec2::new(-0.2, end - 0.06),
        max: Vec2::new(0.2, end + 0.2),
        height: light.top_m - 0.04,
    });
    assert!(room.ceiling_height(wall.position(wall.door_center, 0.).xz()) > light.top_m);
    assert!(!light.valid_in(&room, &wall));
    let shorter = DoorOverlight {
        top_m: light.top_m - 0.16,
        ..light
    };
    assert!(shorter.valid_in(&room, &wall));
}

#[test]
fn furnished_frontages_sample_headroom_placement_and_glazing() {
    let mut pane_counts = [0; 3];
    let mut gauges = BTreeSet::new();
    let mut above_solid = 0;
    let mut all = 0;
    let mut examples = Vec::new();
    for layout in [
        IndoorLayout::Hallway,
        IndoorLayout::Conference,
        IndoorLayout::Coworking,
        IndoorLayout::Classroom,
    ] {
        let mut fitted = 0;
        let mut eligible_count = 0;
        for seed in 94080..94112 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.60, 0, 0.).unwrap();
            let program = scene.program.as_ref().unwrap();
            for (i, w) in program.partitions.iter().enumerate() {
                all += 1;
                eligible_count += usize::from(eligible(w));
                let Some(light) = w.door_overlight else {
                    continue;
                };
                assert!(light.valid_in(&scene, w));
                let archive = serde_json::to_vec(w).unwrap();
                assert_eq!(serde_json::from_slice::<Partition>(&archive).unwrap(), *w);
                assert_eq!(w.opening_height(w.door_center), w.door_height);
                let mut portal = scene
                    .door_installations()
                    .into_iter()
                    .find(|d| d.id == i + 1)
                    .unwrap();
                // Fixed glazing must clear each actual leaf throughout the operating stroke.
                for opening in [portal.program.opening, 0., 0.25, 0.5, 0.75, 1.] {
                    portal.program.opening = opening;
                    assert!(portal
                        .leaves()
                        .iter()
                        .all(|leaf| leaf.bounds(0.).1.y < light.bottom_m));
                }
                if fitted < 2 {
                    examples.push((layout, seed, i, light.division.panes()));
                }
                pane_counts[light.division.panes() - 1] += 1;
                gauges.insert(light.glass_gauge.slot());
                above_solid += usize::from(w.glazing_fraction == 0.);
                fitted += 1;
            }
        }
        eprintln!("{layout:?}: {fitted} glazed heads on {eligible_count} swing-door partitions");
    }
    eprintln!("128 furnished rooms: {all} total partitions, pane counts {pane_counts:?}, {above_solid} above doors in solid walls, example rooms {examples:?}");
    assert!(pane_counts.iter().all(|&n| n > 0) && gauges.len() == 2 && above_solid > 0);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
#[ignore = "compares complete furnished meshes on a matched set of partitioned rooms"]
fn benchmark_furnished_overlights() {
    use crate::scene::procedural_indoor::{
        cameras::coverage::Coverage, preparation::SceneGeometry,
    };
    use std::time::Instant;
    let mut times = [[0_f64; 5]; 2];
    let mut coverage_times = [[0_f64; 5]; 2];
    let mut examples = 0;
    for seed in 94080..94112 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.60, 2, 0.).unwrap();
        let lit = scene
            .program
            .as_ref()
            .unwrap()
            .partitions
            .iter()
            .filter(|w| w.door_overlight.is_some())
            .count();
        if lit == 0 {
            continue;
        }
        let mut opaque = scene.clone();
        for w in &mut opaque.program.as_mut().unwrap().partitions {
            w.door_overlight = None;
        }
        let arms = [&opaque, &scene];
        let mut tris = [0; 2];
        for rep in 0..=5 {
            for j in 0..2 {
                let arm = (j + rep + examples) % 2;
                let start = Instant::now();
                let (g, _) = bevy::tasks::block_on(SceneGeometry::build(arms[arm]));
                if rep > 0 {
                    times[arm][rep - 1] += start.elapsed().as_secs_f64();
                }
                tris[arm] = std::iter::once(&g.architecture)
                    .chain(&g.objects)
                    .flat_map(|a| a.parts.values())
                    .map(|m| m.indices.len() / 3)
                    .sum::<usize>();
                std::hint::black_box(&g);
                drop(g);
                let before = Instant::now();
                let coverage = Coverage::new(arms[arm]);
                if rep > 0 {
                    coverage_times[arm][rep - 1] += before.elapsed().as_secs_f64();
                }
                std::hint::black_box(coverage);
            }
        }
        eprintln!(
            "hallway {seed}, {lit} overlights, {} -> {} triangles",
            tris[0], tris[1]
        );
        assert!(tris[1].abs_diff(tris[0]) <= 500 * lit);
        examples += 1;
        if examples == 4 {
            break;
        }
    }
    assert_eq!(examples, 4);
    for t in &mut times {
        t.sort_by(f64::total_cmp);
    }
    for t in &mut coverage_times {
        t.sort_by(f64::total_cmp);
    }
    eprintln!(
        "five matched four-room CPU visibility index builds in seconds, opaque {:?}, glazed {:?}",
        coverage_times[0], coverage_times[1]
    );
    eprintln!(
        "five matched four-room CPU mesh builds in seconds, opaque {:?}, glazed {:?}",
        times[0], times[1]
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
