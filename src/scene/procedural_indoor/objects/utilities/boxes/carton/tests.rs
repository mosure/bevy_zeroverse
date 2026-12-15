use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{audit, build_object, build_object_at_version, part_label},
};

fn first_hit(a: &Assembly, eye: Vec3, ray: Vec3) -> Option<f32> {
    a.parts
        .values()
        .flat_map(|g| {
            g.indices.as_chunks::<3>().0.iter().filter_map(move |ids| {
                ray_triangle(
                    eye,
                    ray,
                    ids.map(|i| Vec3::from_array(g.positions[i as usize])),
                )
            })
        })
        .min_by(f32::total_cmp)
}

#[test]
fn cartons_fit_stock_sizes_have_open_cavities_and_die_cut_file_grips() {
    let mut counts = [0; 5];
    for size in [
        [0.115, 0.062, 0.11],
        [0.38, 0.27, 0.25],
        [0.28, 0.24, 0.45],
        [0.70, 0.49, 0.46],
    ] {
        for seed in 0..160 {
            let mut o = audit::fixture(ObjectKind::StorageBox, seed);
            o.size = Vec3::from_array(size);
            let Some(p) = Carton::sample(&o) else {
                counts[0] += 1;
                continue;
            };
            let mesh = build_object(&o);
            let check = audit::check(&o, &mesh).unwrap();
            assert!(check.max_envelope_overrun_m < 1e-5 && check.min_y_m.abs() < 1e-6);
            assert!((mesh.bounds().1.y - o.size.y).abs() < 1e-5 && check.triangles <= 180);
            assert!(mesh
                .parts
                .keys()
                .all(|(_, tag)| part_label(tag) == o.kind.class_name()));
            let u = p.long_axis;
            let v = u.cross(Vec3::Y);
            let above = Vec3::Y * (o.size.y + 0.1);
            let height_at =
                |offset| above.y - first_hit(&mesh, above + offset, Vec3::NEG_Y).unwrap();
            match p.closure {
                Closure::SlottedOpen {
                    flap_length_m,
                    outward_lean_rad,
                } => {
                    counts[1] += 1;
                    for pos in [
                        Vec3::ZERO,
                        u * (0.57 * p.half_m.x) + v * (0.31 * p.half_m.y),
                    ] {
                        assert!((height_at(pos) - p.board_gauge_m).abs() < 1e-5);
                    }
                    assert!(p.wall_height_m >= 0.43 * o.size.y);
                    assert!((flap_length_m - (p.half_m.y - p.board_gauge_m)).abs() < 1e-5);
                    for (i, n) in [u, -u, v, -v].into_iter().enumerate() {
                        let (sn, cs) = outward_lean_rad[i].sin_cos();
                        let depth = if i < 2 { p.half_m.x } else { p.half_m.y };
                        let tip = n * (depth + flap_length_m * sn - 0.5 * p.board_gauge_m);
                        assert!(
                            (height_at(tip) - (p.wall_height_m + flap_length_m * cs)).abs() < 1e-5
                        );
                    }
                }
                Closure::SlottedClosed { tape_width_m, .. } => {
                    counts[2 + usize::from(tape_width_m.is_some())] += 1;
                    assert!((height_at(v * 0.5 * p.half_m.y) - o.size.y).abs() < 1e-5);
                    if tape_width_m.is_some() {
                        assert!((height_at(Vec3::ZERO) - o.size.y).abs() < 1e-5);
                    } else {
                        assert!(height_at(Vec3::ZERO) < o.size.y - p.board_gauge_m);
                    }
                }
                Closure::FileBox {
                    grip_center_y_m,
                    grip_height_m,
                    ..
                } => {
                    counts[4] += 1;
                    let usable = 2. * (p.half_m - Vec2::splat(p.board_gauge_m));
                    assert!(usable.x >= 0.297 && usable.y >= 0.216);
                    assert!(size[0].max(size[2]) >= 0.315 && size[0].min(size[2]) >= 0.228);
                    let eye = u * (p.half_m.x + 0.1) + Vec3::Y * grip_center_y_m;
                    assert!(
                        first_hit(&mesh, eye, -u).is_none(),
                        "blocked grip at {seed}"
                    );
                    assert!(
                        (first_hit(&mesh, eye - Vec3::Y * grip_height_m, -u).unwrap() - 0.1).abs()
                            < 1e-5
                    );
                    assert!((height_at(Vec3::ZERO) - o.size.y).abs() < 1e-5);
                }
            }
        }
    }
    assert!(counts.into_iter().all(|n| n >= 20), "{counts:?}");
    println!("640 stock sizes: tote/open/reclosed/taped/file = {counts:?}");
}

#[test]
fn high_handholds_on_low_wide_cartons_leave_exactly_one_layer_of_board_around_the_cut() {
    let mut checked = 0;
    for (long, short, height) in [(0.53, 0.40, 0.16), (0.38, 0.27, 0.24), (0.67, 0.32, 0.39)] {
        for seed in 0..96 {
            let mut o = audit::fixture(ObjectKind::StorageBox, seed);
            o.size = if seed % 2 == 0 {
                Vec3::new(long, height, short)
            } else {
                Vec3::new(short, height, long)
            };
            let Some(p) = Carton::sample(&o) else {
                continue;
            };
            let Closure::FileBox {
                grip_width_m,
                grip_height_m,
                grip_center_y_m,
                ..
            } = p.closure
            else {
                continue;
            };
            let mesh = build_object_at_version(&o, None, 440);
            audit::check(&o, &mesh).unwrap();
            // The chamfer cuts four triangles from the bounding rectangle of the hole.
            let bevel = 0.58 * 0.5 * grip_height_m;
            let hole_area = grip_width_m * grip_height_m - 2. * bevel * bevel;
            let expected = 2. * p.half_m.y * p.wall_height_m - hole_area;
            for sign in [-1., 1.] {
                let n = p.long_axis * sign;
                let area: f32 = mesh
                    .parts
                    .values()
                    .flat_map(|g| {
                        g.indices.as_chunks::<3>().0.iter().filter_map(|ids| {
                            let t = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
                            t.iter()
                                .all(|v| (v.dot(n) - p.half_m.x).abs() < 1e-6)
                                .then(|| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).dot(n))
                        })
                    })
                    .sum();
                assert!(
                    (area - expected).abs() < 3e-6,
                    "seed={seed} area={area} expected={expected}"
                );
                let eye = n * (p.half_m.x + 0.03) + Vec3::Y * grip_center_y_m;
                assert!(first_hit(&mesh, eye, -n).is_none());
            }
            checked += 1;
        }
    }
    assert!(checked > 30);
}

#[test]
fn archived_cartons_replay_the_tote_geometry_and_material_batches() {
    for seed in 0..64 {
        let o = audit::fixture(ObjectKind::StorageBox, seed);
        let a = build_object_at_version(&o, None, VERSION - 1);
        let b = build_object_at_version(&o, None, VERSION - 2);
        assert!(a.parts.keys().eq(b.parts.keys()));
        for (key, g) in a.parts {
            let other = &b.parts[&key];
            assert_eq!(g.positions, other.positions);
            assert_eq!(g.normals, other.normals);
            assert_eq!(g.uvs, other.uvs);
            assert_eq!(g.indices, other.indices);
        }
    }
}

#[test]
#[ignore = "paired construction times for storage meshes in furnished rooms"]
fn benchmark_admitted_storage_boxes() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    use std::{hint::black_box, time::Instant};
    let mut boxes = Vec::new();
    for layout in [
        IndoorLayout::Reception,
        IndoorLayout::Workshop,
        IndoorLayout::Coworking,
        IndoorLayout::OpenOffice,
    ] {
        for seed in 2..34 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            boxes.extend(
                room.objects
                    .into_iter()
                    .filter(|o| o.kind == ObjectKind::StorageBox && !o.neighbor),
            );
        }
    }
    let mut timings = [Vec::new(), Vec::new()];
    let mut tris = [0; 2];
    let mut batches = [0; 2];
    for round in 0..9 {
        for index in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            let mut triangles = 0;
            let mut parts = 0;
            let start = Instant::now();
            for o in boxes.iter().cycle().take(boxes.len() * 4) {
                let a = build_object_at_version(black_box(o), None, VERSION - 1 + index as u32);
                parts += a.parts.len();
                triangles += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                black_box(a);
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / (boxes.len() * 4) as f64;
            if round > 0 {
                timings[index].push(us);
            }
            tris[index] = triangles / 4;
            batches[index] = parts / 4;
        }
    }
    for arm in &mut timings {
        arm.sort_by(f64::total_cmp);
    }
    println!("{} admitted boxes, {} rooms; mean triangles {:?} and batches {:?}; median microseconds/box {:?}",
        boxes.len(),128,tris.map(|n|n as f64/boxes.len() as f64),batches.map(|n|n as f64/boxes.len() as f64),
        timings.each_ref().map(|a|(a[3]+a[4])*0.5));
}
