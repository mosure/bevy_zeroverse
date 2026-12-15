use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    materials::registered_finish,
    objects::{audit, build_manifest_object, build_object},
    validation::validate_layout,
};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn punched_sheets_have_open_bores_closed_rims_and_an_uninterrupted_pivot() {
    let mut grids = BTreeSet::new();
    let mut totals = [0_usize; 5];
    let mut batches = 0;
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::MusicStand, seed);
        let s = Stand::sample(&o);
        let mesh = build_object(&o);
        let checked = audit::check(&o, &mesh).unwrap();
        batches = batches.max(checked.batches);
        assert!(checked.triangles < 3500 && checked.min_y_m.abs() < 0.001);
        let Some(p) = s.punches else {
            totals[if s.open_frame {
                0
            } else if s.desk_finish == Surface::Wood {
                1
            } else {
                2
            }] += 1;
            continue;
        };
        totals[3 + usize::from(p.oval)] += 1;
        grids.insert((p.columns, p.rows, p.oval));
        assert!(registered_finish(Surface::Metal, p.finish_slot));
        let w = o.size.x - 0.008;
        let h = s.desk_height_m;
        let pitch = p.pitch(w, h);
        assert!(pitch.x * 0.5 - p.half_opening_m.x >= 0.0169);
        let mut plate = Geometry::default();
        p.build(&mut plate, w, h, Transform::IDENTITY);
        let mut edges = BTreeMap::new();
        let key = |v: Vec3| (v * 1e5).round().as_ivec3().to_array();
        let mut area = 0.;
        for ids in plate.indices.as_chunks::<3>().0 {
            let tri = ids.map(|i| Vec3::from_array(plate.positions[i as usize]));
            let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
            if n.z > 1e-9 {
                area += 0.5 * n.z;
            }
            for i in 0..3 {
                let (a, b) = (key(tri[i]), key(tri[(i + 1) % 3]));
                let edge = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
                edge.0 += 1;
                edge.1 += if a < b { 1 } else { -1 };
            }
        }
        // Both skins are pierced; each directed edge has exactly one opposite.
        assert!(
            edges.values().all(|&pair| pair == (2, 0)),
            "unsealed punch in {seed}"
        );
        let opening_area =
            8. * (std::f32::consts::TAU / 16.).sin() * p.half_opening_m.x * p.half_opening_m.y;
        assert!((area - (w * h - opening_area * (p.columns * p.rows) as f32)).abs() < 3e-6);
    }
    assert!(totals.iter().all(|&n| n >= 23) && grids.len() == 8 && batches <= 4);
    eprintln!("512 products [wire,wood,solid metal,round,oval]={totals:?}, {} stamped grids, max material batches {batches}",grids.len());
}

#[test]
fn narrow_reading_desks_keep_positive_holes_and_a_saddle_bearing() {
    for width in [0.201, 0.245, 0.29, 0.32] {
        let mut samples = 0;
        for seed in 0..64 {
            let mut o = audit::fixture(ObjectKind::MusicStand, seed);
            o.size.x = width;
            let s = Stand::sample(&o);
            if let Some(p) = s.punches {
                let pitch = p.pitch(width - 0.008, s.desk_height_m);
                assert!(p.half_opening_m.min_element() > 0.002);
                assert!(0.5 * pitch.x - p.half_opening_m.x >= 0.0169);
                samples += 1;
            }
        }
        assert!(samples > 5);
    }
}

#[test]
fn scores_reach_the_support_and_the_ledge_with_an_upright_front_and_unprinted_back() {
    let mut page_widths = BTreeSet::new();
    let mut positions = BTreeSet::new();
    let mut atlas = BTreeSet::new();
    for seed in 0..320 {
        let o = audit::fixture(ObjectKind::MusicStand, seed);
        let s = Stand::sample(&o);
        let Some(p) = s.pages else { continue };
        let tf = s.desk_transform();
        let w = o.size.x - 0.008;
        assert!(
            p.bearing_x_m - p.wings_m[0] >= -0.5 * w + 0.0059
                && p.bearing_x_m + p.wings_m[1] <= 0.5 * w - 0.0059
        );
        positions.insert((p.bearing_x_m * 1000.).round() as i32);
        page_widths.insert(((p.wings_m[0] + p.wings_m[1]) * 1000.).round() as i32);
        atlas.insert(p.atlas_u.map(|x| (x * 2.) as u8));
        let mut g = Geometry::default();
        p.build(&mut g, tf);
        for side in 0..2 {
            let (contact, _, u) = p.surface(side, 0., 1.);
            assert!((contact.z - p.bearing_z_m).abs() < 1e-6);
            assert!(contact.y <= s.desk_height_m - 0.003);
            if s.open_frame {
                assert_eq!(contact.x, 0.);
            }
            if s.punches.is_some() {
                assert!(contact.x.abs() < 0.017);
            }
            if s.spread {
                assert_eq!(u, 0.5);
            }
            for i in 0..=20 {
                let (foot, _, _) = p.surface(side, i as f32 / 20., 0.);
                assert_eq!(foot.y, 0.006);
                assert!(foot.z >= 0. && foot.z + p.caliper_m < s.lip_depth_m - 0.006);
            }
        }
        let inv = tf.rotation.inverse();
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| Vec2::from_array(g.uvs[i as usize]));
            assert!(
                (b - a).perp_dot(c - a).abs() > 1e-8,
                "singular chart on page or paper edge"
            );
            let normals = tri.map(|i| inv * Vec3::from_array(g.normals[i as usize]));
            if normals.iter().all(|n| n.z < -0.5) {
                assert!(tri.iter().all(|&i| g.uvs[i as usize][0] < 0.020));
            }
        }
    }
    assert!(positions.len() > 30 && page_widths.len() > 100 && atlas.len() == 3);
}

#[test]
fn rehearsal_rooms_keep_seats_aisles_and_camera_geometry_valid() {
    let mut counts = [0; 3];
    let mut choices = BTreeSet::new();
    for seed in 0..36 {
        let room = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::RehearsalRoom,
            [0.35, 0.65, 0.95][seed as usize % 3],
            3,
            0.,
        )
        .unwrap();
        validate_layout(&room).unwrap();
        assert_eq!(room.cameras.len(), 3);
        for o in room
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::MusicStand && !o.neighbor)
        {
            let s = Stand::sample(o);
            counts[0] += 1;
            assert!(super::super::faces_player(
                o,
                &room.objects[o.interaction_target.unwrap()]
            ));
            let c = audit::check(o, &build_manifest_object(&room, o)).unwrap();
            assert!(c.batches <= 4);
            if let Some(p) = s.punches {
                counts[1] += 1;
                counts[2] += usize::from(s.pages.is_some());
                choices.insert((p.oval, s.pages.is_some(), s.spread));
            }
        }
    }
    assert_eq!(choices.len(), 8);
    eprintln!(
        "36 furnished rooms with 108 cameras: stands {}, punched {}, punched with paper {}",
        counts[0], counts[1], counts[2]
    );
}

#[test]
#[ignore = "bounded CPU comparison on the same furnished rooms"]
fn benchmark_furnished_music_desks() {
    use crate::scene::procedural_indoor::{
        cameras::coverage::Coverage, preparation::SceneGeometry,
    };
    use std::time::Instant;
    let rooms: Vec<_> = (10..18)
        .map(|seed| {
            IndoorManifest::generate_with_humans(seed, IndoorLayout::RehearsalRoom, 0.65, 3, 0.)
                .unwrap()
        })
        .collect();
    let mut mesh_times = [Vec::new(), Vec::new()];
    let mut coverage_times = [Vec::new(), Vec::new()];
    let n = rooms
        .iter()
        .flat_map(|s| &s.objects)
        .filter(|o| o.kind == ObjectKind::MusicStand)
        .count();
    for i in 0..5 {
        for candidate in if i % 2 == 0 { [0, 1] } else { [1, 0] } {
            let mut mesh = 0.;
            let mut coverage = 0.;
            for original in &rooms {
                let mut room = original.clone();
                room.generator_version = VERSION - 1 + candidate as u32;
                let now = Instant::now();
                std::hint::black_box(bevy::tasks::block_on(SceneGeometry::build(&room)));
                mesh += now.elapsed().as_secs_f64() * 1000.;
                let now = Instant::now();
                std::hint::black_box(Coverage::new(&room));
                coverage += now.elapsed().as_secs_f64() * 1000.;
            }
            mesh_times[candidate].push(mesh / rooms.len() as f64);
            coverage_times[candidate].push(coverage / rooms.len() as f64);
        }
    }
    for row in mesh_times.iter_mut().chain(&mut coverage_times) {
        row.sort_by(f64::total_cmp);
    }
    eprintln!(
        "{} rooms, {n} stands: median CPU mesh ms/room {:?}; median visibility index ms/room {:?}",
        rooms.len(),
        mesh_times.map(|a| a[2]),
        coverage_times.map(|a| a[2])
    );
}
