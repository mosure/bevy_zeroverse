use super::*;
use crate::scene::procedural_indoor::{floorplan, validation};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn room(seed: u64) -> IndoorManifest {
    IndoorManifest::generate_with_humans(
        seed,
        IndoorLayout::Hallway,
        [0.25, 0.65, 0.90][seed as usize % 3],
        0,
        0.25,
    )
    .unwrap()
}

#[test]
fn suite_numbers_identify_real_rooms_and_clear_every_door_phase() {
    let (mut signed, mut total, mut glass, mut full, mut hinged, mut latch) = (0, 0, 0, 0, 0, 0);
    let mut normals = std::collections::BTreeSet::new();
    let mut directions = std::collections::BTreeSet::new();
    let mut odd_wings = std::collections::BTreeSet::new();
    for seed in 0..96 {
        let s = room(seed);
        validation::validate_layout(&s).unwrap();
        let p = s.program.as_ref().unwrap();
        let hall = &p.zones[0];
        let doors = s.door_installations();
        let signs = &p.room_signs;
        assert_eq!(signs, &fit::sample(&s));
        signed += usize::from(!signs.is_empty());
        full += usize::from(signs.len() + 1 == p.zones.len());
        let a = hallway::across(hall);
        let mut wings: [Vec<usize>; 2] = Default::default();
        for (i, z) in p.zones.iter().enumerate().skip(1) {
            wings[usize::from(z.min[a] >= hall.max[a] - 0.001)].push(i);
        }
        let both = wings.iter().all(|w| !w.is_empty());
        let mut direction = None;
        let mut odd_wing = None;
        for (wing, rooms) in wings.iter_mut().enumerate() {
            rooms.sort_by(|&i, &j| p.zones[i].min[1 - a].total_cmp(&p.zones[j].min[1 - a]));
            let numbered: Vec<_> = rooms
                .iter()
                .enumerate()
                .filter_map(|(index, room)| {
                    let n = signs.iter().find(|m| m.zone == *room)?.number;
                    if both {
                        let inferred = if n % 2 == 1 { wing } else { 1 - wing };
                        assert_eq!(*odd_wing.get_or_insert(inferred), inferred);
                        odd_wings.insert(inferred);
                    }
                    Some((index, i32::from(n)))
                })
                .collect();
            for pair in numbered.windows(2) {
                let [(i, n), (j, m)] = [pair[0], pair[1]];
                let delta = m - n;
                assert_eq!(
                    delta.unsigned_abs() as usize,
                    (j - i) * if both { 2 } else { 1 }
                );
                assert_eq!(*direction.get_or_insert(delta.signum()), delta.signum());
                directions.insert(delta.signum());
            }
        }
        for (tile, mark) in signs.iter().enumerate() {
            assert!(mark.number > 0 && mark.number < 1000);
            total += 1;
            glass += usize::from(mark.mount == Mount::Glass);
            normals.insert(mark.normal.to_array().map(|v| v as i8));
            let zone = &p.zones[mark.zone];
            let wall = &p.partitions[mark.partition];
            let interior = wall.position(wall.door_center, 0.) - mark.normal * 0.25;
            let exterior = wall.position(wall.door_center, 0.) + mark.normal * 0.25;
            assert!(interior.xz().cmpgt(zone.min).all() && interior.xz().cmplt(zone.max).all());
            assert!(exterior.xz().cmpgt(hall.min).all() && exterior.xz().cmplt(hall.max).all());
            let mut a = Assembly::default();
            mark.build(&mut a, tile);
            let (lo, hi) = a.bounds();
            assert_eq!(
                a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>(),
                20
            );
            let mesh = &a.parts[&(Surface::PrintedPaper, FACE.to_owned())];
            assert_eq!(mesh.positions.len(), 4);
            let right = Vec3::Y.cross(mark.normal);
            let [bl, br, tr, tl] = <[[f32; 3]; 4]>::try_from(mesh.positions.as_slice())
                .unwrap()
                .map(Vec3::from_array);
            assert!(
                (br - bl).dot(right) > 0.
                    && (tl - bl).y > 0.
                    && (br - bl).cross(tr - bl).dot(mark.normal) > 0.
            );
            assert!(mesh
                .normals
                .iter()
                .all(|&n| Vec3::from_array(n) == mark.normal));
            assert!(mesh.uvs[0][0] < mesh.uvs[1][0] && mesh.uvs[0][1] > mesh.uvs[3][1]);
            let mut door = doors
                .iter()
                .find(|d| d.id == mark.partition + 1)
                .unwrap()
                .clone();
            if door.program.mechanism
                == crate::scene::procedural_indoor::architecture::doors::DoorMechanism::Hinged
            {
                hinged += 1;
                latch += usize::from(
                    (mark.contact.xz()[1 - wall.axis] - wall.door_center) * door.program.handedness
                        < 0.,
                );
            }
            for phase in 0..=12 {
                door.program.opening = phase as f32 / 12.;
                assert!(
                    door.obstacles()
                        .iter()
                        .all(|(a, b)| !lo.cmplt(*b).all() || !hi.cmpgt(*a).all()),
                    "seed {seed} door {} phase {phase}",
                    door.id
                );
            }
        }
        if seed < 6 {
            validation::validate_geometry(&s).unwrap();
        }
    }
    eprintln!("96 hallways: signed={signed} fully_signed={full} plaques={total} wall={} glass={glass} hinged_latch_first={latch}/{hinged}", total-glass);
    assert!((45..96).contains(&signed) && full > 5 && total > 130);
    assert!(glass > 15 && total - glass > 15);
    assert!([[1, 0, 0], [-1, 0, 0], [0, 0, 1]]
        .iter()
        .all(|n| normals.contains(n)));
    assert_eq!(directions.len(), 2);
    assert_eq!(odd_wings.len(), 2);
    assert!(hinged > 10 && latch * 3 > hinged * 2);
}

// Independently intersect the actual finished partition at a point under the
// sign. This catches a plausible-looking plaque floating at the plaster plane
// in front of recessed glass, or one bonded across a raised mullion.
#[test]
fn mounting_probes_hit_the_same_finished_surface_under_all_four_corners() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let mut checked = [0u32; 2];
    for seed in 0..64 {
        let mut s = room(seed);
        let signs = std::mem::take(&mut s.program.as_mut().unwrap().room_signs);
        if !signs
            .iter()
            .any(|p| checked[usize::from(p.mount == Mount::Glass)] < 5)
        {
            continue;
        }
        let mut a = Assembly::default();
        floorplan::build(&s, &mut a);
        for p in signs {
            let i = usize::from(p.mount == Mount::Glass);
            if checked[i] >= 5 {
                continue;
            }
            let right = Vec3::Y.cross(p.normal);
            for x in [-0.49, 0.49] {
                for y in [-0.49, 0.49] {
                    let at = p.contact + right * x * p.size.x + Vec3::Y * y * p.size.y;
                    let origin = at + 0.1 * p.normal;
                    let mut closest = (f32::INFINITY, Surface::Ink, "");
                    for ((surface, label), g) in &a.parts {
                        for tri in g.indices.as_chunks::<3>().0 {
                            let points = tri.map(|j| Vec3::from_array(g.positions[j as usize]));
                            if let Some(d) = ray_triangle(origin, -p.normal, points) {
                                if d < closest.0 {
                                    closest = (d, *surface, label);
                                }
                            }
                        }
                    }
                    assert!((closest.0 - 0.1).abs() < 0.0001, "{seed} {p:?} {closest:?}");
                    assert_eq!(
                        closest.1,
                        if i == 0 {
                            Surface::Paint
                        } else {
                            Surface::GlassInterior
                        }
                    );
                }
            }
            checked[i] += 1;
        }
        if checked == [5, 5] {
            break;
        }
    }
    assert_eq!(checked, [5, 5]);
}

#[test]
fn numbering_replays_without_reassigning_rooms_and_bad_mounts_are_rejected() {
    let mut s = (0..60)
        .map(room)
        .find(|s| s.program.as_ref().unwrap().room_signs.len() >= 3)
        .unwrap();
    let raw = serde_json::to_string(&s).unwrap();
    let restored: IndoorManifest = serde_json::from_str(&raw).unwrap();
    let p = restored.program.as_ref().unwrap();
    assert_eq!(&s.program.as_ref().unwrap().room_signs, &p.room_signs);
    validate(p, &restored).unwrap();
    let mut bad = restored;
    bad.program.as_mut().unwrap().room_signs[0].contact.y += 0.35;
    assert!(validation::validate_layout(&bad).is_err());
    let p = s.program.as_mut().unwrap();
    p.room_signs[0].zone = p.room_signs[1].zone;
    assert!(validation::validate_layout(&s).is_err());
    let mut archived: serde_json::Value = serde_json::from_str(&raw).unwrap();
    archived["program"]
        .as_object_mut()
        .unwrap()
        .remove("room_signs");
    let mut restored: IndoorManifest = serde_json::from_value(archived).unwrap();
    restored.generator_version = VERSION - 1;
    install(&mut restored);
    assert!(restored.program.as_ref().unwrap().room_signs.is_empty());
    let office = IndoorManifest::generate(7, IndoorLayout::OpenOffice, 0.65, 0).unwrap();
    assert!(office.program.as_ref().unwrap().room_signs.is_empty());
}

#[test]
#[ignore = "measure bounded suite fitting and compare the same corridor mesh with and without signage"]
fn measure_room_sign_installations() {
    use std::{hint::black_box, time::Instant};
    let s: Vec<_> = (0..48).map(room).collect();
    let total = s
        .iter()
        .map(|s| s.program.as_ref().unwrap().room_signs.len())
        .sum::<usize>();
    let start = Instant::now();
    for _ in 0..24 {
        for scene in &s {
            black_box(fit::sample(black_box(scene)));
        }
    }
    let fit_us = start.elapsed().as_secs_f64() * 1e6 / (24 * s.len()) as f64;
    let bare: Vec<_> = s
        .iter()
        .cloned()
        .map(|mut s| {
            s.program.as_mut().unwrap().room_signs.clear();
            s
        })
        .collect();
    let panels = |rooms: &[IndoorManifest]| {
        let begin = Instant::now();
        for room in rooms {
            let mut a = Assembly::default();
            floorplan::build(room, &mut a);
            black_box(a);
        }
        begin.elapsed().as_secs_f64() * 1000.
    };
    let mut with = Vec::new();
    let mut without = Vec::new();
    for i in 0..7 {
        if i % 2 == 0 {
            without.push(panels(&bare));
        }
        with.push(panels(&s));
        if i % 2 != 0 {
            without.push(panels(&bare));
        }
    }
    with.sort_by(f64::total_cmp);
    without.sort_by(f64::total_cmp);
    eprintln!("48 hallways {total} plaques: fit_us_per_hall={fit_us:.3} partition_mesh_ms_with={with:?} partition_mesh_ms_without={without:?}");
}
