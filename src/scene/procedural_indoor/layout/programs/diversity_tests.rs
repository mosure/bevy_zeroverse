//! Realized-geometry and admitted-placement regressions, not raw RNG entropy.
use super::*;
use crate::scene::procedural_indoor::{
    geometry::preview,
    objects::{self, audit},
    validation,
};
use serde_json::json;
use std::{collections::BTreeSet, time::Instant};

/// Hold the envelope, room use, floor and density draws fixed. Interleave
/// versions in the same executable to include failed placement work while
/// excluding camera admission, meshing, annotation and rendering.
#[test]
#[ignore = "paired CPU timings for furnished rooms before and after social seating"]
fn social_seating_qualification() {
    const NEW: u32 = SOCIAL_SPACE_VERSION;
    const OLD: u32 = NEW - 1;
    for (layout, count) in [
        (IndoorLayout::Mixed, 512),
        (IndoorLayout::Breakroom, 160),
        (IndoorLayout::Lounge, 160),
        (IndoorLayout::Coworking, 160),
    ] {
        let mut elapsed = [Vec::new(), Vec::new()];
        let mut inventory = [[0usize; 2]; 2];
        for i in 0..count {
            let seed = 7_540_000 + i as u64;
            let density = [0.1, 0.45, 0.65, 1.][i % 4];
            let people = [0., 0.25, 0.65, 1.][i / 4 % 4];
            let mut first = [None, None];
            let order = if i % 2 == 0 {
                [OLD, NEW, NEW, OLD]
            } else {
                [NEW, OLD, OLD, NEW]
            };
            for version in order {
                let index = (version - OLD) as usize;
                let start = Instant::now();
                let room =
                    IndoorManifest::furnished_fixture(version, seed, layout, density, people)
                        .unwrap();
                elapsed[index].push(start.elapsed().as_secs_f64() * 1000.);
                if let Some(reference) = &first[index] {
                    assert!(reference == &room, "replay {layout:?} {seed} v{version}");
                } else {
                    inventory[index][0] += room.objects.len();
                    inventory[index][1] += room.humans.len();
                    first[index] = Some(room);
                }
            }
            let [before, after] = first.map(Option::unwrap);
            assert_eq!(before.room_size, after.room_size);
            assert_eq!(before.layout, after.layout);
        }
        for (i, mut times) in elapsed.into_iter().enumerate() {
            times.sort_by(f64::total_cmp);
            eprintln!(
                "{layout:?} v{} n={count} draws={} total_ms={:.2} median_ms={:.3} p95_ms={:.3} max_ms={:.3} objects={} people={}",
                OLD + i as u32, times.len(), times.iter().sum::<f64>(), times[count],
                times[times.len()*95/100], times.last().unwrap(), inventory[i][0], inventory[i][1],
            );
        }
    }
}

#[test]
fn lounge_and_perimeter_sampling_preserve_function_and_vary_accepted_objects() {
    let mut storage_sizes = BTreeSet::new();
    let mut plant_widths = BTreeSet::new();
    let mut seat_offsets = BTreeSet::new();
    let mut ottomans = 0;
    for layout in [
        IndoorLayout::Lounge,
        IndoorLayout::Reception,
        IndoorLayout::Breakroom,
        IndoorLayout::OpenOffice,
        IndoorLayout::Library,
    ] {
        for seed in 0..12 {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.7, 0, 0.25).unwrap();
            validation::validate_layout(&scene)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            validation::validate_geometry(&scene)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            for o in scene.objects.iter().filter(|o| !o.neighbor) {
                match o.kind {
                    ObjectKind::Cabinet | ObjectKind::Bookcase => {
                        storage_sizes.insert(o.size.to_array().map(|v| (v * 100.).round() as i32));
                        assert_ne!(o.size, Vec3::new(1.50, 1.85, 0.36));
                    }
                    ObjectKind::Plant if o.support.is_none() => {
                        plant_widths.insert((o.size.x * 100.).round() as i32);
                    }
                    ObjectKind::Chair => {
                        if let Some(table) = o
                            .interaction_target
                            .and_then(|i| scene.objects.get(i))
                            .filter(|o| o.kind == ObjectKind::CoffeeTable)
                        {
                            let local = table.transform().rotation.inverse()
                                * (o.position - table.position);
                            seat_offsets.insert(
                                [local.x, local.z, o.yaw - table.yaw]
                                    .map(|v| (v * 20.).round() as i32),
                            );
                        }
                    }
                    ObjectKind::Ottoman => {
                        ottomans += 1;
                    }
                    _ => {}
                }
            }
            if seed == 0 {
                let replay =
                    IndoorManifest::generate_with_humans(seed, layout, 0.7, 0, 0.25).unwrap();
                assert_eq!(scene, replay);
            }
        }
    }
    assert!(
        storage_sizes.len() > 35,
        "storage sizes: {}",
        storage_sizes.len()
    );
    assert!(
        plant_widths.len() > 30,
        "plant widths: {}",
        plant_widths.len()
    );
    assert!(
        seat_offsets.len() > 20,
        "lounge seat offsets: {}",
        seat_offsets.len()
    );
    assert!(ottomans > 12, "ottomans: {ottomans}");
}

#[test]
#[ignore = "local mesh gallery and 80-room placement/CPU timing study"]
fn lounge_regularity_qualification() {
    let out = std::path::Path::new("out/lounge_regularity/current");
    std::fs::create_dir_all(out).unwrap();
    let mut descriptors = Vec::new();
    let mut meshes = Vec::new();
    let mut sheet = image::RgbImage::from_pixel(6 * 240, 2 * 240, image::Rgb([241, 243, 246]));
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::Ottoman, seed);
        o.finish_seed = None;
        let start = Instant::now();
        let a = objects::build_object(&o);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let check = audit::check(&o, &a).unwrap();
        descriptors.push(audit::descriptor(&o, &a));
        meshes.push(
            json!({"seed":seed,"program":audit::program(&o),"mesh":check,"construction_ms":ms}),
        );
        if seed < 12 {
            let img = preview::orthographic(
                &a,
                Vec3::Y * o.size.y * 0.48,
                o.size.length() * 0.98,
                240,
                Vec3::new(1.1, 0.7, 1.6),
            );
            image::imageops::replace(
                &mut sheet,
                &img,
                (seed % 6) as i64 * 240,
                (seed / 6) as i64 * 240,
            );
        }
    }
    let coverage: Vec<_> = audit::DISTANCE_THRESHOLDS.into_iter().map(|threshold|
        json!({"threshold":threshold,"representatives":audit::representatives(&descriptors,threshold).len()})).collect();
    let mut rooms = Vec::new();
    for layout in IndoorLayout::PROFILES {
        for seed in 0..4 {
            let density = [0., 0.35, 0.75, 1.][seed as usize];
            let start = Instant::now();
            let scene =
                IndoorManifest::generate_with_humans(seed, layout, density, 3, 0.25).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.;
            validation::validate_layout(&scene)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            validation::validate_geometry(&scene)
                .unwrap_or_else(|e| panic!("{layout:?}/{seed}: {e}"));
            if matches!(layout, IndoorLayout::Lounge | IndoorLayout::Reception) && seed < 3 {
                use crate::annotation::schematic::{Overlay, RenderOptions, Schematic};
                Schematic::from_manifest(&scene, 0.)
                    .unwrap()
                    .write(
                        out.join(format!("{layout:?}-{seed}")),
                        RenderOptions {
                            labels: false,
                            ..Default::default()
                        },
                        Overlay::default(),
                    )
                    .unwrap();
            }
            let furniture: Vec<_> = scene
                .objects
                .iter()
                .filter(|o| {
                    !o.neighbor
                        && matches!(
                            o.kind,
                            ObjectKind::Ottoman
                                | ObjectKind::Sofa
                                | ObjectKind::Chair
                                | ObjectKind::CoffeeTable
                                | ObjectKind::Cabinet
                                | ObjectKind::Bookcase
                                | ObjectKind::Plant
                        )
                })
                .map(|o| json!({"object":o,"construction":audit::program(o)}))
                .collect();
            rooms.push(
                json!({"layout":layout,"seed":seed,"density":density,"manifest_ms":ms,
                "rejected_placements":scene.rejected_placements,"furniture":furniture}),
            );
        }
    }
    sheet.save(out.join("ottomans.png")).unwrap();
    std::fs::write(out.join("report.json"), serde_json::to_vec_pretty(&json!({
        "generator":GENERATOR_VERSION,"capture_identity":crate::CAPTURE_ENGINE_IDENTITY,
        "scope":"CPU geometry, exact room validation and admitted placement; not PBR, rendered visibility or training utility",
        "geometry_distance":"fixed-envelope six 24x24 orthographic first-surface depth maps, normalized union-pixel L1",
        "meshes":meshes,"coverage":coverage,"rooms":rooms,"cameras":3,"human_density":0.25
    })).unwrap()).unwrap();
}

#[test]
fn storage_front_opens_to_the_approach_on_each_zone_edge() {
    let (min, max) = (Vec2::new(-4.7, 1.2), Vec2::new(3.2, 8.6));
    for side in 0..4 {
        for t in [0.15, 0.52, 0.85] {
            for setback in [0.34, 0.48, 0.92] {
                let (center, yaw) = zone_edge(min, max, side, t, setback);
                for skew in [-0.2, 0., 0.2] {
                    let forward = (Quat::from_rotation_y(yaw + skew) * Vec3::Z).xz();
                    let approach = center + forward * 0.5;
                    assert!(approach.cmpgt(min).all() && approach.cmplt(max).all());
                    // Opening a door or approaching the spines moves away from the chosen boundary.
                    let distance = |p: Vec2| match side {
                        0 => p.x - min.x,
                        1 => max.x - p.x,
                        2 => p.y - min.y,
                        _ => max.y - p.y,
                    };
                    assert!((distance(center) - setback).abs() < 1e-5);
                    assert!(distance(approach) > distance(center) + 0.48);
                }
            }
        }
    }
}

#[test]
fn low_tables_mix_conversation_and_single_seats_without_knee_height_typing() {
    use crate::scene::procedural_indoor::humans::HumanPoseKind;
    let mut counts = BTreeSet::new();
    let (mut lounge, mut groups, mut filled, mut laptops, mut open) = (0, 0, 0, 0, 0);
    for seed in 7_531_241..7_531_305 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Lounge, 0.65, 0, 0.62)
            .unwrap();
        validation::validate_layout(&s).unwrap_or_else(|e| panic!("{seed}: {e}"));
        for t in s
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::CoffeeTable && !o.neighbor)
        {
            let mut seats = 0;
            for seat in s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(t.id))
            {
                assert!((t.position.y - seat.position.y).abs() <= 0.05);
                seats += 1;
                lounge += usize::from(seat.variant == 8);
                if let Some(person) = s.humans.iter().find(|h| h.chair == Some(seat.id)) {
                    filled += 1;
                    assert_ne!(person.pose, HumanPoseKind::SeatedWorking, "seed {seed}");
                    assert!(person.worktop_contact.is_none());
                }
            }
            counts.insert(seats);
            groups += usize::from(seats >= 2);
            if let Some(pc) = s
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::Laptop && o.support == Some(t.id))
            {
                let user = &s.objects[pc.interaction_target.expect("screen has an operator")];
                assert_eq!(user.interaction_target, Some(t.id));
                assert!(s.chair_item_in_reach(pc, user));
                laptops += 1;
            } else {
                open += 1;
            }
        }
    }
    assert!(counts.contains(&1) && counts.contains(&2) && counts.iter().any(|&n| n >= 3));
    assert!(
        groups > 12 && lounge > 20 && filled > 8 && laptops > 0 && open > laptops,
        "groups {groups}, lounge {lounge}, occupied {filled}, open {open}, laptops {laptops}"
    );
}
