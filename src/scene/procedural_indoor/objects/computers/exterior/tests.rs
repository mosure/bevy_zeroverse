use super::*;
use crate::scene::procedural_indoor::{
    materials::finish_slot, motion::IndoorMotionConfig, objects::audit,
};
use std::collections::BTreeMap;

#[test]
fn independent_hardware_fits_the_reserved_product_and_preserves_the_hinge_axis() {
    let mut counts = BTreeMap::new();
    for seed in 0..768 {
        let mut o = audit::fixture(ObjectKind::Laptop, seed);
        let mut r = stream(seed, 41);
        o.size.x = r.random_range(0.25..0.44);
        install_case(&mut o);
        let p = parameters(&o);
        let e = p.enclosure(&o, INTRODUCED).unwrap();
        assert!(p.enclosure(&o, INTRODUCED - 1).is_none());
        let deck = Deck::fit(&o, &p);
        let housing = Housing::for_object(&o);
        if e.rear_cover.style == CoverStyle::AntennaWindow {
            assert_eq!(housing.surface, Surface::Metal);
        }
        *counts
            .entry((e.rear_cover.style, e.hinge.style))
            .or_insert(0) += 1;
        if let Some(inset) = e.rear_cover.inset {
            let clearance =
                (Vec2::new(o.size.x, deck.height) - inset.size_m) * 0.5 - inset.center_m.abs();
            assert!(clearance.min_element() > 0.003);
            assert!(inset.bevel_m < inset.corner_m && inset.depth_m <= p.lid_m * 0.23);
            assert!(
                inset.depth_m + p.lid_face(&o, INTRODUCED).unwrap().screen_recess_m < p.lid_m * 0.5
            );
        }
        let h = e.hinge;
        let pivot = Vec3::new(0., p.chassis_m + 0.004, deck.rear);
        assert!(h.radius_m < 0.008 && pivot.y - h.radius_m > 0.);
        if let Some([l, _]) = h.second_span_m {
            assert!(l > h.first_span_m[1]);
        }
        if seed >= 96 {
            continue;
        }
        let motion = IndoorMotionConfig {
            prop_fraction: 1.,
            ..default()
        };
        let a = build_object_at_version(&o, Some(&motion), INTRODUCED);
        audit::check(&o, &a).unwrap();
        let j = a
            .joints
            .iter()
            .find(|j| j.attachment.as_deref() == Some("contact_laptop_hinge"))
            .unwrap();
        assert_eq!((j.axis, j.pivot), (Vec3::X, pivot));
        let spans: Vec<_> = std::iter::once(h.first_span_m)
            .chain(h.second_span_m)
            .collect();
        let hardware: Vec<_> = a
            .parts
            .iter()
            .filter(|((_, l), _)| l.contains("#contact_laptop_hinge"))
            .collect();
        assert!(hardware.iter().any(|((s, _), _)| *s == Surface::Chrome));
        assert_eq!(
            hardware
                .iter()
                .map(|(_, g)| g.indices.len() / 3)
                .sum::<usize>(),
            spans.len() * 80
        );
        for (key, g) in &hardware {
            assert!(!j.parts.contains(key));
            for &[x, y, z] in &g.positions {
                assert!(spans.iter().any(|&[a, b]| x >= a - 1e-6 && x <= b + 1e-6));
                assert!(Vec2::new(y - pivot.y, z - pivot.z).length() <= h.radius_m + 1e-6);
            }
        }
        for [l, r] in spans {
            for x in [l, r] {
                let axis_point = pivot + Vec3::X * x;
                assert!(hardware.iter().any(|(_, g)| g
                    .positions
                    .iter()
                    .any(|&v| Vec3::from_array(v).distance(axis_point) < 1e-6)));
                for step in [0., 0.5, 1.] {
                    assert!(
                        j.transform(step)
                            .transform_point(axis_point)
                            .distance(axis_point)
                            < 1e-6
                    );
                }
            }
        }
        let glass = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Screen)
            .unwrap();
        assert!(j.parts.contains(glass.0));
        if let Some((s, slot)) = e.rear_cover.style.finish(&housing, o.seed) {
            assert!(j.parts.iter().any(
                |(surface, label)| *surface == s && finish_slot(*surface, label) == Some(slot)
            ));
        }
        let (center, depth) = e
            .rear_cover
            .inset
            .map_or((Vec2::ZERO, 0.), |i| (i.center_m, i.depth_m));
        let rest = j.frame.transform_point(Vec3::new(
            center.x,
            deck.height * 0.5 - center.y,
            depth - p.lid_m * 0.5,
        ));
        assert!(j.parts.iter().any(|key| a.parts[key]
            .positions
            .iter()
            .any(|&v| Vec3::from_array(v).distance(rest) < 2e-6)));
        assert!(j.transform(1.).transform_point(rest).distance(rest) > 0.001);
        let old = build_object_at_version(&o, Some(&motion), INTRODUCED - 1);
        let (_, g) = old
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Screen)
            .unwrap();
        assert_eq!(glass.1.positions, g.positions);
        assert_eq!(glass.1.uvs, g.uvs);
        assert_eq!(glass.1.indices, g.indices);
    }
    assert_eq!(counts.len(), 12, "{counts:?}");
    assert!(counts.values().all(|&n| n >= 10), "{counts:?}");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "compare whole-product construction on paired archived and current fixtures"]
fn measure_whole_laptop_construction() {
    use std::{
        hash::{DefaultHasher, Hash, Hasher},
        hint::black_box,
        time::Instant,
    };
    let mut digest = DefaultHasher::new();
    for seed in 0..128 {
        let o = audit::fixture(ObjectKind::Laptop, seed);
        for ((s, l), g) in build_object_at_version(&o, None, INTRODUCED - 1).parts {
            format!("{s:?}").hash(&mut digest);
            l.hash(&mut digest);
            for p in g.positions {
                p.map(f32::to_bits).hash(&mut digest);
            }
            for p in g.normals {
                p.map(f32::to_bits).hash(&mut digest);
            }
            for p in g.uvs {
                p.map(f32::to_bits).hash(&mut digest);
            }
            g.indices.hash(&mut digest);
        }
    }
    eprintln!("archived_mesh_hash={:016x}", digest.finish());
    let devices: Vec<_> = (0..256)
        .map(|seed| {
            let mut o = audit::fixture(ObjectKind::Laptop, seed);
            o.size.x = stream(seed, 41).random_range(0.25..0.44);
            install_case(&mut o);
            o
        })
        .collect();
    let mut counts = BTreeMap::new();
    for o in &devices {
        let e = parameters(o).enclosure(o, INTRODUCED).unwrap();
        *counts
            .entry((e.rear_cover.style, e.hinge.style))
            .or_insert(0) += 1;
    }
    let mut elapsed = [Vec::new(), Vec::new()];
    let mut totals = [(0, 0); 2];
    for pair in 0..11 {
        for arm in [pair % 2, 1 - pair % 2] {
            let start = Instant::now();
            let (mut triangles, mut batches) = (0, 0);
            for o in &devices {
                let mesh = black_box(build_object_at_version(
                    o,
                    None,
                    INTRODUCED - 1 + arm as u32,
                ));
                triangles += mesh
                    .parts
                    .values()
                    .map(|g| g.indices.len() / 3)
                    .sum::<usize>();
                batches += mesh.parts.len();
            }
            if pair > 0 {
                elapsed[arm].push(start.elapsed().as_secs_f64() * 1000.);
            }
            totals[arm] = (triangles, batches);
        }
    }
    eprintln!(
        "devices={} combos={counts:?} triangles_batches={totals:?} paired_build_ms={elapsed:?}",
        devices.len()
    );
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let mut rooms = Vec::new();
    for layout in [IndoorLayout::Conference, IndoorLayout::Mixed] {
        let mut populated = 0;
        let mut covers = BTreeMap::new();
        for seed in 0..32 {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            let mut laptops = 0;
            for o in room
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Laptop && !o.neighbor)
            {
                let e = parameters(o).enclosure(o, INTRODUCED).unwrap();
                *covers.entry(e.rear_cover.style).or_insert(0) += 1;
                audit::check(o, &build_object_at_version(o, None, INTRODUCED)).unwrap();
                laptops += 1;
            }
            populated += usize::from(laptops > 0);
            if seed < 6 {
                rooms.push(room);
            }
        }
        eprintln!(
            "{layout:?}: {populated}/32 rooms contain primary-room laptops; covers={covers:?}"
        );
    }
    let mut room_ms = [Vec::new(), Vec::new()];
    for pair in 0..7 {
        for arm in [pair % 2, 1 - pair % 2] {
            let started = Instant::now();
            for room in &rooms {
                for o in &room.objects {
                    black_box(build_object_at_version(
                        o,
                        None,
                        INTRODUCED - 1 + arm as u32,
                    ));
                }
            }
            if pair > 0 {
                room_ms[arm].push(started.elapsed().as_secs_f64() * 1000.);
            }
        }
    }
    eprintln!(
        "room_count={} objects={} paired_object_mesh_ms={room_ms:?}",
        rooms.len(),
        rooms.iter().map(|r| r.objects.len()).sum::<usize>()
    );
}
