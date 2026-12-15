use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    materials::{finish_slot, registered_finish},
    objects::{audit, build_object_at_version, part_label},
};
use station::{Direction, ReadoutMount};
mod motion;

#[test]
fn passenger_entrances_and_grips_fit_compact_and_full_shaft_sections() {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    let mut widths = Vec::new();
    for seed in 0..192 {
        let mut o = audit::fixture(ObjectKind::Elevator, seed);
        o.variant = Levels::sample(seed).core_variant() | METRIC_ENTRANCE;
        o.size = Vec3::new(
            [MIN_FOOTPRINT.x, 2.35, 2.90][seed as usize % 3],
            [MIN_CORE_HEIGHT, 3.05, 4.7][seed as usize / 3 % 3],
            1.85,
        );
        let car = car_size(&o);
        let mut p = parameters(&o);
        let left = p.portal_left * car.x;
        let right = p.portal_right * car.x;
        let top = p.portal_top * car.y;
        let floor = p.threshold * car.y;
        let width = right - left;
        assert!((0.7999..1.3201).contains(&width));
        assert!((2.0299..2.291).contains(&(top - floor)));
        widths.push(width);
        let a = build_object_at_version(&o, None, METRIC_ENTRANCE_VERSION);
        let part = |surface, tagged_exterior| {
            a.parts
                .iter()
                .find_map(|((material, label), mesh)| {
                    (*material == surface
                        && part_label(label) == "elevator"
                        && label.split('#').any(|t| t == "exterior") == tagged_exterior)
                        .then_some(mesh)
                })
                .unwrap()
        };
        let grip = part(Surface::Chrome, true);
        let grip_top = grip
            .positions
            .iter()
            .map(|v| v[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((0.864..0.966).contains(&(grip_top - floor)));
        assert!((grip_top - p.rail_height * car.y - p.rail_radius_m).abs() < 0.001);
        let surround = part(p.surround, false);
        let has_jamb = |x, y| {
            let eye = Vec3::new(x, y, o.size.z);
            surround.indices.as_chunks::<3>().0.iter().any(|tri| {
                ray_triangle(
                    eye,
                    Vec3::NEG_Z,
                    tri.map(|i| Vec3::from_array(surround.positions[i as usize])),
                )
                .is_some()
            })
        };
        for (x, y, present) in [
            (left - 0.006, 1.3, true),
            (left + 0.006, 1.3, false),
            (right - 0.006, 1.3, false),
            (right + 0.006, 1.3, true),
            ((left + right) * 0.5, top - 0.006, false),
            ((left + right) * 0.5, top + 0.006, true),
        ] {
            assert_eq!(has_jamb(x, y), present, "seed {seed}, point {x}, {y}");
        }
        p.opening = 1.;
        for (center, size) in leaf_bounds(&p) {
            let lo = center[0] - size[0] * 0.5;
            let hi = center[0] + size[0] * 0.5;
            assert!(lo >= -0.46 && hi <= 0.46 && (hi <= p.portal_left || lo >= p.portal_right));
        }
        o.variant &= !METRIC_ENTRANCE;
        let archived = parameters(&o);
        assert!(archived.rail_wall_gap_m.is_none());
        assert!((0.78..0.89).contains(&archived.portal_top));
        assert!((0.33..0.45).contains(&archived.rail_height));
        assert_eq!(
            Levels::decode(o.variant),
            Levels::decode(o.variant | METRIC_ENTRANCE)
        );
    }
    widths.sort_unstable_by(f32::total_cmp);
    assert!(widths[9] < 0.88 && widths[182] > 1.10);
}

#[test]
fn cars_on_a_landing_share_service_directions_even_after_manifest_roundtrip() {
    let mut multiple = 0;
    let mut terminal = 0;
    for seed in 95500..95520 {
        let scene = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::ElevatorLanding,
            0.65,
            3,
            0.25,
        )
        .unwrap();
        let cars: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::Elevator)
            .collect();
        assert!(!cars.is_empty());
        multiple += usize::from(cars.len() > 1);
        let expected = Levels::sample(seed);
        for o in cars {
            let copy: IndoorObject =
                serde_json::from_slice(&serde_json::to_vec(o).unwrap()).unwrap();
            let (s, _) = installation(&copy);
            assert_eq!(Levels::decode(copy.variant), Some(expected));
            assert_eq!(s.levels, expected);
            assert!(s.displayed_floor <= expected.highest);
            assert_eq!(
                s.call_directions.contains(&Some(Direction::Down)),
                expected.floor > 0
            );
            assert_eq!(
                s.call_directions.contains(&Some(Direction::Up)),
                expected.floor < expected.highest
            );
            assert!(s.registered.is_none() || s.call_directions.contains(&s.registered));
            let p = parameters(o);
            assert_eq!(p.floor_number, u32::from(s.displayed_floor));
            if p.opening > 0. {
                assert_eq!(s.displayed_floor, expected.floor);
                assert!(s.registered.is_none());
            }
            if s.call_directions[1].is_none() {
                terminal += 1;
            }
        }
    }
    assert!(multiple >= 4 && terminal >= 4);
}

#[test]
fn pressings_fit_the_actual_jamb_and_readouts_fit_their_mount() {
    let mut mounts = [0; 3];
    let mut horizontal = 0;
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::Elevator, seed);
        if seed % 2 == 0 {
            o.variant = Levels::sample(seed).core_variant();
            o.size.y = 2.66 + (seed % 19) as f32 * 0.12;
        }
        let car = car_size(&o);
        let p = sample(&o);
        let (s, _) = installation(&o);
        let margin = if is_core(&o) { o.size.x * 0.016 } else { 0. };
        let left = car.x * p.portal_left - margin;
        let right = car.x * p.portal_right + margin;
        let on_jamb = |xy: Vec2, size: Vec2| {
            let lo = xy.x - size.x * 0.5;
            let hi = xy.x + size.x * 0.5;
            lo >= -car.x * 0.5 && hi <= car.x * 0.5 && (hi <= left || lo >= right)
        };
        assert!(on_jamb(s.plate_center_m, s.plate_size_m));
        match s.mount {
            ReadoutMount::Header => {
                mounts[0] += 1;
                assert!(
                    s.readout_center_m.y - s.readout_size_m.y * 0.5
                        > p.portal_top * car.y + if is_core(&o) { 0.016 } else { 0. }
                );
                assert!(s.readout_center_m.y + s.readout_size_m.y * 0.5 < o.size.y);
            }
            ReadoutMount::Jamb => {
                mounts[1] += 1;
                assert!(on_jamb(s.readout_center_m, s.readout_size_m));
            }
            ReadoutMount::Integrated => {
                mounts[2] += 1;
                assert!(
                    ((s.readout_center_m - s.plate_center_m).abs() + s.readout_size_m * 0.5)
                        .cmple(s.plate_size_m * 0.5)
                        .all()
                );
            }
        }
        horizontal += usize::from(s.horizontal);
        assert!((0.032..=0.048).contains(&s.button_diameter_m));
        let a = build_object_at_version(&o, None, LANDING_VERSION);
        audit::check(&o, &a).unwrap();
        let mut film_faces = 0;
        for ((surface, label), g) in a
            .parts
            .iter()
            .filter(|((_, l), _)| part_label(l) == "control_panel")
        {
            assert!(g
                .positions
                .iter()
                .all(|v| (s.face_z_m - 1e-6..=o.size.z * 0.5).contains(&v[2])));
            if let Some(slot) = finish_slot(*surface, label) {
                assert!(registered_finish(*surface, slot));
            }
            if *surface == Surface::Ink && label.contains("#uv_local") {
                film_faces += 1;
                assert!(g.uvs.iter().flatten().all(|u| (0.0..=1.0).contains(u)));
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let pos = |i: u32| Vec3::from_array(g.positions[i as usize]);
                let n = Vec3::from_array(g.normals[tri[0] as usize]);
                assert!(
                    (pos(tri[1]) - pos(tri[0]))
                        .cross(pos(tri[2]) - pos(tri[0]))
                        .dot(n)
                        > 0.
                );
            }
        }
        assert_eq!(film_faces, 2);
        o.finish_seed = Some(seed ^ 0xaffe);
        let (recolored, _) = installation(&o);
        assert_eq!(s.levels, recolored.levels);
        assert_eq!(s.plate_center_m, recolored.plate_center_m);
        assert_eq!(s.readout_center_m, recolored.readout_center_m);
        assert_eq!(s.button_diameter_m, recolored.button_diameter_m);
    }
    assert!(mounts.into_iter().all(|v| v > 15) && horizontal > 1);
}

#[test]
fn sill_sections_have_negative_guides_below_each_door_and_a_separate_transfer_joint() {
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::Elevator, seed);
        if seed % 2 == 0 {
            o.variant = 20;
        }
        let (station, sill) = installation(&o);
        let mut a = Assembly::default();
        sill.build(&mut a);
        let top_at = |z: f32| {
            let x = sill.left_m + (sill.right_m - sill.left_m) * 0.312;
            let mut hits = Vec::new();
            for ((surface, _), g) in &a.parts {
                for tri in g.indices.as_chunks::<3>().0 {
                    let p =
                        [tri[0], tri[1], tri[2]].map(|i| Vec3::from_array(g.positions[i as usize]));
                    if (p[1] - p[0]).cross(p[2] - p[0]).y <= 0. {
                        continue;
                    }
                    let [u, v, w] = p.map(|v| v.xz());
                    let q = Vec2::new(x, z) - u;
                    let det = (v - u).perp_dot(w - u);
                    let b = q.perp_dot(w - u) / det;
                    let c = (v - u).perp_dot(q) / det;
                    if b >= 0. && c >= 0. && b + c <= 1. {
                        hits.push((
                            *surface,
                            p[0].y + (p[1].y - p[0].y) * b + (p[2].y - p[0].y) * c,
                        ));
                    }
                }
            }
            assert_eq!(hits.len(), 1, "seed {seed}, z={z}");
            hits[0]
        };
        let car = car_size(&o);
        let p = parameters(&o);
        for (pos, _) in leaf_bounds(&p) {
            let center = pos[2] * car.z;
            let (mat, height) = top_at(center);
            assert_eq!(mat, Surface::Metal);
            assert!((height - (sill.height_m - sill.guide_depth_m)).abs() < 1e-6);
            assert!((top_at(center + sill.guide_width_m * 0.66).1 - sill.height_m).abs() < 1e-6);
        }
        let (bed, h) = top_at(sill.joint_center_m);
        assert_eq!(bed, Surface::Rubber);
        assert!(h > 0. && h < sill.height_m);
        assert!(sill.front_m > station.face_z_m);
        let legacy = build_object_at_version(&o, None, LANDING_VERSION - 1);
        assert!(!legacy
            .parts
            .keys()
            .any(|(_, l)| part_label(l) == "control_panel" && l.contains("#uv_local")));
    }
}
