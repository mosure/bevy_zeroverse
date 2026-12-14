use super::*;
use crate::{
    annotation::schematic::{FootprintKind, Schematic},
    scene::procedural_indoor::{
        architecture::facade::overlaps_opening,
        envelope::{construction, ray_triangle, EnvelopeProgram},
        layout::{IndoorLayout, IndoorManifest},
    },
};

#[test]
fn courtyard_frontage_population_and_archive_replay() {
    let mut rooms = [0; 3];
    let mut side_masks = std::collections::BTreeSet::new();
    let mut bay_counts = [0; 7];
    let mut sill_range = [f32::INFINITY, 0_f32];
    let mut width_range = sill_range;
    for seed in 0..96 {
        let room = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            [0., 0.65, 1.][seed as usize % 3],
            0,
            0.25,
        )
        .unwrap();
        let e = room.envelope.as_ref().unwrap();
        e.validate(&room).unwrap();
        let mut mask = 0_u8;
        let mut bays = 0;
        for w in &e.walls {
            if let Some(f) = &w.open_frontage {
                assert!(w.facade.is_none() && !e.shared_edge(w.edge, room.room_size));
                mask |= 1 << w.edge;
                bays += f.bays_m.len();
                bay_counts[f.bays_m.len()] += 1;
                sill_range = [sill_range[0].min(f.sill_m), sill_range[1].max(f.sill_m)];
                for b in &f.bays_m {
                    width_range = [width_range[0].min(b.y - b.x), width_range[1].max(b.y - b.x)];
                }
            }
        }
        rooms[mask.count_ones() as usize] += 1;
        side_masks.insert(mask);
        assert_eq!(
            Schematic::from_manifest(&room, 0.)
                .unwrap()
                .footprints
                .iter()
                .filter(|p| p.kind == FootprintKind::Parapet)
                .count(),
            bays
        );
        if seed < 12 {
            let json = serde_json::to_string(e).unwrap();
            assert_eq!(serde_json::from_str::<EnvelopeProgram>(&json).unwrap(), *e);
            let mut older = room.clone();
            older.generator_version = INTRODUCED - 1;
            let old = EnvelopeProgram::sample(&mut older);
            assert!(old.walls.iter().all(|w| w.open_frontage.is_none()));
            let json = serde_json::to_string(&old).unwrap();
            assert!(!json.contains("open_frontage"));
            assert_eq!(serde_json::from_str::<EnvelopeProgram>(&json).unwrap(), old);
            if mask == 0 {
                // Isolate the frontage change. Later generators independently
                // vary the lining and bond of a closed masonry wall.
                older.generator_version = INTRODUCED;
                assert_eq!(EnvelopeProgram::sample(&mut older), old);
                assert_eq!(EnvelopeProgram::sample(&mut room.clone()), *e);
            }
            if seed < 4 {
                let rig = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Courtyard,
                    room.density,
                    3,
                    0.25,
                )
                .unwrap();
                assert_eq!(rig.envelope.as_ref().unwrap(), e);
            }
        }
    }
    eprintln!("96 courtyards: enclosed/single/double {rooms:?}; 0-6 bays per open side {bay_counts:?}; clear widths {width_range:?} m; parapets {sill_range:?} m");
    assert_eq!(side_masks.len(), 7);
    assert!(rooms.iter().all(|n| *n >= 10));
    assert!(bay_counts.iter().filter(|v| **v > 0).count() >= 4);
    assert!(width_range[1] - width_range[0] > 2. && sill_range[1] - sill_range[0] > 0.35);
}

#[test]
fn courtyard_frontage_rejects_missing_lintels_and_overlapping_bays() {
    let f = OpenFrontage {
        sill_m: 0.90,
        head_m: 2.90,
        bays_m: vec![Vec2::new(-3., -1.), Vec2::new(0., 2.5)],
    };
    assert!(f.valid(10., 3.5));
    let mut invalid = f.clone();
    invalid.bays_m[1].x = -1.1;
    assert!(!invalid.valid(10., 3.5));
    assert!(!f.valid(10., 2.95) && !f.valid(5.5, 3.5));
    let mut invalid = f;
    invalid.sill_m = f32::NAN;
    assert!(!invalid.valid(10., 3.5));
}

#[test]
fn courtyard_frontage_mesh_rays_reveals_and_support_agree() {
    let mut walls = 0;
    let mut reveals = 0;
    for seed in 0..12 {
        let room = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let e = room.envelope.as_ref().unwrap();
        for w in &e.walls {
            let Some(f) = &w.open_frontage else { continue };
            walls += 1;
            let tf = e.wall_transform(w.edge);
            let mut bare = room.clone();
            bare.envelope
                .as_mut()
                .unwrap()
                .walls
                .iter_mut()
                .for_each(|w| w.lining = None);
            let mut mesh = Assembly::default();
            construction::wall(
                &mut mesh,
                &bare,
                w.edge,
                &f.wall_cuts(),
                None,
                Surface::Concrete,
            );
            let triangles: Vec<_> = mesh
                .parts
                .values()
                .flat_map(|g| {
                    g.indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|t| t.map(|i| Vec3::from(g.positions[i as usize])))
                })
                .collect();
            for b in &f.bays_m {
                let x = b.element_sum() * 0.5;
                let y = (f.sill_m + f.head_m) * 0.5;
                let clear = tf.transform_point(Vec3::new(x, y, 0.));
                let solid = tf.transform_point(Vec3::new(x, f.sill_m - 0.20, 0.));
                assert!(overlaps_opening(
                    &room,
                    clear - Vec3::splat(0.02),
                    clear + Vec3::splat(0.02),
                    0.
                ));
                assert!(!overlaps_opening(
                    &room,
                    solid - Vec3::splat(0.02),
                    solid + Vec3::splat(0.02),
                    0.
                ));
                let boxes = e.motion_barriers(room.room_size);
                for (p, occupied) in [(clear, false), (solid, true)] {
                    let p = p - tf.rotation * Vec3::Z * (e.wall_thickness() * 0.5);
                    assert_eq!(
                        boxes
                            .iter()
                            .any(|(lo, hi)| p.cmpge(*lo).all() && p.cmple(*hi).all()),
                        occupied
                    );
                }
                // Aim through the opening, at solid masonry, and at each of
                // the four returns from both inside and outside the garden.
                for (point, offset) in [
                    (Vec2::new(x, y), Vec2::ZERO),
                    (Vec2::new(b.x - 0.14, y), Vec2::ZERO),
                    (Vec2::new(x, f.sill_m - 0.12), Vec2::ZERO),
                    (Vec2::new(b.x, y), Vec2::X),
                    (Vec2::new(b.y, y), Vec2::NEG_X),
                    (Vec2::new(x, f.sill_m), Vec2::Y),
                    (Vec2::new(x, f.head_m), Vec2::NEG_Y),
                ] {
                    let target = tf.transform_point(point.extend(-0.5 * e.wall_thickness()));
                    for z in [0.54, -e.wall_thickness() - 0.54] {
                        let eye = tf.transform_point((point + offset * 0.48).extend(z));
                        let ray = (target - eye).normalize();
                        let distance = triangles
                            .iter()
                            .filter_map(|&t| ray_triangle(eye, ray, t))
                            .min_by(f32::total_cmp);
                        let result = e.ray_hit_before(
                            room.room_size,
                            [room.door_x, room.entry_width(), room.entry_height()],
                            eye,
                            ray,
                            1.60,
                        );
                        assert_eq!(
                            result.is_some(),
                            distance.is_some(),
                            "seed {seed}, edge {}, ray {ray:?}",
                            w.edge
                        );
                        if let Some((t, label)) = result {
                            assert_eq!(label, "wall");
                            assert!((t - distance.unwrap()).abs() < 4e-5);
                            if offset != Vec2::ZERO {
                                reveals += 1;
                                assert!((t - eye.distance(target)).abs() < 4e-5);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(walls >= 4 && reveals >= 32);
}
