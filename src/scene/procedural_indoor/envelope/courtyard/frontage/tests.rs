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
    let mut rooms = [0; 4];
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
    eprintln!("96 courtyards: enclosed/single/double/triple {rooms:?}; 0-6 bays per open side {bay_counts:?}; clear widths {width_range:?} m; parapets {sill_range:?} m");
    assert_eq!(side_masks.len(), 8);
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
        arch_rise_m: None,
        screen: None,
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
fn courtyard_arch_solar_projection_matches_numerical_integration() {
    // Evaluate the aperture on an independent fine sampling grid.
    for (left, width, rise) in [(-7.68, 1.08, 0.52), (-1.33, 3.1, 0.75), (2.76, 5.58, 0.26)] {
        let f = OpenFrontage {
            sill_m: 0.95,
            head_m: 3.21,
            bays_m: vec![Vec2::new(left, left + width)],
            arch_rise_m: Some(rise),
            screen: None,
        };
        let (lo, hi) = f.bounds().next().unwrap();
        let arch = f.arch(f.bays_m[0]).unwrap();
        let h = |x: f32| {
            arch.chords()
                .find_map(|(a, b)| {
                    (x >= a.x && x <= b.x)
                        .then(|| a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x) - lo.y)
                })
                .unwrap_or(0.)
        };
        for dx in [0., 0.012, 0.62, 0.92, 1.12] {
            for dy in [0., 0.01, 0.42, 1.35, 1.97, 2.28] {
                let shift = Vec2::new(width * dx, dy);
                let incidence = 0.84;
                let area = f.bay_admission(lo, hi, shift, incidence);
                assert!(area.x < (hi - lo).element_product());
                let step = (width - shift.x).max(0.) / 2048.;
                let estimate = (0..2048)
                    .map(|i| {
                        let x = left + step * (i as f32 + 0.5);
                        f64::from(h(x).min(h(x + shift.x) - dy).max(0.))
                    })
                    .sum::<f64>() as f32
                    * step
                    * incidence;
                assert!(
                    (area.y - estimate).abs() < 2e-5,
                    "w {width} shift {shift} estimate {estimate}, got {area}"
                );
                assert!(area.y >= 0. && area.y <= area.x * incidence);
            }
        }
    }
}

#[test]
fn courtyard_arched_reveals_match_the_actual_mesh_from_both_sides() {
    let mut bays = 0;
    let mut count = 0;
    let mut rays = 0;
    let mut apertures = 0;
    for seed in 0..192 {
        let room = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let e = room.envelope.as_ref().unwrap();
        for wall in &e.walls {
            let Some(f) = wall.open_frontage.as_ref() else {
                continue;
            };
            if f.arch_rise_m.is_none() {
                continue;
            }
            let mut bad = f.clone();
            let span =
                e.footprint[wall.edge].distance(e.footprint[(wall.edge + 1) % e.footprint.len()]);
            for rise in [f32::NAN, 0., -0.25, 3.8, 100.] {
                bad.arch_rise_m = Some(rise);
                assert!(!bad.valid(span, room.room_size.y));
            }
            let saved = serde_json::to_string(f).unwrap();
            assert_eq!(serde_json::from_str::<OpenFrontage>(&saved).unwrap(), *f);
            let mut prior = room.clone();
            prior.generator_version = OPEN_EDGE_VERSION - 1;
            assert!(e.validate(&prior).is_err());
            let thickness = e.wall_thickness();
            let tf = e.wall_transform(wall.edge);
            let mut mesh = Assembly::default();
            construction::wall(
                &mut mesh,
                &room,
                wall.edge,
                &f.wall_cuts(),
                None,
                Surface::Concrete,
            );
            let triangles: Vec<_> = mesh
                .parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(|t| {
                        t.map(|i| {
                            tf.rotation.inverse()
                                * (Vec3::from_array(g.positions[i as usize]) - tf.translation)
                        })
                    })
                })
                .collect();
            for &b in &f.bays_m {
                let arch = f.arch(b).unwrap();
                for (a, c) in arch.chords() {
                    let center = (a + c) * 0.5;
                    let normal = (c - a).perp().normalize();
                    for z in [-1., 1.] {
                        for (delta, angle) in [
                            (Vec2::ZERO, 0.38),
                            (-normal * 0.033, 0.),
                            (normal * 0.033, 0.),
                        ] {
                            let eye = (center + delta - normal * angle * 0.5)
                                .extend(z * 0.5 - thickness * 0.5);
                            let dir = (normal * angle).extend(-z).normalize();
                            let measured = triangles
                                .iter()
                                .filter_map(|&t| ray_triangle(eye, dir, t))
                                .min_by(f32::total_cmp);
                            let hit = |limit| {
                                f.ray_hit_before(eye, dir, span, room.room_size.y, thickness, limit)
                            };
                            let predicted = hit(4.);
                            match (predicted,measured) {
                                (None,None)=>apertures+=1,
                                (Some(t),Some(s)) if (t-s).abs()<0.0001 =>{
                                    assert_eq!(hit(t-0.0002),None);
                                    assert_eq!(hit(t+0.0002),Some(t));
                                }
                                _=> panic!("seed {seed} arch {b}, eye {eye} dir {dir} predicted {predicted:?} measured {measured:?}"),
                            }
                            rays += 1;
                        }
                    }
                }
                bays += 1;
            }
            count += 1;
        }
        if count >= 12 {
            break;
        }
    }
    eprintln!("{rays} chord and clearance rays across {bays} arched bays in {count} elevations, {apertures} through to the other side");
    assert!(count >= 12 && bays >= 16 && apertures * 3 == rays);
}

#[test]
fn courtyard_screen_slots_agree_with_actual_triangle_hits_and_admitted_sun() {
    let mut edges = 0;
    let mut checks = 0;
    let mut through = 0;
    for seed in 0..128 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let e = s.envelope.as_ref().unwrap();
        for w in &e.walls {
            let Some(f) = &w.open_frontage else { continue };
            let Some(screen) = f.screen_layout() else {
                continue;
            };
            let span = f.bays_m[0].y - f.bays_m[0].x;
            let thick = e.wall_thickness();
            let mut mesh = Assembly::default();
            let holes = f.wall_cuts();
            assert!((20..=145).contains(&holes.len()));
            construction::wall(&mut mesh, &s, w.edge, &holes, None, Surface::Concrete);
            let tf = e.wall_transform(w.edge);
            let triangles: Vec<_> = mesh
                .parts
                .values()
                .flat_map(|g| {
                    g.indices.as_chunks::<3>().0.iter().map(move |t| {
                        t.map(|i| {
                            tf.rotation.inverse()
                                * (Vec3::from_array(g.positions[i as usize]) - tf.translation)
                        })
                    })
                })
                .collect();
            assert!(w.lining.is_none());
            assert!(
                triangles.len() < 2300,
                "seed {seed} edge {} holes {} triangles {}",
                w.edge,
                holes.len(),
                triangles.len()
            );
            let clear = screen.admission(Vec2::ZERO, 1.).2;
            let expected = holes[1..]
                .iter()
                .map(|h| (h.max - h.min).element_product())
                .sum::<f32>();
            assert!(clear.abs_diff_eq(Vec2::splat(expected), 1e-4));
            assert_eq!(screen.admission(Vec2::X * 0.11, 0.8).2.y, 0.);
            for index in [1, holes.len() / 2, holes.len() - 1] {
                let hole = &holes[index];
                let p = ((hole.min + hole.max) * 0.5).extend(-thick * 0.5);
                for v in [1., -1.] {
                    for aim in [Vec2::ZERO, Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
                        // Include both front and rear entries, each slot
                        // reveal and the solid batten beside the opening.
                        let depth = 0.36 + thick * 0.5;
                        let delta = aim * (hole.max - hole.min) * 0.5;
                        let eye = p + (delta * (1. - 1.38 * depth / thick)).extend(depth * v);
                        let ray = (p + delta.extend(0.) - eye).normalize();
                        let measured = triangles
                            .iter()
                            .filter_map(|&t| ray_triangle(eye, ray, t))
                            .min_by(f32::total_cmp);
                        let hit =
                            |limit| f.ray_hit_before(eye, ray, span, s.room_size.y, thick, limit);
                        match (hit(5.), measured) {
                            (Some(t), Some(d)) => {
                                assert!((t - d).abs() < 0.0001);
                                assert_eq!(hit(t - 0.0002), None);
                                assert_eq!(hit(t + 0.0002), Some(t));
                            }
                            (None, None) => {
                                assert_eq!(aim, Vec2::ZERO);
                                through += 1;
                            }
                            pair => panic!("seed {seed} edge {} {eye:?} {ray:?} {pair:?}", w.edge),
                        }
                        checks += 1;
                    }
                }
            }
            let mut broken = e.clone();
            let screen = broken
                .walls
                .iter_mut()
                .find(|b| b.edge == w.edge)
                .unwrap()
                .open_frontage
                .as_mut()
                .unwrap()
                .screen
                .as_mut()
                .unwrap();
            screen.pitch_m = 0.;
            assert!(broken.validate(&s).is_err());
            edges += 1;
        }
        if edges >= 12 {
            break;
        }
    }
    eprintln!(
        "terrace screens on {edges} walls, {checks} rays into the guard, {through} through slots"
    );
    assert!(checks >= 360 && through == checks / 5);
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
            // The end caps of adjacent walks can occupy the two upper
            // corners of an otherwise open terrace. Include those actual
            // triangles when comparing the complete shell intersection.
            let roof = e.courtyard.unwrap();
            roof.build(&mut mesh, room.room_size);
            let triangles: Vec<_> = mesh
                .parts
                .iter()
                .flat_map(|((_, surface), g)| {
                    g.indices.as_chunks::<3>().0.iter().map(move |t| {
                        (
                            surface.split('#').next().unwrap(),
                            t.map(|i| Vec3::from(g.positions[i as usize])),
                        )
                    })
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
                let mut samples = vec![
                    (Vec2::new(x, y), Vec2::ZERO),
                    (Vec2::new(x, f.sill_m - 0.12), Vec2::ZERO),
                    (Vec2::new(x, f.sill_m), Vec2::Y),
                ];
                if f.head_m == room.room_size.y {
                    // Across a terrace the upper edge is open to the sky.
                    for u in [0.25, 0.5, 0.75] {
                        let s = b.x + (b.y - b.x) * u;
                        for h in [f.head_m - 0.10, f.head_m + roof.slab_m * 0.5] {
                            samples.push((Vec2::new(s, h), Vec2::ZERO));
                        }
                    }
                } else {
                    samples.extend([
                        (Vec2::new(b.x - 0.14, y), Vec2::ZERO),
                        (Vec2::new(b.x, y), Vec2::X),
                        (Vec2::new(b.y, y), Vec2::NEG_X),
                        (Vec2::new(x, f.head_m), Vec2::NEG_Y),
                    ]);
                }
                for (point, offset) in samples {
                    let target = tf.transform_point(point.extend(-0.5 * e.wall_thickness()));
                    for z in [0.54, -e.wall_thickness() - 0.54] {
                        let eye = tf.transform_point((point + offset * 0.48).extend(z));
                        let ray = (target - eye).normalize();
                        let nearest = triangles
                            .iter()
                            .filter_map(|&(name, t)| {
                                let d = ray_triangle(eye, ray, t)?;
                                (d < 1.60).then_some((d, name))
                            })
                            .min_by(|a, b| a.0.total_cmp(&b.0));
                        let result = e.ray_hit_before(
                            room.room_size,
                            [room.door_x, room.entry_width(), room.entry_height()],
                            eye,
                            ray,
                            1.60,
                        );
                        assert_eq!(
                            result.is_some(),
                            nearest.is_some(),
                            "seed {seed}, edge {}, eye {eye:?}, ray {ray:?}, mesh {nearest:?}, shell {result:?}",
                            w.edge
                        );
                        if let Some((t, label)) = result {
                            let (distance, surface) = nearest.unwrap();
                            assert_eq!(label, surface);
                            assert!((t - distance).abs() < 4e-5);
                            if offset != Vec2::ZERO {
                                assert_eq!(label, "wall");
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
