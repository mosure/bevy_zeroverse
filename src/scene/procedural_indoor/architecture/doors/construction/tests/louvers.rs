use super::*;
use crate::scene::procedural_indoor::envelope::ray_triangle;

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn fitted_grilles_span_the_leaf_without_resampling_the_door_or_its_clearance() {
    let mut profiles = [0u32; 3];
    let mut rake_finish = [[0u32; 2]; 2];
    let mut openings = Vec::new();
    let mut height_bands = [0usize; 8];
    for mechanism in DoorMechanism::ALL {
        for seed in 0..384 {
            let mut d = door(seed, mechanism);
            // Isolate the louver upgrade from later changes to latch stock.
            d.program = DoorProgram::sample_at(seed, mechanism, 441);
            let original = DoorProgram::sample_at(seed, mechanism, 440);
            assert_eq!(
                d.program.louver_stock.is_some(),
                d.program.panel == DoorPanel::Louvered
            );
            let mut archive = d.clone();
            archive.program = original.clone();
            let stock = d.program.louver_stock.take();
            assert_eq!(d.program, original);
            assert!(!serde_json::to_value(&original)
                .unwrap()
                .as_object()
                .unwrap()
                .contains_key("louver_stock"));
            let Some(stock) = stock else { continue };
            d.program.louver_stock = Some(stock);
            assert!(d.program.validate());
            assert_eq!(
                serde_json::from_slice::<DoorProgram>(&serde_json::to_vec(&d.program).unwrap())
                    .unwrap(),
                d.program
            );
            let mut invalid = d.program.clone();
            invalid.louver_stock.as_mut().unwrap().pitch_m = 0.;
            assert!(!invalid.validate());
            assert_eq!(d.obstacles(), archive.obstacles());
            let j = Joinery::sample(&d.program);
            for (i, leaf) in d.leaves().into_iter().enumerate() {
                let field = Fit::new(&archive, leaf, i, &j).opening.unwrap();
                let hole = Fit::new(&d, leaf, i, &j).opening.unwrap();
                assert!(field.contains(hole.min) && field.contains(hole.max));
                let bank = stock.fit(hole, leaf.size.z);
                let (s, c) = stock.rake_rad.abs().sin_cos();
                assert!(bank.chord > bank.gauge && bank.chord * s + bank.gauge * c < leaf.size.z);
                assert!(bank.chord * c + bank.gauge * s < bank.pitch);
                assert!((1..=96).contains(&bank.count()));
            }
            profiles[if stock.height_fraction > 0.7 {
                0
            } else if stock.vertical_position < 0.5 {
                1
            } else {
                2
            }] += 1;
            rake_finish[usize::from(stock.rake_rad > 0.)][usize::from(stock.metal_insert)] += 1;
            openings.push(stock.height_fraction * stock.width_fraction);
            height_bands[((stock.height_fraction * 8.).floor() as usize).min(7)] += 1;
        }
    }
    openings.sort_by(f32::total_cmp);
    assert!(
        height_bands[1..].iter().all(|n| *n >= 5),
        "{height_bands:?}"
    );
    assert!(profiles.iter().all(|n| *n >= 32));
    assert!(rake_finish.iter().flatten().all(|n| *n >= 24));
    assert!(openings[openings.len() / 10] < 0.22 && openings[openings.len() * 9 / 10] > 0.78);
    eprintln!("vented programs={} tall/lower/upper={profiles:?} signed rake x finish={rake_finish:?} aperture area fractions p10/p50/p90={:.3}/{:.3}/{:.3}",openings.len(), openings[openings.len()/10], openings[openings.len()/2], openings[openings.len()*9/10]);
}

#[test]
fn sight_rays_match_the_machined_reveal_and_beveled_sections_from_both_faces() {
    let mut tested = 0;
    let mut hits = 0;
    let mut gaps = 0;
    let mut hardware_hits = 0;
    let mut max_error = 0.0_f32;
    for mechanism in [
        DoorMechanism::Hinged,
        DoorMechanism::Paired,
        DoorMechanism::Sliding,
        DoorMechanism::Telescoping,
    ] {
        let mut cases = 0;
        for seed in 0..256 {
            let mut d = door(seed, mechanism);
            let Some(stock) = d.program.louver_stock else {
                continue;
            };
            d.yaw = 0.73;
            d.program.opening = 0.64;
            let j = Joinery::sample(&d.program);
            for (i, leaf) in d.leaves().into_iter().enumerate() {
                let fit = Fit::new(&d, leaf, i, &j);
                let bank = stock.fit(fit.opening.unwrap(), leaf.size.z);
                let mut assembly = Assembly::default();
                let labels = labels(&j);
                panel::build(&mut assembly, &d.program, leaf, &fit, &j, i, &labels);
                hardware::build(
                    &mut assembly,
                    &d.program,
                    leaf,
                    i,
                    &fit,
                    &j,
                    &labels.hardware,
                );
                let triangles: Vec<_> = assembly
                    .parts
                    .iter()
                    .flat_map(|((_, label), g)| {
                        let hardware = label == &labels.hardware;
                        g.indices.as_chunks::<3>().0.iter().map(move |ix| {
                            (hardware, ix.map(|id| Vec3::from(g.positions[id as usize])))
                        })
                    })
                    .collect();
                let mut rng = stream(seed, 441_301 + i as u64);
                for side in [-1., 1.] {
                    for sample in 0..72 {
                        // Include oblique profile hits and rays grazing a reveal.
                        let f = Vec2::new(
                            if sample % 3 == 0 {
                                rng.random_range(0.96..1.016)
                            } else {
                                rng.random_range(0.15..0.85)
                            },
                            rng.random_range(0.01..0.99),
                        );
                        let point = bank.opening.min + f * bank.opening.size();
                        let ray = Vec3::new(
                            rng.random_range(-0.7..0.7),
                            rng.random_range(-1.8..1.8),
                            -side,
                        )
                        .normalize();
                        let eye = point.extend(0.) - ray * 0.45;
                        let proxy = bank.sight_hit(eye, ray, leaf.size * 0.5);
                        let world_eye = leaf.transform.transform_point(eye);
                        let world_ray = leaf.transform.rotation * ray;
                        let first = triangles
                            .iter()
                            .filter_map(|&(hardware, tri)| {
                                ray_triangle(world_eye, world_ray, tri).map(|t| (t, hardware))
                            })
                            .min_by(|a, b| a.0.total_cmp(&b.0));
                        // A handle can lie in front of the cut, and a bonded hand
                        // plate replaces the exposed leaf skin on the latch stile.
                        // Only rays that actually see the panel can measure its section.
                        if first.is_some_and(|(_, hardware)| hardware) {
                            hardware_hits += 1;
                            continue;
                        }
                        let mesh = first.map(|(t, _)| t);
                        assert_eq!(
                            proxy.is_some(),
                            mesh.is_some(),
                            "{mechanism:?} seed={seed} leaf={i} at={point:?} ray={ray:?}"
                        );
                        if let Some(t) = proxy {
                            let error = (t - mesh.unwrap()).abs();
                            max_error = max_error.max(error);
                            assert!(
                                error < 0.00012,
                                "{mechanism:?}/{seed}/{i} error={error}m at {point:?}, ray={ray:?}"
                            );
                            hits += 1;
                        } else {
                            gaps += 1;
                        }
                        tested += 1;
                    }
                }
            }
            cases += 1;
            if cases == 5 {
                break;
            }
        }
        assert_eq!(cases, 5);
    }
    assert!(hits > 2000 && gaps > 400);
    eprintln!(
        "door sight oracle rays={tested} solid={hits} open={gaps} foreground_hardware={hardware_hits} max_depth_error_m={max_error:.7}"
    );
}

#[test]
fn metal_insert_replaces_the_leaf_face_and_lines_the_throat() {
    let d = (0..512)
        .map(|seed| door(seed, DoorMechanism::Hinged))
        .find(|d| {
            d.program.finish != Surface::Metal
                && d.program.louver_stock.is_some_and(|v| v.rim_m > 0.)
        })
        .unwrap();
    let stock = d.program.louver_stock.unwrap();
    let j = Joinery::sample(&d.program);
    let mut leaf = d.leaves()[0];
    leaf.transform = Transform::IDENTITY;
    let fit = Fit::new(&d, leaf, 0, &j);
    let cut = fit.opening.unwrap();
    let clear = stock.fit(cut, leaf.size.z).opening;
    let mut assembly = Assembly::default();
    panel::build(&mut assembly, &d.program, leaf, &fit, &j, 0, &labels(&j));
    let y = cut.center().y + 0.13 * cut.height();
    let leading_x = if fit.side > 0. { cut.max.x } else { cut.min.x };
    for side in [-1., 1.] {
        let eye_z = side * 0.45;
        for (offset, surface) in [
            (0.003, d.program.finish),
            (-stock.rim_m * 0.48, Surface::Metal),
        ] {
            let eye = Vec3::new(leading_x + fit.side * offset, y, eye_z);
            let z_plane = side * leaf.size.z * 0.5;
            let front: Vec<_> = assembly
                .parts
                .iter()
                .flat_map(|((s, _), g)| {
                    g.indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .filter_map(move |indices| {
                            let tri = indices.map(|id| Vec3::from(g.positions[id as usize]));
                            let dist = ray_triangle(eye, Vec3::NEG_Z * side, tri)?;
                            ((eye_z - side * dist - z_plane).abs() < 0.00002).then_some(*s)
                        })
                })
                .collect();
            assert_eq!(
                front,
                [surface],
                "coincident or missing metal or leaf surface"
            );
        }
    }
    let clear_x = if fit.side > 0. {
        clear.max.x
    } else {
        clear.min.x
    };
    let eye = Vec3::new(clear_x - fit.side * 0.001, y, leaf.size.z * 0.49);
    let ray = Vec3::X * fit.side;
    let (distance, surface) = assembly
        .parts
        .iter()
        .flat_map(|((surface, _), g)| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(move |indices| {
                    ray_triangle(
                        eye,
                        ray,
                        indices.map(|i| Vec3::from(g.positions[i as usize])),
                    )
                    .map(|t| (t, *surface))
                })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    assert_eq!(surface, Surface::Metal);
    assert!((distance - 0.001).abs() < 0.00001);
}
