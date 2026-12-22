use super::*;

#[test]
fn broad_and_narrow_stock_keep_varied_joint_profiles_and_the_height_draw() {
    for wood in [true, false] {
        for pitch in [MIN_PITCH, 0.123, 0.181, MAX_PITCH] {
            let limit = if wood { 0.027 } else { 0.035 };
            let mut widths = [0u16; 370];
            let mut depths = [0u16; 170];
            let mut current = stream(71, u64::from_le_bytes(*b"WallRibs"));
            let mut previous = current.clone();
            for _ in 0..512 {
                let (width, depth) = joint_dimensions(&mut current, pitch, wood, FITTED_JOINTS);
                joint_dimensions(&mut previous, pitch, wood, FITTED_JOINTS - 1);
                assert_eq!(current.random::<u32>(), previous.random::<u32>());
                assert!((0.008..=limit).contains(&width));
                assert!((0.004..=0.0155).contains(&depth));
                assert!(width <= pitch * 0.27 && depth <= width * 1.20);
                widths[(width * 10_000.).round() as usize] += 1;
                depths[(depth * 10_000.).round() as usize] += 1;
            }
            // No tenth-millimetre bin should account for a tenth of the
            // installations, even at the widest legal pitch.
            assert!(widths.iter().chain(&depths).all(|&n| n < 51));
        }
    }
}

#[test]
fn upright_runs_replay_at_a_bounded_pitch_and_keep_the_sheet_finish() {
    let mut scene =
        IndoorManifest::generate_with_humans(7500048, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let envelope = scene.envelope.take().unwrap();
    let wall = envelope
        .walls
        .iter()
        .max_by(|a, b| {
            let length = |w: &EnvelopeWall| {
                let f = &envelope.footprint;
                f[w.edge].distance(f[(w.edge + 1) % f.len()])
            };
            length(a).total_cmp(&length(b))
        })
        .unwrap();
    let f = &envelope.footprint;
    let span = f[wall.edge].distance(f[(wall.edge + 1) % f.len()]);
    for stock in [
        LiningStock::Veneer,
        LiningStock::AcousticFabric,
        LiningStock::CeramicSlab,
    ] {
        let panel = WallLining {
            stock,
            height_m: 1.66,
            module_width_m: 0.85,
            phase: 0.27,
            joint_width_m: 0.006,
            joint_depth_m: 0.004,
            finish_slot: 2,
            courses: Some(WallCourses {
                height_m: 0.67,
                phase: 0.22,
                header_bond: None,
                bond_offset: 0.5,
            }),
        };
        let mut heights = [0u32; 3];
        let mut pitches = std::collections::BTreeSet::new();
        for seed in 0..384 {
            scene.seed = seed;
            scene.generator_version = VERSION - 1;
            assert_eq!(panel.upright(&scene, &envelope, wall), panel);
            scene.generator_version = FITTED_JOINTS;
            let sample = panel.upright(&scene, &envelope, wall);
            assert_eq!(sample, panel.upright(&scene, &envelope, wall));
            assert!(sample.valid_installation(FITTED_JOINTS, span));
            scene.generator_version = FITTED_JOINTS - 1;
            let archived = panel.upright(&scene, &envelope, wall);
            assert_eq!(
                archived,
                WallLining {
                    joint_width_m: archived.joint_width_m,
                    joint_depth_m: archived.joint_depth_m,
                    ..sample
                }
            );
            if !sample.is_ribbed() {
                assert_eq!(sample, panel);
                continue;
            }
            assert_eq!(
                (sample.finish_slot, sample.stock, sample.phase),
                (panel.finish_slot, stock, panel.phase)
            );
            assert!(sample.courses.is_none());
            assert!(span / sample.module_width_m <= MAX_RIBS + 1e-4);
            let archive = serde_json::to_string(&sample).unwrap();
            assert_eq!(
                serde_json::from_str::<WallLining>(&archive).unwrap(),
                sample
            );
            assert!(!sample.valid_installation(VERSION - 1, span));
            assert!(!sample.valid_installation(VERSION, sample.module_width_m * (MAX_RIBS + 1.)));
            pitches.insert((sample.module_width_m * 1000.).round() as u16);
            heights[usize::from(sample.height_m > 1.39) + usize::from(sample.height_m > 2.45)] += 1;
            for bad in [
                WallLining {
                    courses: panel.courses,
                    ..sample
                },
                WallLining {
                    joint_depth_m: 0.018,
                    ..sample
                },
                WallLining {
                    joint_width_m: 0.05,
                    ..sample
                },
                WallLining {
                    module_width_m: 0.02,
                    ..sample
                },
                WallLining {
                    stock: LiningStock::CeramicSlab,
                    ..sample
                },
            ] {
                assert!(!bad.valid(), "{bad:?}");
            }
        }
        if stock == LiningStock::CeramicSlab {
            assert!(pitches.is_empty());
        } else {
            assert!(heights.iter().all(|&n| n >= 12), "{stock:?} {heights:?}");
            assert!((78..176).contains(&heights.iter().sum::<u32>()));
            assert!(pitches.len() > 45);
        }
    }
}
