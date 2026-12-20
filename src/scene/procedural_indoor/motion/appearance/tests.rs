use super::*;
use crate::camera::Playback;

#[test]
fn consecutive_rooms_have_independent_circuit_schedules_and_archived_rooms_replay() {
    let schedules = |seed, version| {
        circuit_seeds(seed, version)
            .take(4)
            .map(|key| DimmerCurve::sample(key, 1., version, CIRCUIT_SWITCH_PROBABILITY).unwrap())
            .collect::<Vec<_>>()
    };
    let old = LIGHT_CONTROLS_VERSION - 1;
    assert_eq!(schedules(78716, old)[0], schedules(78717, old)[1]);
    let mut unique = std::collections::HashSet::new();
    for seed in 78700..78956 {
        let current = schedules(seed, LIGHT_CONTROLS_VERSION);
        assert_eq!(current, schedules(seed, LIGHT_CONTROLS_VERSION));
        for curve in current {
            assert!(
                unique.insert(serde_json::to_string(&curve).unwrap()),
                "repeated circuit timing at room {seed}"
            );
        }
    }
}

#[test]
fn archived_dimmers_keep_their_curve_and_json() {
    let json = serde_json::json!({"interval": [0.25,0.75], "end_multiplier": 0.125});
    let curve: DimmerCurve = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(curve).unwrap(), json);
    for i in -10..=110 {
        let progress = i as f32 / 100.;
        let t = ((progress - 0.25) / 0.5).clamp(0., 1.);
        let old: f32 = 1. + (0.125 - 1.) * t * t * (3. - 2. * t);
        assert_eq!(curve.multiplier_at(progress).to_bits(), old.to_bits());
    }
}

#[test]
fn light_control_sampling_spans_both_switch_directions_fades_holds_and_recovery() {
    for probability in [CIRCUIT_SWITCH_PROBABILITY, LAMP_SWITCH_PROBABILITY] {
        let mut groups = [0; 4];
        let mut switch_directions = [0; 2];
        for seed in 0..2048 {
            let sample =
                |fraction, version| DimmerCurve::sample(seed, fraction, version, probability);
            let old = sample(1., LIGHT_CONTROLS_VERSION - 1).unwrap();
            let c = sample(1., LIGHT_CONTROLS_VERSION).unwrap();
            assert!(
                old.interval[0] < old.interval[1]
                    && !old.starts_off
                    && old.restore_interval.is_none()
            );
            assert_eq!(sample(0., LIGHT_CONTROLS_VERSION), None);
            assert_eq!(
                sample(0.37, LIGHT_CONTROLS_VERSION).is_some(),
                sample(0.37, LIGHT_CONTROLS_VERSION - 1).is_some()
            );
            if let Some(subset) = sample(0.37, LIGHT_CONTROLS_VERSION) {
                assert_eq!(subset, c);
            }
            let [a, b] = c.interval;
            let switch = a == b;
            groups[usize::from(switch) * 2 + usize::from(c.restore_interval.is_some())] += 1;
            let initial = c.initial_multiplier();
            let level = c.multiplier_at(b);
            assert_eq!(c.multiplier_at(-1.), initial);
            assert_eq!(c.multiplier_at(a.next_down()), initial);
            assert!((level - c.end_multiplier).abs() < 2e-7);
            if switch {
                switch_directions[usize::from(c.starts_off)] += 1;
                assert_eq!(level, 1. - initial);
            } else {
                assert!(!c.starts_off);
                assert_eq!(c.end_multiplier, old.end_multiplier);
                assert!((c.multiplier_at((a + b) * 0.5) - (initial + level) * 0.5).abs() < 2e-6);
            }
            if let Some([back, end]) = c.restore_interval {
                assert!(back - b >= 0.074 && end < 1.);
                assert_eq!(c.multiplier_at(back.next_down()), level);
                assert_eq!(c.multiplier_at(end), initial);
                assert_eq!(back == end, switch);
                if !switch {
                    assert!(
                        (c.multiplier_at((back + end) * 0.5) - (initial + level) * 0.5).abs()
                            < 2e-6
                    );
                }
                assert_eq!(c.multiplier_at(2.), initial);
            } else {
                assert_eq!(c.multiplier_at(2.), level);
            }
        }
        eprintln!("2048 sources, switch probability {probability}: fade/return fade/switch/return switch {groups:?}, off/on first {switch_directions:?}");
        assert!(groups.iter().all(|&n| n > 120));
        assert!(switch_directions.iter().all(|&n| n > 200));
    }
}

#[test]
fn clock_drives_private_screen_pages_visible_emission_and_direct_power_in_both_directions() {
    let mut scene =
        IndoorManifest::generate_with_humans(78710, Default::default(), 0.5, 0, 0.).unwrap();
    for curve in [
        DimmerCurve {
            interval: [0.2, 0.8],
            end_multiplier: 0.25,
            starts_off: false,
            restore_interval: None,
        },
        DimmerCurve {
            interval: [0.2, 0.2],
            end_multiplier: 1.,
            starts_off: true,
            restore_interval: Some([0.7, 0.7]),
        },
    ] {
        let source = LightSource::Ceiling(0);
        let mut report = IndoorMotionReport::new(default());
        report.appearance.lights.push(LightChange { source, curve });
        scene.indoor_motion = Some(report);
        assert_eq!(
            source.baked_multiplier(&scene),
            curve.initial_multiplier().min(curve.end_multiplier)
        );
        check_playback(&scene, source, curve);
    }
}

fn check_playback(scene: &IndoorManifest, source: LightSource, curve: DimmerCurve) {
    let mut app = App::new();
    app.init_resource::<Playback>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<StandardMaterial>>();
    install(&mut app);
    let pages: [Handle<Image>; 3] = std::array::from_fn(|_| {
        app.world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default())
    });
    let raw = StandardMaterial {
        emissive_texture: Some(pages[0].clone()),
        ..default()
    };
    let mut assets = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
    let screen = assets.add(raw.clone());
    let unchanged = assets.add(raw);
    let emission = LinearRgba::new(8., 4., 2., 1.);
    let aperture = assets.add(StandardMaterial {
        emissive: emission,
        ..default()
    });
    let mut root = AppearancePlayback::default();
    let change = ScreenChange {
        object_id: 0,
        at: 0.2,
        initial_content_seed: 10,
        next_page_seed: 11,
        followup: Some(ScreenPage {
            at: 0.6,
            content_seed: 12,
        }),
    };
    root.screen(change, screen.clone(), pages.clone());
    root.aperture(
        curve,
        aperture.clone(),
        &mut assets.get_mut(&aperture).unwrap(),
    );
    let initial = curve.initial_multiplier();
    assert_eq!(
        assets.get(&aperture).unwrap().emissive.red,
        emission.red * initial
    );
    app.world_mut().spawn(root);
    let mut point_power = 800.;
    let mut spot_power = 240.;
    let point_dimmer = source.bind_light(scene, &mut point_power).unwrap();
    let spot_dimmer = source.bind_light(scene, &mut spot_power).unwrap();
    assert_eq!((point_power, spot_power), (800. * initial, 240. * initial));
    let point = app
        .world_mut()
        .spawn((
            PointLight {
                intensity: point_power,
                ..default()
            },
            point_dimmer,
        ))
        .id();
    let spot = app
        .world_mut()
        .spawn((
            SpotLight {
                intensity: spot_power,
                ..default()
            },
            spot_dimmer,
        ))
        .id();
    let mut previous = None;
    for t in [0., 0.2, 0.51, 0.6, 0.69, 0.7, 1., 0.59, 0.12, 1., 0.] {
        app.world_mut().resource_mut::<Playback>().progress = t;
        app.update();
        let f = curve.multiplier_at(t);
        for id in [point, spot] {
            assert_eq!(
                *app.world().get::<Visibility>(id).unwrap(),
                if f == 0. {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                }
            );
        }
        let tick = app
            .world()
            .entity(point)
            .get_ref::<PointLight>()
            .unwrap()
            .last_changed();
        if let Some((old_gain, old_tick)) = previous {
            if old_gain == f {
                assert_eq!(tick, old_tick, "held power triggered a light update");
            }
        }
        previous = Some((f, tick));
        let assets = app.world().resource::<Assets<StandardMaterial>>();
        assert_eq!(
            assets.get(&screen).unwrap().emissive_texture.as_ref(),
            Some(
                &pages[if t < 0.2 {
                    0
                } else if t < 0.6 {
                    1
                } else {
                    2
                }]
            )
        );
        assert_eq!(
            assets.get(&unchanged).unwrap().emissive_texture.as_ref(),
            Some(&pages[0])
        );
        assert_eq!(
            assets.get(&aperture).unwrap().emissive,
            LinearRgba::new(8. * f, 4. * f, 2. * f, 1.)
        );
        assert_eq!(
            app.world().get::<PointLight>(point).unwrap().intensity,
            800. * f
        );
        assert_eq!(
            app.world().get::<SpotLight>(spot).unwrap().intensity,
            240. * f
        );
        assert_eq!(assets.len(), 3);
        assert_eq!(app.world().resource::<Assets<Image>>().len(), 3);
    }
    // The preview must change the luminous aperture together with both
    // lights, and disabling it must restore the exact recorded switch.
    let mut kiosk = crate::app::KioskPlayback::default();
    kiosk.fade_light_switches = true;
    app.insert_resource(kiosk);
    for t in [0.2, 0.7, 0.2] {
        app.world_mut().resource_mut::<Playback>().progress = t;
        app.update();
        let expected = if curve.starts_off {
            0.5
        } else {
            curve.multiplier_at(t)
        };
        let assets = app.world().resource::<Assets<StandardMaterial>>();
        for gain in [
            assets.get(&aperture).unwrap().emissive.red / emission.red,
            app.world().get::<PointLight>(point).unwrap().intensity / 800.,
            app.world().get::<SpotLight>(spot).unwrap().intensity / 240.,
        ] {
            assert!((gain - expected).abs() < 1e-5, "{gain} at {t}");
        }
    }
    app.world_mut()
        .resource_mut::<crate::app::KioskPlayback>()
        .fade_light_switches = false;
    app.update();
    assert_eq!(
        app.world().get::<PointLight>(point).unwrap().intensity,
        800. * curve.multiplier_at(0.2)
    );
}

#[test]
fn all_display_types_have_different_replayable_second_pages_at_the_same_mip_resolution() {
    for kind in [
        screens::DisplayKind::Desktop,
        screens::DisplayKind::Phone,
        screens::DisplayKind::Television,
    ] {
        let seed = (0..100)
            .find(|&seed| !screens::parameters_for(seed, kind).dormant)
            .unwrap();
        let first = match kind {
            screens::DisplayKind::Desktop => screens::pixels(seed),
            screens::DisplayKind::Phone => screens::mobile_pixels(seed),
            screens::DisplayKind::Television => screens::television_pixels(seed),
        };
        let next = screens::next_page(seed, kind, 29);
        assert_eq!(next.texture_descriptor.size.width, 256);
        assert!(next.texture_descriptor.mip_level_count > 1);
        assert!(
            next.data == screens::next_page(seed, kind, 29).data,
            "deterministic alternate page"
        );
        assert!(
            first.as_slice() != &next.data.as_ref().unwrap()[..first.len()],
            "unchanged page for {kind:?}"
        );
    }
}

#[test]
fn sampled_room_programs_respect_installed_circuits_power_state_and_nested_probabilities() {
    use crate::scene::procedural_indoor::{layout::IndoorLayout, objects, validation};
    let mut rooms = vec![];
    let mut screen_count = 0;
    let mut ceiling_count = 0;
    let mut lamp_count = 0;
    let mut elapsed = std::time::Duration::ZERO;
    for (i, layout) in IndoorLayout::PROFILES.into_iter().enumerate() {
        let scene =
            IndoorManifest::generate_with_humans(88200 + i as u64, layout, 0.66, 2, 0.).unwrap();
        validation::validate_layout(&scene).unwrap();
        // Appearance admission only inspects geometry for optical faces.
        let geometry = SceneGeometry {
            architecture: default(),
            humans: vec![],
            objects: scene
                .objects
                .iter()
                .map(|o| {
                    if display(o.kind).is_some() {
                        objects::build_manifest_object(&scene, o)
                    } else {
                        Assembly::default()
                    }
                })
                .collect(),
        };
        let sample = |fraction| {
            AppearanceTimeline::sample(
                &scene,
                &geometry,
                &IndoorMotionConfig {
                    screen_change_fraction: fraction,
                    light_change_fraction: fraction,
                    ..default()
                },
            )
        };
        assert!(sample(0.).is_empty());
        let start = std::time::Instant::now();
        let all = sample(1.);
        elapsed += start.elapsed();
        assert_eq!(all, sample(1.));
        assert!(all
            .screens
            .windows(2)
            .all(|p| p[0].object_id < p[1].object_id));
        assert!(all.lights.windows(2).all(|p| p[0].source < p[1].source));
        let subset = sample(0.4);
        assert!(subset.screens.iter().all(|v| all.screens.contains(v)));
        assert!(subset.lights.iter().all(|v| all.lights.contains(v)));
        let positions = architecture::fixture_positions(&scene);
        let powered: Vec<_> = architecture::powered_ceiling_fixtures(&scene, &positions)
            .map(|(i, _, _, _)| i)
            .collect();
        let ceiling: Vec<_> = all
            .lights
            .iter()
            .filter_map(|l| match l.source {
                LightSource::Ceiling(i) => Some(i),
                _ => None,
            })
            .collect();
        assert_eq!(ceiling, powered);
        let wiring = scene
            .domain()
            .and_then(|d| d.photometry.ceiling_circuits.as_ref())
            .unwrap();
        let mut circuits = std::collections::BTreeMap::new();
        for light in &all.lights {
            if let LightSource::Ceiling(i) = light.source {
                if let Some(previous) = circuits.insert(wiring.mount_circuits[i], light.curve) {
                    assert_eq!(previous, light.curve);
                }
            } else if let LightSource::Object(id) = light.source {
                assert!(photometry::lamp(&scene, &scene.objects[id]).lumens > 0.);
            }
        }
        for sc in &all.screens {
            let (surface, device) = display(scene.objects[sc.object_id].kind).unwrap();
            assert!(!screens::parameters_for(sc.initial_content_seed, device).dormant);
            assert!(geometry.objects[sc.object_id]
                .parts
                .keys()
                .any(|(s, _)| *s == surface));
        }
        screen_count += all.screens.len();
        ceiling_count += ceiling.len();
        lamp_count += all.lights.len() - ceiling.len();
        rooms.push(serde_json::json!({"seed":scene.seed,"layout":layout,"screens":all.screens.len(),"ceiling_sources":ceiling.len(),"object_lamps":all.lights.len()-ceiling.len(),"active_ceiling_circuits":circuits.len()}));
    }
    assert!(screen_count > 10 && ceiling_count > 20 && lamp_count > 0);
    let path = std::path::Path::new("out/indoor_temporal_programs");
    std::fs::create_dir_all(path).unwrap();
    std::fs::write(path.join("program-sample.json"),serde_json::to_vec_pretty(&serde_json::json!({"rooms":rooms,"active_screen_count":screen_count,"powered_ceiling_sources":ceiling_count,"powered_object_lamps":lamp_count,"appearance_selection_ms_total":elapsed.as_secs_f64()*1000.})).unwrap()).unwrap();
}
