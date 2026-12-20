use super::*;
use crate::scene::procedural_indoor::{cameras::CameraSettings, layout::IndoorLayout};
use bevy::ecs::system::RunSystemOnce;

#[test]
fn fade_light_switches_is_a_live_kiosk_view_preference() {
    let path = "@fade_light_switches";
    for kiosk in [true, false] {
        let config = if kiosk {
            BevyZeroverseConfig::kiosk_preset()
        } else {
            BevyZeroverseConfig::default()
        };
        let mut state = EditorState::new(&config);
        state.view.page = Page::View;
        assert_eq!(
            fields::items(&state)
                .iter()
                .any(|item| matches!(item, fields::Item::Field(f) if f.path == path)),
            kiosk
        );
        assert_eq!(value(&state, path), json!(kiosk));
        if kiosk {
            let applied = state.applied.clone();
            assert!(!edit(&mut state, path, json!(false)).unwrap());
            assert_eq!(value(&state, path), json!(false));
            assert_eq!(state.applied, applied);
            assert!(share::query(&config, &state.view).contains("view.fade_light_switches=false"));
        }
    }
}

#[test]
fn playback_pause_scrub_share_and_resume_keep_the_selected_curve_and_position() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::CornellCube,
        playback_mode: PlaybackMode::EaseInOutCubic,
        ..default()
    };
    let mut world = World::new();
    world.insert_resource(config.clone());
    world.insert_resource(Playback {
        mode: config.playback_mode,
        progress: 0.75,
        direction: -1.,
        ..default()
    });
    let mut state = EditorState::new(&config);
    state.view.page = Page::View;
    let choices = fields::items(&state)
        .into_iter()
        .find_map(|item| match item {
            fields::Item::Field(f) if f.path == "/playback_mode" => Some(f.kind),
            _ => None,
        });
    let Some(fields::Kind::Choice(options)) = choices else {
        panic!("missing playback selector")
    };
    for mode in PlaybackMode::value_variants() {
        assert!(
            options.iter().any(|(_, value)| *value == json!(mode)),
            "{mode:?}"
        );
    }
    state.view.progress = 0.75;
    assert_eq!(value(&state, "@progress"), json!(0.9375));
    toggle_playback(&mut world, &mut state).unwrap();
    assert_eq!(world.resource::<Playback>().mode, PlaybackMode::Still);
    assert_eq!(world.resource::<Playback>().progress, 0.9375);
    assert_eq!(state.view.paused_curve, Some(PlaybackMode::EaseInOutCubic));
    let (active, view) = share::snapshot(&state).unwrap();
    let link = share::query(&active, &view);
    let restored = super::super::config_with_query(config, decode_query(&link)).unwrap();
    let saved = model::ViewState::parse(restored.viewer_state.as_deref().unwrap()).unwrap();
    assert_eq!(saved.paused_curve, view.paused_curve);
    assert_eq!((saved.progress, saved.direction), (0.9375, -1.));
    assert_eq!(restored.playback_mode, PlaybackMode::Still);

    world.insert_resource(EditorState::new(&restored));
    world.insert_resource(restored);
    world.insert_resource(Playback::default());
    world.init_resource::<Time>();
    world.run_system_once(share::synchronize).unwrap();
    let mut state = world.remove_resource::<EditorState>().unwrap();
    toggle_playback(&mut world, &mut state).unwrap();
    assert_eq!(
        world.resource::<Playback>().mode,
        PlaybackMode::EaseInOutCubic
    );
    assert_eq!(world.resource::<Playback>().direction, -1.);
    assert!((world.resource::<Playback>().trajectory_progress() - 0.9375).abs() < 1e-6);
    edit(&mut state, "/playback_mode", json!("Smootherstep")).unwrap();
    live_update(&mut world, &mut state, "/playback_mode").unwrap();
    assert!((world.resource::<Playback>().trajectory_progress() - 0.9375).abs() < 1e-6);
    edit(&mut state, "@progress", json!(0.4)).unwrap();
    live_update(&mut world, &mut state, "@progress").unwrap();
    assert_eq!(world.resource::<Playback>().progress, 0.4);
    toggle_playback(&mut world, &mut state).unwrap();
    assert_eq!(
        world.resource::<Playback>().mode,
        PlaybackMode::Smootherstep
    );
    assert_eq!(world.resource::<Playback>().direction, -1.);
    assert!((world.resource::<Playback>().trajectory_progress() - 0.4).abs() < 1e-6);
    assert!(state.view.paused_curve.is_none());
}

#[test]
fn room_roll_slider_shares_a_sparse_camera_policy() {
    let mut config = super::super::web_viewer_defaults();
    config.scene_type = ZeroverseSceneType::ProceduralIndoor;
    let mut state = EditorState::new(&config);
    state.view.page = Page::Cameras;
    let path = "/indoor_camera/roll/max_degrees";
    assert!(fields::items(&state)
        .iter()
        .any(|i| matches!(i, fields::Item::Field(f) if f.path == path)));
    assert!(!share::query(&config, &state.view).contains("camera.roll."));
    assert!(!edit(&mut state, "/indoor_camera/roll/spread", json!(0.4)).unwrap());
    assert!(!edit(
        &mut state,
        "/indoor_camera/roll/wide_probability",
        json!(0.6)
    )
    .unwrap());
    for degrees in [0., 3.5, 38.] {
        assert!(!edit(&mut state, path, json!(degrees)).unwrap());
        let query = share::query(&state.config().unwrap(), &state.view);
        assert!(query.contains("camera.roll.max_degrees="));
        assert!(query.contains("camera.roll.spread=0.4"));
        assert!(query.contains("camera.roll.wide_probability=0.6"));
        let restored =
            super::super::config_with_query(config.clone(), decode_query(&query)).unwrap();
        assert_eq!(
            CameraSettings::parse(restored.indoor_camera.as_deref().unwrap())
                .unwrap()
                .roll
                .max_degrees,
            degrees
        );
    }
}

#[test]
fn camera_gizmo_scale_controls_are_live_and_scoped_to_the_viewport() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>()
        .init_resource::<Playback>()
        .add_message::<RegenerateSceneEvent>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    state.view.page = Page::View;
    state.draft["scene_type"] = json!("ProceduralIndoor");
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    for (schematic, path, other) in [
        (
            false,
            "/camera_gizmo_scale",
            "/schematic_camera_gizmo_scale",
        ),
        (true, "/schematic_camera_gizmo_scale", "/camera_gizmo_scale"),
    ] {
        state.draft["room_schematic"] = json!(schematic);
        let fields = fields::items(&state);
        assert!(fields
            .iter()
            .any(|i| matches!(i, fields::Item::Field(f) if f.path == path)));
        assert!(!fields
            .iter()
            .any(|i| matches!(i, fields::Item::Field(f) if f.path == other)));
        assert!(model::live(path));
        for scale in [0.1_f32, 0.5, 2., 4.] {
            assert!(
                !edit(&mut state, path, json!(scale)).unwrap(),
                "no panel rebuild during drag"
            );
            live_update(app.world_mut(), &mut state, path).unwrap();
            let live = app.world().resource::<BevyZeroverseConfig>();
            assert_eq!(model::expand(live).pointer(path), Some(&json!(scale)));
            assert_eq!(live.indoor_density, 0.65, "do not apply pending geometry");
            assert!(app
                .world()
                .resource::<Messages<RegenerateSceneEvent>>()
                .is_empty());
        }
    }
}

#[test]
fn capture_rgb_overlays_are_live_independent_and_shareable_in_grid() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>()
        .add_message::<RegenerateSceneEvent>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    state.view.page = Page::View;
    state.draft["camera_grid"] = json!(true);
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    for (key, value) in [
        ("object_obbs", json!(true)),
        ("human_poses", json!(true)),
        ("camera_frustums", json!(true)),
        ("camera_trajectories", json!(true)),
        ("camera_scale", json!(2.0)),
    ] {
        let path = format!("/rgb_gizmos/{key}");
        assert!(fields::items(&state)
            .iter()
            .any(|i| matches!(i, fields::Item::Field(f) if f.path == path)));
        edit(&mut state, &path, value.clone()).unwrap();
        live_update(app.world_mut(), &mut state, &path).unwrap();
        assert_eq!(state.applied.pointer(&path), Some(&value));
        let live = app.world().resource::<BevyZeroverseConfig>();
        assert_eq!(model::expand(live).pointer(&path), Some(&value));
        assert_eq!(live.indoor_density, 0.65);
    }
    assert!(app
        .world()
        .resource::<Messages<RegenerateSceneEvent>>()
        .is_empty());
    state.draft["room_schematic"] = json!(true);
    assert!(!fields::items(&state)
        .iter()
        .any(|i| matches!(i,fields::Item::Field(f) if f.path.starts_with("/rgb_gizmos/"))));
}

fn decode_query(query: &str) -> impl Iterator<Item = (String, String)> + '_ {
    fn decode(s: &str) -> String {
        let bytes = s.as_bytes();
        let mut out = vec![];
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    }
    query.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (k, v) = p.split_once('=').unwrap();
        (decode(k), decode(v))
    })
}

#[test]
fn ceiling_mount_controls_preserve_walkthrough_policy_and_share_compactly() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..default()
    };
    let mut state = EditorState::new(&config);
    state.view.page = Page::Cameras;
    let applied = state.applied.clone();
    let lenses = state.draft["indoor_camera"]["lenses"].clone();
    let intrinsics = state.draft["indoor_camera"]["intrinsics"].clone();
    assert!(edit(&mut state, "@ceiling_mount", json!(true)).unwrap());
    assert_eq!(state.draft["indoor_camera"]["lenses"], lenses);
    let query = share::query(&state.config().unwrap(), &state.view);
    assert!(decode_query(&query)
        .any(|(key, v)| key == "camera.ceiling_mount.probability" && v == "0.5"));
    assert!(!decode_query(&query).any(|(key, _)| key.contains("tilt_degrees")));
    for (path, v) in [
        (
            "/indoor_camera/ceiling_mount/lenses/probability",
            json!(0.8),
        ),
        ("/indoor_camera/ceiling_mount/intrinsics/bias", json!(0.3)),
        ("/indoor_camera/ceiling_mount/probability", json!(0.5)),
        ("/indoor_camera/ceiling_mount/motion_fraction", json!(0.7)),
        ("/indoor_camera/ceiling_mount/travel_m/1", json!(1.5)),
        ("/indoor_camera/ceiling_mount/standoff_m/1", json!(0.35)),
        ("/indoor_camera/ceiling_mount/tilt_degrees/0", json!(2.)),
        ("/indoor_camera/ceiling_mount/tilt_degrees/1", json!(18.)),
    ] {
        assert!(!edit(&mut state, path, v).unwrap());
    }
    assert_eq!(state.applied, applied);
    assert_eq!(state.draft["indoor_camera"]["lenses"], lenses);
    assert_eq!(state.draft["indoor_camera"]["intrinsics"], intrinsics);
    let fields = fields::items(&state);
    assert!(fields
        .iter()
        .any(|i| matches!(i, fields::Item::Field(f) if f.path == "@camera_motion_percent")));
    assert!(fields.iter().any(|i| matches!(i, fields::Item::Field(f) if f.path == "/indoor_camera/ceiling_mount/lenses/fov_degrees/0")));
    assert!(fields.iter().any(|i| matches!(i, fields::Item::Field(f) if f.path == "/indoor_camera/ceiling_mount/tilt_degrees/1")));
    let query = share::query(&state.config().unwrap(), &state.view);
    let parsed =
        super::super::config_with_query(BevyZeroverseConfig::default(), decode_query(&query))
            .unwrap();
    let p = CameraSettings::parse(parsed.indoor_camera.as_deref().unwrap()).unwrap();
    let ceiling = p.ceiling_mount.unwrap();
    assert_eq!(ceiling.lenses.probability, 0.8);
    assert_eq!(ceiling.intrinsics.bias, 0.3);
    assert_eq!(ceiling.standoff_m, [0.12, 0.35]);
    assert_eq!(ceiling.tilt_degrees, [2., 18.]);
    assert_eq!(ceiling.probability, 0.5);
    assert_eq!(ceiling.motion_fraction, 0.7);
    assert_eq!(ceiling.travel_m, [0.1, 1.5]);
    edit(&mut state, "@ceiling_mount", json!(false)).unwrap();
    assert_eq!(state.draft["indoor_camera"]["lenses"], lenses);
    assert_eq!(state.draft["indoor_camera"]["intrinsics"], intrinsics);
}

#[test]
fn supersampling_defaults_to_auto_and_shares_without_automatic_regeneration() {
    let config = BevyZeroverseConfig::default();
    assert_eq!(config.ssaa_factor, 0);
    let mut old = serde_json::to_value(&config).unwrap();
    old.as_object_mut().unwrap().remove("ssaa_factor");
    assert_eq!(
        serde_json::from_value::<BevyZeroverseConfig>(old)
            .unwrap()
            .ssaa_factor,
        0
    );
    let mut state = EditorState::new(&config);
    let applied = state.applied.clone();
    edit(&mut state, "/ssaa_factor", json!(2)).unwrap();
    let config = state.config().unwrap();
    assert_eq!(config.ssaa_factor, 2);
    assert_eq!(state.applied, applied);
    let query = share::query(&config, &state.view);
    let parsed =
        super::super::config_with_query(BevyZeroverseConfig::default(), decode_query(&query))
            .unwrap();
    assert_eq!(parsed.ssaa_factor, 2);
    state.draft["ssaa_factor"] = json!(5);
    assert!(state.config().is_err());
}

#[test]
fn capacity_evidence_controls_do_not_change_or_share_scene_configuration() {
    let config = BevyZeroverseConfig::default();
    let mut state = EditorState::new(&config);
    let draft = state.draft.clone();
    let query = share::query(&config, &state.view);
    assert!(state.capacity_status().contains("No imported"));
    assert!(edit(
        &mut state,
        "@capacity_receipt",
        json!({"schema_version":999})
    )
    .is_err());
    assert!(state.capacity_receipt.is_none());
    edit(&mut state, "@capacity_receipt", Value::Null).unwrap();
    assert_eq!(state.draft, draft);
    assert!(!state.pending());
    assert_eq!(share::query(&state.config().unwrap(), &state.view), query);
    assert!(!query.contains("capacity_receipt"));
}

#[test]
fn camera_motion_percentage_preserves_travel_animation_and_shared_urls() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_camera: Some(
            r#"{"handheld":{},"path_length_min":0.01,"path_length_max":0.6}"#.into(),
        ),
        indoor_motion: Some("{}".into()),
        ..default()
    };
    let mut state = EditorState::new(&config);
    let applied = state.applied.clone();
    let travel = state.draft["indoor_camera"].clone();
    assert_eq!(value(&state, "@camera_motion_percent"), json!(100.));
    for fraction in [0., 37., 100.] {
        assert!(
            !edit(&mut state, "@camera_motion_percent", json!(fraction)).unwrap(),
            "slider must retain its entity while dragging"
        );
        let config = state.config().unwrap();
        let settings = CameraSettings::parse(config.indoor_camera.as_deref().unwrap()).unwrap();
        assert!((settings.motion_fraction - fraction as f32 / 100.).abs() < 1e-6);
        assert_eq!(state.applied, applied);
        assert_eq!(state.draft["indoor_camera"]["handheld"], travel["handheld"]);
        assert_eq!(
            state.draft["indoor_camera"]["path_length_max"],
            travel["path_length_max"]
        );
        assert!(config.indoor_motion.is_some());
        let query = share::query(&config, &state.view);
        let pairs = decode_query(&query);
        let roundtrip =
            super::super::config_with_query(BevyZeroverseConfig::default(), pairs).unwrap();
        assert_eq!(
            CameraSettings::parse(roundtrip.indoor_camera.as_deref().unwrap()).unwrap(),
            settings
        );
    }
    assert!(edit(&mut state, "@camera_motion_percent", json!(-1.)).is_err());
    assert!(edit(&mut state, "@camera_motion_percent", json!(101.)).is_err());
}

#[test]
fn lens_controls_migrate_explicit_old_distribution_only_when_edited() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_camera: Some(r#"{"intrinsics":{"ultra_wide_probability":0.7}}"#.into()),
        ..default()
    };
    let mut state = EditorState::new(&config);
    assert_eq!(
        state.draft["indoor_camera"]["intrinsics"]["ultra_wide_probability"],
        json!(0.7f32)
    );
    let baseline = state.draft["indoor_camera"]["multiview"].clone();
    assert!(!edit(&mut state, "@lens_spread", json!(0.4)).unwrap());
    assert!(!edit(&mut state, "@lens_bias", json!(-0.35)).unwrap());
    let settings =
        CameraSettings::parse(state.config().unwrap().indoor_camera.as_deref().unwrap()).unwrap();
    assert_eq!(settings.intrinsics.spread, 0.4);
    assert_eq!(settings.intrinsics.bias, -0.35);
    assert_eq!(settings.intrinsics.ultra_wide_probability, None);
    assert_eq!(state.draft["indoor_camera"]["multiview"], baseline);
    assert!(state.pending());
}

#[test]
fn optical_center_and_graph_controls_roundtrip_and_do_not_regenerate() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    let applied = state.applied.clone();
    edit(&mut state, "@lens_x", json!(0.12)).unwrap();
    edit(&mut state, "@lens_y", json!(0.08)).unwrap();
    edit(&mut state, "@overlap_graph", json!("connected")).unwrap();
    let config = model::validate(&state.draft).unwrap();
    let restored = EditorState::new(&config);
    assert_eq!(value(&restored, "@overlap_graph"), json!("connected"));
    assert!((value(&restored, "@lens_x").as_f64().unwrap() - 0.12).abs() < 1e-6);
    assert_eq!(state.applied, applied);
    edit(&mut state, "@mixture", json!(true)).unwrap();
    assert!(model::validate(&state.draft).is_err());
}

#[test]
fn ultra_wide_controls_are_drafts_and_roundtrip_as_typed_camera_policy() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    let original = state.applied.clone();
    edit(
        &mut state,
        "/indoor_camera/intrinsics/fov_y_min_degrees",
        json!(120.),
    )
    .unwrap();
    edit(
        &mut state,
        "/indoor_camera/intrinsics/fov_y_max_degrees",
        json!(150.),
    )
    .unwrap();
    edit(&mut state, "@lens_bias", json!(0.7)).unwrap();
    let config = state.config().unwrap();
    let parsed = CameraSettings::parse(config.indoor_camera.as_deref().unwrap()).unwrap();
    assert_eq!(parsed.intrinsics.fov_y_min_degrees, 120.);
    assert_eq!(parsed.intrinsics.fov_y_max_degrees, 150.);
    assert_eq!(state.applied, original);
    assert!(state.pending());
    assert!(share::query(&config, &state.view).contains("fov_y_max_degrees"));
    edit(
        &mut state,
        "/indoor_camera/intrinsics/fov_y_min_degrees",
        json!(151.),
    )
    .unwrap();
    assert!(state.config().is_err());
}

#[test]
fn camera_shorthand_is_expanded_and_every_catalog_choice_is_valid() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        // The co-visibility catalog entry needs an actual capture rig.
        num_cameras: 2,
        indoor_camera: Some(r#"{"baseline":0.8}"#.into()),
        indoor_gpu_materials: false,
        indoor_appearance: Some(r#"{"exposure_ev100_offset":1.25}"#.into()),
        ..default()
    };
    let mut state = EditorState::new(&config);
    assert!((value(&state, "@baseline").as_f64().unwrap() - 0.8).abs() < 1e-5);
    for page in Page::ALL {
        state.view.page = page;
        for item in fields::items(&state) {
            if let fields::Item::Field(f) = item {
                if let fields::Kind::Choice(options) = f.kind {
                    if f.path.starts_with('@') {
                        continue;
                    }
                    for (_, option) in options {
                        let mut draft = state.draft.clone();
                        *draft.pointer_mut(&f.path).unwrap() = option;
                        // O-voxel's single-timestep constraint is intentional.
                        if f.path == "/ovoxel_mode" {
                            draft["playback_steps"] = json!(1);
                        }
                        model::validate(&draft).unwrap_or_else(|e| panic!("{}: {e}", f.path));
                    }
                }
            }
        }
    }
    state.view.page = Page::Scene;
    let choices = fields::items(&state)
        .into_iter()
        .find_map(|i| match i {
            fields::Item::Field(fields::Field {
                path,
                kind: fields::Kind::Choice(c),
                ..
            }) if path == "/indoor_layout" => Some(c),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        choices.len(),
        <IndoorLayout as clap::ValueEnum>::value_variants().len()
    );
}
#[test]
fn co_visibility_requires_a_capture_camera_in_live_edits_and_at_startup() {
    let config = BevyZeroverseConfig {
        render_mode: crate::render::RenderMode::CoVisibility,
        num_cameras: 0,
        ..default()
    };
    let error = config.validate_render_config().unwrap_err();
    assert!(error.contains("co-visibility"));
    assert_eq!(
        model::validate(&EditorState::new(&config).draft).unwrap_err(),
        error
    );
}
#[test]
fn drafts_preserve_full_width_seeds_and_reject_invalid_constraints() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    edit(&mut state, "/indoor_seed", json!(u64::MAX)).unwrap();
    assert_eq!(state.config().unwrap().indoor_seed, Some(u64::MAX));
    edit(&mut state, "/num_cameras", json!(4.0)).unwrap();
    assert_eq!(state.config().unwrap().num_cameras, 4);
    edit(&mut state, "@baseline", json!(0.9)).unwrap();
    let camera =
        CameraSettings::parse(state.config().unwrap().indoor_camera.as_deref().unwrap()).unwrap();
    assert!((camera.multiview.unwrap().baseline().unwrap() - 0.9).abs() < 1e-5);
    edit(&mut state, "/indoor_camera/path_length_min", json!(4.)).unwrap();
    edit(&mut state, "/indoor_camera/path_length_max", json!(2.)).unwrap();
    assert!(state.config().is_err());
}
#[test]
fn edits_do_not_generate_and_apply_and_next_have_distinct_seed_semantics() {
    let mut app = App::new();
    app.insert_resource(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(46839170),
        ..default()
    })
    .add_message::<RegenerateSceneEvent>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    state.active_seed = Some(46839170);
    for density in [0.2, 0.4, 0.8] {
        edit(&mut state, "/indoor_density", json!(density)).unwrap();
    }
    assert!(state.pending());
    assert!(app
        .world()
        .resource::<Messages<RegenerateSceneEvent>>()
        .is_empty());
    apply(app.world_mut(), &mut state, false).unwrap();
    assert_eq!(state.config().unwrap().indoor_seed, Some(46839170));
    assert!(!state.pending());
    apply(app.world_mut(), &mut state, true).unwrap();
    assert_eq!(state.config().unwrap().indoor_seed, Some(46839171));
    assert_eq!(
        app.world()
            .resource::<Messages<RegenerateSceneEvent>>()
            .len(),
        2
    );
    edit(&mut state, "/width", json!(-1.)).unwrap();
    assert!(apply(app.world_mut(), &mut state, false).is_err());
    assert_eq!(
        app.world()
            .resource::<Messages<RegenerateSceneEvent>>()
            .len(),
        2
    );
}
#[test]
fn rapid_next_advances_in_flight_requests_and_wraps_without_changing_the_active_label() {
    let mut app = App::new();
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(u64::MAX - 1),
        ..default()
    };
    let mut state = EditorState::new(&config);
    state.active_seed = config.indoor_seed;
    app.insert_resource(config)
        .add_message::<RegenerateSceneEvent>();
    for seed in [u64::MAX, 0, 1] {
        apply(app.world_mut(), &mut state, true).unwrap();
        assert_eq!(state.applied["indoor_seed"], seed);
        assert_eq!(state.active_seed, Some(u64::MAX - 1));
        assert_eq!(
            app.world().resource::<BevyZeroverseConfig>().indoor_seed,
            Some(seed)
        );
    }
    // Apply stays on the requested seed and a typed seed remains explicit.
    apply(app.world_mut(), &mut state, false).unwrap();
    assert_eq!(state.applied["indoor_seed"], 1);
    edit(&mut state, "/indoor_seed", json!(55)).unwrap();
    apply(app.world_mut(), &mut state, false).unwrap();
    apply(app.world_mut(), &mut state, true).unwrap();
    assert_eq!(state.config().unwrap().indoor_seed, Some(56));
}

#[test]
fn seed_only_requests_keep_the_panel_alive_and_identify_the_held_image() {
    let mut app = studio_app(Page::Cameras);
    app.add_message::<RegenerateSceneEvent>()
        .init_resource::<KioskPlayback>();
    let world = app.world_mut();
    world.resource_mut::<EditorState>().view.viewport_only = false;
    let revision = world.resource::<EditorState>().revision;
    world.resource_mut::<Actions>().0.push(Action::Loaded(795));
    for seed in 796..=798 {
        world.resource_mut::<Actions>().0.push(Action::Next);
        update(world);
        let state = world.resource::<EditorState>();
        assert_eq!(state.applied["indoor_seed"], seed);
        assert_eq!(state.revision, revision);
        assert!(state.error.is_none(), "{:?}", state.error);
    }
    let mut clock = world.resource_mut::<KioskPlayback>();
    clock.warming = true;
    clock.studio_seed = Some(795);
    world.resource_mut::<Actions>().0.push(Action::Loaded(798));
    update(world);
    update_status(world);
    let has =
        |world: &mut World, value: &str| world.query::<&Text>().iter(world).any(|t| t.0 == value);
    assert!(has(world, "SHOWING SEED  795"));
    assert!(has(world, "Rendering camera views  ·  Seed 798"));
    world.resource_mut::<KioskPlayback>().warming = false;
    update_status(world);
    assert!(has(world, "ACTIVE SEED  798"));
    assert_eq!(world.resource::<EditorState>().revision, revision);
}

#[test]
fn live_controls_do_not_apply_pending_geometry() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>();
    app.init_resource::<Playback>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    edit(&mut state, "/render_mode", json!("Semantic")).unwrap();
    live_update(app.world_mut(), &mut state, "/render_mode").unwrap();
    assert_eq!(
        app.world().resource::<BevyZeroverseConfig>().render_mode,
        RenderMode::Semantic
    );
    assert_eq!(
        app.world().resource::<BevyZeroverseConfig>().indoor_density,
        0.65
    );
    assert!(state.pending());
}

#[test]
fn depth_visualization_is_live_and_shared_without_changing_defaults() {
    use crate::render::depth::DepthFormat;
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    assert_eq!(
        state.config().unwrap().depth_format,
        DepthFormat::Normalized
    );
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    edit(&mut state, "/depth_format", json!("Turbo")).unwrap();
    live_update(app.world_mut(), &mut state, "/depth_format").unwrap();
    let config = app.world().resource::<BevyZeroverseConfig>();
    assert_eq!(config.depth_format, DepthFormat::Turbo);
    assert_eq!(config.indoor_density, 0.65);
    assert!(state.pending());
    assert!(!share::query(config, &state.view).contains("depth_format="));
    let parsed = super::super::config_with_query(
        BevyZeroverseConfig::default(),
        [("depth_format".into(), "Turbo".into())],
    )
    .unwrap();
    assert_eq!(parsed.depth_format, DepthFormat::Turbo);
    assert!(model::live("/depth_format"));
}
#[test]
fn camera_presets_retain_valid_continuous_policies() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    for p in ["handheld", "explore"] {
        edit(&mut state, "@path_preset", json!(p)).unwrap();
        state.config().unwrap();
        assert_eq!(value(&state, "@path_preset"), json!(p));
    }
    edit(&mut state, "@mixture", json!(true)).unwrap();
    state.config().unwrap();
    edit(&mut state, "@multiview", json!(false)).unwrap();
    assert!(state.draft["indoor_camera"]["overlap_mixture"].is_null());
    state.config().unwrap();
}
#[test]
fn reconstruction_bounds_edit_both_ways_without_changing_the_rig() {
    let mut state = EditorState::new(&BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_camera: Some(r#"{"baseline":0.6,"primary_room":false}"#.into()),
        ..default()
    });
    let scope = "/indoor_camera/reconstruction_scope";
    assert_eq!(value(&state, scope), "primary_room");
    let initial = state.draft.clone();
    edit(&mut state, scope, json!("main_envelope")).unwrap();
    let wider = state.config().unwrap();
    assert_eq!(model::expand(&wider), state.draft);
    assert!(share::query(&wider, &state.view).contains("camera.reconstruction_scope=main_envelope"));
    edit(&mut state, scope, json!("primary_room")).unwrap();
    assert_eq!(state.draft, initial);
    assert!(!state.pending());
    assert!(!share::query(&state.config().unwrap(), &state.view).contains("reconstruction_scope"));
}

#[test]
fn share_query_roundtrips_nested_policies_seed_and_view_state() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(u64::MAX),
        num_cameras: 4,
        camera_grid: false,
        room_schematic: true,
        render_mode: RenderMode::CoVisibility,
        indoor_camera: Some(r#"{"baseline":0.8,"reconstruction_scope":"main_envelope"}"#.into()),
        ..default()
    };
    let view = model::ViewState {
        page: Page::Cameras,
        progress: 0.37,
        ..default()
    };
    let query = share::query(&config, &view);
    let pairs = decode_query(&query);
    assert!(query.contains("depth_format=Normalized"));
    assert!(query.contains("camera.reconstruction_scope=main_envelope"));
    let parsed =
        super::super::config_with_query(super::super::web_viewer_defaults(), pairs).unwrap();
    assert_eq!(model::expand(&config), model::expand(&parsed));
    let restored = model::ViewState::parse(parsed.viewer_state.as_deref().unwrap()).unwrap();
    assert_eq!(restored.page, Page::Cameras);
    assert_eq!(restored.progress, 0.37);
    assert_eq!(parsed.indoor_seed, Some(u64::MAX));
}
#[test]
fn invalid_view_states_fail_closed() {
    for value in [
        r#"{"version":2}"#,
        r#"{"progress":2}"#,
        r#"{"flow_scale":0}"#,
    ] {
        assert!(model::ViewState::parse(value).is_err());
    }
}
#[test]
fn typing_r_does_not_request_a_new_room() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<Time>()
        .init_resource::<Actions>()
        .insert_resource(EditorInputCapture { keyboard: true })
        .add_message::<RegenerateSceneEvent>();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyR);
    app.world_mut()
        .run_system_once(super::super::regenerate_scene_system)
        .unwrap();
    assert!(app.world().resource::<Actions>().0.is_empty());
    assert!(app
        .world()
        .resource::<Messages<RegenerateSceneEvent>>()
        .is_empty());
}

#[test]
fn every_available_control_has_a_defined_value_including_optional_camera_fields() {
    let mut state = EditorState::new(&BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..default()
    });
    edit(&mut state, "@motion", json!(true)).unwrap();
    edit(&mut state, "@handheld", json!(true)).unwrap();
    edit(&mut state, "@mixture", json!(true)).unwrap();
    for page in Page::ALL {
        state.view.page = page;
        for item in fields::items(&state) {
            if let fields::Item::Field(f) = item {
                if !f.path.starts_with('@') {
                    assert!(
                        state.draft.pointer(&f.path).is_some() || !value(&state, &f.path).is_null(),
                        "undefined control {}",
                        f.path
                    );
                }
            }
        }
    }
}

#[test]
fn shared_links_preserve_active_scene_and_pending_edits_separately() {
    let config = BevyZeroverseConfig {
        indoor_seed: Some(46839170),
        ..default()
    };
    let mut state = EditorState::new(&config);
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    edit(&mut state, "/indoor_seed", json!(46839171)).unwrap();
    let (mut active, view) = share::snapshot(&state).unwrap();
    assert_eq!(active.indoor_seed, Some(46839170));
    assert_eq!(active.indoor_density, config.indoor_density);
    active.viewer_state = Some(serde_json::to_string(&view).unwrap());
    let restored = EditorState::new(&active);
    assert!(restored.pending());
    assert_eq!(restored.draft, state.draft);
    assert_eq!(restored.applied, state.applied);
    assert!(restored.error.is_none());
}
#[test]
fn startup_only_changes_cannot_silently_misconfigure_the_running_viewer() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>()
        .add_message::<RegenerateSceneEvent>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    edit(&mut state, "/headless", json!(true)).unwrap();
    assert!(apply(app.world_mut(), &mut state, false)
        .unwrap_err()
        .contains("startup option"));
    assert!(app
        .world()
        .resource::<Messages<RegenerateSceneEvent>>()
        .is_empty());
}

#[test]
fn editor_pose_restores_when_grid_startup_creates_the_editor_camera_later() {
    let saved = model::ViewState {
        camera: Some(model::CameraPose {
            focus: [1., 2., 3.],
            yaw: 0.8,
            pitch: 0.2,
            radius: 4.,
            fov: 1.1,
        }),
        ..default()
    };
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_seed: Some(46839170),
        num_cameras: 4,
        camera_grid: true,
        viewer_state: Some(serde_json::to_string(&saved).unwrap()),
        ..default()
    };
    let mut state = EditorState::new(&config);
    state.active_seed = config.indoor_seed;
    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .insert_resource(config)
        .insert_resource(state)
        .init_resource::<Playback>()
        .add_systems(Last, share::synchronize);
    app.update();
    let entity = app
        .world_mut()
        .spawn((
            EditorCameraMarker::default(),
            PanOrbitCamera::default(),
            Transform::default(),
            Projection::default(),
        ))
        .id();
    app.update();
    assert_eq!(
        {
            let t = app.world().get::<Transform>(entity).unwrap();
            t.translation
                + t.forward().as_vec3()
                    * app
                        .world()
                        .get::<PanOrbitCamera>(entity)
                        .unwrap()
                        .last_anchor_depth()
                        .abs() as f32
        },
        Vec3::new(1., 2., 3.)
    );
    let Projection::Perspective(p) = app.world().get::<Projection>(entity).unwrap() else {
        panic!("perspective lens")
    };
    assert!((p.fov - 1.1).abs() < 1e-6);
}

#[test]
fn small_editor_viewports_stay_inside_the_window() {
    for (width, height) in [(1, 1), (300, 60), (380, 96), (1360, 900)] {
        let window = Window {
            resolution: bevy::window::WindowResolution::new(width, height),
            ..default()
        };
        for left in [0., 380.] {
            let v = shell::Insets {
                left,
                top: 54.,
                bottom: 42.,
            }
            .viewport(&window);
            assert!(v.physical_size.min_element() >= 1);
            assert!(v.physical_position.x + v.physical_size.x <= window.physical_width());
            assert!(v.physical_position.y + v.physical_size.y <= window.physical_height());
        }
    }
}

#[test]
fn viewport_selection_is_live_exclusive_and_shared() {
    let mut app = App::new();
    app.init_resource::<BevyZeroverseConfig>();
    let mut state = EditorState::new(app.world().resource::<BevyZeroverseConfig>());
    edit(&mut state, "/indoor_density", json!(0.9)).unwrap();
    for mode in ["schematic", "grid", "editor"] {
        edit(&mut state, "@viewport", json!(mode)).unwrap();
        live_update(app.world_mut(), &mut state, "@viewport").unwrap();
        let config = app.world().resource::<BevyZeroverseConfig>();
        assert_eq!(config.room_schematic, mode == "schematic");
        assert_eq!(config.camera_grid, mode == "grid");
        assert_eq!(config.indoor_density, 0.65);
        assert_eq!(value(&state, "@viewport"), json!(mode));
        assert!(state.pending());
    }
}

#[test]
fn first_pointer_frame_over_controls_cannot_start_orbit() {
    let state = EditorState::new(&BevyZeroverseConfig::default());
    let mut window = Window {
        focused: true,
        ..default()
    };
    let capture = EditorInputCapture::default();
    window.set_cursor_position(Some(Vec2::new(20., 200.)));
    assert!(!shell::orbit_enabled(&state, &window, &capture));
    window.set_cursor_position(Some(Vec2::new(600., 200.)));
    assert!(shell::orbit_enabled(&state, &window, &capture));
    assert!(!shell::orbit_enabled(
        &state,
        &window,
        &EditorInputCapture { keyboard: true }
    ));
}

#[test]
fn human_motion_walking_distance_survives_studio_sharing() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    edit(&mut state, "@motion", json!(true)).unwrap();
    edit(&mut state, "/human_motion/engine", json!("procedural")).unwrap();
    edit(&mut state, "/human_motion/frames", json!(480)).unwrap();
    edit(&mut state, "/human_motion/travel_distance_m/0", json!(12.)).unwrap();
    edit(&mut state, "/human_motion/travel_distance_m/1", json!(18.)).unwrap();
    let config = state.config().unwrap();
    let query = share::query(&config, &model::ViewState::default());
    assert!(query.contains("human_motion.travel_distance_m"));
    let parsed =
        super::super::config_with_query(super::super::web_viewer_defaults(), decode_query(&query))
            .unwrap();
    let policy =
        crate::human_motion::HumanMotionConfig::parse(parsed.human_motion.as_deref().unwrap())
            .unwrap();
    assert_eq!(
        policy.engine,
        crate::human_motion::HumanMotionEngine::Procedural
    );
    assert!(query.contains("human_motion.engine=procedural"));
    assert_eq!(policy.travel_distance_m, [12., 18.]);
    assert_eq!(policy.frames, 480);
}

#[test]
fn room_motion_controls_roundtrip_without_enabling_human_models() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    edit(&mut state, "@indoor_motion", json!(true)).unwrap();
    edit(&mut state, "/indoor_motion/chair_fraction", json!(0.8)).unwrap();
    edit(
        &mut state,
        "/indoor_motion/supported_person_fraction",
        json!(0.43),
    )
    .unwrap();
    edit(&mut state, "/indoor_motion/fan_fraction", json!(1.0)).unwrap();
    edit(
        &mut state,
        "/indoor_motion/projection_screen_fraction",
        json!(0.84),
    )
    .unwrap();
    edit(
        &mut state,
        "/indoor_motion/teaching_board_fraction",
        json!(0.52),
    )
    .unwrap();
    edit(
        &mut state,
        "/indoor_motion/operation_return_fraction",
        json!(0.81),
    )
    .unwrap();
    edit(
        &mut state,
        "/indoor_motion/covering_return_fraction",
        json!(0.6),
    )
    .unwrap();
    edit(
        &mut state,
        "/indoor_motion/reposition_return_fraction",
        json!(0.7),
    )
    .unwrap();
    edit(&mut state, "/indoor_motion/desk_fan_fraction", json!(0.45)).unwrap();
    edit(
        &mut state,
        "/indoor_motion/window_sash_fraction",
        json!(0.63),
    )
    .unwrap();
    edit(&mut state, "/indoor_motion/appliance_fraction", json!(0.9)).unwrap();
    edit(&mut state, "/indoor_motion/prop_fraction", json!(1.0)).unwrap();
    edit(&mut state, "/indoor_motion/cart_fraction", json!(1.0)).unwrap();
    edit(&mut state, "/indoor_motion/max_mechanisms", json!(128)).unwrap();
    edit(&mut state, "/indoor_motion/prop_travel_m", json!(0.45)).unwrap();
    edit(
        &mut state,
        "/indoor_motion/prop_rotation_degrees",
        json!(95.),
    )
    .unwrap();
    edit(&mut state, "/indoor_motion/cart_travel_m", json!(1.2)).unwrap();
    edit(&mut state, "/indoor_motion/fan_turns/0", json!(2.0)).unwrap();
    edit(&mut state, "/indoor_motion/fan_turns/1", json!(8.0)).unwrap();
    edit(
        &mut state,
        "/indoor_motion/washer_spin_fraction",
        json!(0.72),
    )
    .unwrap();
    edit(&mut state, "/indoor_motion/washer_spin_turns/1", json!(9.0)).unwrap();
    let config = state.config().unwrap();
    assert!(config.human_motion.is_none());
    assert_eq!(
        crate::scene::procedural_indoor::motion::IndoorMotionConfig::parse(
            config.indoor_motion.as_deref().unwrap()
        )
        .unwrap()
        .chair_fraction,
        0.8
    );
    let policy = crate::scene::procedural_indoor::motion::IndoorMotionConfig::parse(
        config.indoor_motion.as_deref().unwrap(),
    )
    .unwrap();
    assert_eq!(policy.supported_person_fraction, 0.43);
    assert_eq!(policy.fan_fraction, 1.);
    assert_eq!(policy.desk_fan_fraction, 0.45);
    assert_eq!(policy.projection_screen_fraction, 0.84);
    assert_eq!(policy.teaching_board_fraction, 0.52);
    assert_eq!(policy.window_sash_fraction, 0.63);
    assert_eq!(policy.operation_return_fraction, 0.81);
    assert_eq!(policy.covering_return_fraction, 0.6);
    assert_eq!(policy.reposition_return_fraction, 0.7);
    assert_eq!(policy.appliance_fraction, 0.9);
    assert_eq!(policy.prop_fraction, 1.);
    assert_eq!(policy.cart_fraction, 1.);
    assert_eq!(policy.max_mechanisms, 128);
    assert_eq!(policy.prop_travel_m, 0.45);
    assert_eq!(policy.prop_rotation_degrees, 95.);
    assert_eq!(policy.cart_travel_m, 1.2);
    assert_eq!(policy.fan_turns, [2., 8.]);
    assert_eq!(policy.washer_spin_fraction, 0.72);
    assert_eq!(policy.washer_spin_turns, [2.5, 9.]);
    edit(&mut state, "@indoor_motion", json!(false)).unwrap();
    assert!(state.config().unwrap().indoor_motion.is_none());
}

#[test]
fn fisheye_controls_preserve_disabled_parameters_and_share_without_regeneration() {
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_camera: Some(r#"{"lenses":{"probability":0.7,"fov_degrees":[150,200]}}"#.into()),
        ..default()
    };
    let mut state = EditorState::new(&config);
    let applied = state.applied.clone();
    assert!(!edit(&mut state, "@fisheye_probability", json!(0.)).unwrap());
    assert_eq!(
        state.draft["indoor_camera"]["lenses"]["fov_degrees"],
        json!([150., 200.])
    );
    assert_eq!(state.applied, applied);
    let config = state.config().unwrap();
    let query = share::query(&config, &state.view);
    let parsed =
        super::super::config_with_query(BevyZeroverseConfig::default(), decode_query(&query))
            .unwrap();
    let lens = CameraSettings::parse(parsed.indoor_camera.as_deref().unwrap())
        .unwrap()
        .lenses
        .unwrap();
    assert_eq!(lens.probability, 0.);
    assert_eq!(lens.fov_degrees, [150., 200.]);
    assert!(!edit(&mut state, "@fisheye_probability", json!(0.8)).unwrap());
    assert_eq!(
        state.draft["indoor_camera"]["lenses"]["fov_degrees"],
        json!([150., 200.])
    );
}

#[test]
fn browser_urls_omit_defaults_and_roundtrip_optional_programs_losslessly() {
    let browser = super::super::web_viewer_defaults();
    let view = model::ViewState::default();
    assert_eq!(share::query(&browser, &view), "");
    let mut seeded = browser.clone();
    seeded.indoor_seed = Some(64989645);
    assert_eq!(share::query(&seeded, &view), "indoor_seed=64989645");
    for camera in [
        "{}", // Explicit pinhole must override the Studio preset.
        r#"{"lenses":{}}"#,
        r#"{"lenses":{"probability":0}}"#,
        r#"{"lenses":{"fov_bias":0.6,"fov_spread":0.4}}"#,
        r#"{"handheld":{},"lenses":{},"motion_fraction":0.25}"#,
        r#"{"intrinsics":{"ultra_wide_probability":0.7},"baseline":0.8}"#,
    ] {
        let config = BevyZeroverseConfig {
            indoor_camera: Some(camera.into()),
            indoor_motion: Some("{}".into()),
            human_motion: Some("{}".into()),
            ..seeded.clone()
        };
        let query = share::query(&config, &view);
        assert!(!query.contains("circular_probability"));
        assert!(!query.contains("depth_format"));
        let parsed =
            super::super::config_with_query(browser.clone(), decode_query(&query)).unwrap();
        assert_eq!(
            model::expand(&config),
            model::expand(&parsed),
            "{camera}: {query}"
        );
    }
    let query = share::query(&BevyZeroverseConfig::default(), &view);
    let parsed = super::super::config_with_query(browser, decode_query(&query)).unwrap();
    assert_eq!(
        model::expand(&BevyZeroverseConfig::default()),
        model::expand(&parsed)
    );
}

#[test]
fn pending_url_is_a_nested_delta_and_preserves_active_policy() {
    let mut state = EditorState::new(&BevyZeroverseConfig {
        indoor_seed: Some(64989645),
        indoor_camera: Some(r#"{"baseline":0.8,"intrinsics":{"ultra_wide_probability":0.7},"lenses":{"probability":0.25,"fov_degrees":[160,210]}}"#.into()),
        ..super::super::web_viewer_defaults()
    });
    edit(&mut state, "/indoor_camera/lenses/fov_bias", json!(0.6)).unwrap();
    edit(&mut state, "@lens_spread", json!(0.4)).unwrap();
    let (config, view) = share::snapshot(&state).unwrap();
    let pending = view.pending.as_ref().unwrap();
    assert!(pending["indoor_camera"]["lenses"]
        .get("probability")
        .is_none());
    assert!(pending["indoor_camera"].get("multiview").is_none());
    assert!(pending["indoor_camera"]["intrinsics"]["ultra_wide_probability"].is_null());
    let query = share::query(&config, &view);
    let parsed =
        super::super::config_with_query(super::super::web_viewer_defaults(), decode_query(&query))
            .unwrap();
    let restored = EditorState::new(&parsed);
    assert!(restored.error.is_none(), "{:?}", restored.error);
    assert_eq!(restored.applied, state.applied);
    assert_eq!(
        model::expand(&restored.config().unwrap()),
        model::expand(&state.config().unwrap())
    );
    assert!(restored.pending());
}

#[test]
fn fisheye_shape_edit_while_disabled_keeps_it_disabled_and_does_not_rebuild() {
    let mut state = EditorState::new(&BevyZeroverseConfig::default());
    state.view.page = Page::Cameras;
    let before = fields::items(&state)
        .into_iter()
        .filter_map(|item| match item {
            fields::Item::Field(f) => Some(f.path),
            _ => None,
        })
        .collect::<Vec<_>>();
    let applied = state.applied.clone();
    assert!(!edit(&mut state, "/indoor_camera/lenses/fov_bias", json!(-0.6)).unwrap());
    assert!(!edit(&mut state, "/indoor_camera/lenses/fov_spread", json!(0.3)).unwrap());
    let policy =
        CameraSettings::parse(state.config().unwrap().indoor_camera.as_deref().unwrap()).unwrap();
    assert_eq!(policy.lenses.as_ref().unwrap().probability, 0.);
    for probability in [0., 0.01, 0.25, 0.5, 1., 0.] {
        assert!(!edit(&mut state, "@fisheye_probability", json!(probability)).unwrap());
        assert_eq!(state.applied, applied);
        let after = fields::items(&state)
            .into_iter()
            .filter_map(|item| match item {
                fields::Item::Field(f) => Some(f.path),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            before, after,
            "probability edits must not add/remove controls"
        );
    }
    assert_eq!(
        state.draft["indoor_camera"]["lenses"]["fov_bias"],
        json!(-0.6)
    );
}

#[test]
fn dragging_fisheye_feathers_slider_retains_entity_focus_and_scroll() {
    exercise_slider_drag(Page::Cameras, "@fisheye_probability");
}
#[test]
fn dragging_clutter_feathers_slider_retains_entity_focus_and_scroll() {
    exercise_slider_drag(Page::Scene, "/indoor_clutter/probability");
}
pub(super) fn studio_app(page: Page) -> App {
    use bevy::{
        asset::AssetPlugin, image::ImagePlugin, scene::ScenePlugin, shader::Shader,
        text::TextPlugin,
    };
    // Build the actual native/web widgets, without a window or render device.
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        ScenePlugin,
        ImagePlugin::default(),
        TextPlugin,
    ))
    .init_asset::<Shader>()
    .add_plugins(FeathersPlugins)
    .insert_resource(studio_theme())
    .init_resource::<Actions>()
    .init_resource::<EditorInputCapture>()
    .init_resource::<InputFocus>()
    .init_resource::<ButtonInput<KeyCode>>();
    let config = BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..super::super::web_viewer_defaults()
    };
    let mut state = EditorState::new(&config);
    state.view.page = page;
    app.insert_resource(config).insert_resource(state);
    update(app.world_mut());
    app.world_mut().flush();
    app
}
fn exercise_slider_drag(page: Page, path: &str) {
    use bevy::ui_widgets::{ScrollArea, SliderValue, ValueChange};
    let mut app = studio_app(page);
    let group = navigation::groups(app.world().resource::<EditorState>())
        .into_iter()
        .find(|g| {
            g.items
                .iter()
                .any(|item| matches!(item, fields::Item::Field(f) if f.path == path))
        })
        .unwrap()
        .section
        .id;
    app.world_mut()
        .resource_mut::<Actions>()
        .0
        .push(Action::Section(group.into()));
    update(app.world_mut());
    let world = app.world_mut();
    let slider = world
        .query::<(Entity, &widgets::Binding)>()
        .iter(world)
        .find(|(_, b)| b.0.path == path)
        .unwrap()
        .0;
    let scroll = world
        .query_filtered::<Entity, With<ScrollArea>>()
        .single(world)
        .unwrap();
    world.get_mut::<ScrollPosition>(scroll).unwrap().0.y = 700.;
    world
        .resource_mut::<InputFocus>()
        .set(slider, bevy::input_focus::FocusCause::Navigated);
    let revision = world.resource::<EditorState>().revision;
    let applied = world.resource::<EditorState>().applied.clone();
    for value in [0.0f32, 0.01, 0.27, 0.5, 1., 0.] {
        world.trigger(ValueChange {
            source: slider,
            value,
            is_final: false,
        });
        world.flush();
        update(world);
        assert_eq!(world.get::<SliderValue>(slider).unwrap().0, value);
        assert_eq!(world.resource::<InputFocus>().get(), Some(slider));
        assert_eq!(world.get::<ScrollPosition>(scroll).unwrap().0.y, 700.);
        assert_eq!(world.resource::<EditorState>().revision, revision);
        assert_eq!(world.resource::<EditorState>().applied, applied);
    }
    // Intentional same-page structural edits retain the viewport position too.
    world
        .resource_mut::<Actions>()
        .0
        .push(Action::Section("ADVANCED RIG".into()));
    update(world);
    let new_scroll = world
        .query_filtered::<&ScrollPosition, With<ScrollArea>>()
        .single(world)
        .unwrap();
    assert_eq!(new_scroll.0.y, 700.);
    world
        .resource_mut::<Actions>()
        .0
        .push(Action::Page(Page::Appearance));
    update(world);
    assert_eq!(
        world
            .query_filtered::<&ScrollPosition, With<ScrollArea>>()
            .single(world)
            .unwrap()
            .0
            .y,
        0.
    );
}

#[test]
fn clutter_controls_cover_the_typed_distribution_without_applying_drafts() {
    use crate::scene::procedural_indoor::items::distribution::ClutterSettings;
    let mut state = EditorState::new(&BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..default()
    });
    state.view.page = Page::Scene;
    let paths: std::collections::BTreeSet<_> = fields::items(&state)
        .into_iter()
        .filter_map(|i| {
            if let fields::Item::Field(f) = i {
                Some(f.path)
            } else {
                None
            }
        })
        .collect();
    for name in json!(ClutterSettings::default())
        .as_object()
        .unwrap()
        .keys()
    {
        assert!(paths.contains(&format!("/indoor_clutter/{name}")), "{name}");
    }
    let applied = state.applied.clone();
    for probability in [0., 0.2, 0.8, 1.] {
        assert!(!edit(
            &mut state,
            "/indoor_clutter/probability",
            json!(probability)
        )
        .unwrap());
        assert_eq!(state.applied, applied);
        let p = ClutterSettings::parse(state.config().unwrap().indoor_clutter.as_deref().unwrap())
            .unwrap();
        assert_eq!(p.probability, probability as f32);
    }
    for page in Page::ALL {
        state.view.page = page;
        let mut seen = std::collections::BTreeSet::new();
        for item in fields::items(&state) {
            if let fields::Item::Field(f) = item {
                assert!(
                    seen.insert(f.path.clone()),
                    "duplicate {page:?}: {}",
                    f.path
                );
            }
        }
    }
}

#[test]
fn augmentation_controls_preview_apply_and_share_the_same_sampler() {
    let base = super::super::web_viewer_defaults();
    let mut app = studio_app(Page::Appearance);
    let world = app.world_mut();
    let mut state = world.remove_resource::<EditorState>().unwrap();
    let sensor = "/indoor_appearance/sensor";
    for effect in crate::render::sensor::SensorEffect::ALL {
        let key = effect.key();
        for field in ["probability", "strength/bias", "strength/spread"] {
            let path = format!("{sensor}/sampling/{key}/{field}");
            assert!(fields::items(&state)
                .iter()
                .any(|item| matches!(item, fields::Item::Field(f) if f.path == path)));
        }
    }
    world.init_resource::<Messages<RegenerateSceneEvent>>();
    for id in ["appearance.sensor", "appearance.focus", "appearance.blur"] {
        assert!(navigation::open(&mut state, id));
    }
    let count = world.entities().len();
    let initial = state.applied.clone();
    for (path, v) in [
        ("probability", 0.5),
        ("depth_of_field/probability", 0.4),
        ("sampling/blur/probability", 0.5),
        ("sampling/blur/strength/bias", 0.75),
        ("sampling/blur/strength/spread", 0.),
        ("depth_of_field/focus_curve/spread", 0.),
        ("depth_of_field/aperture_curve/bias", -0.75),
    ] {
        assert!(
            !edit(&mut state, &format!("{sensor}/{path}"), json!(v)).unwrap(),
            "numeric drag rebuilt panel"
        );
    }
    distribution_preview::synchronize(world, &state);
    let summaries: Vec<_> = world
        .query::<&Text>()
        .iter(world)
        .map(|t| t.0.clone())
        .collect();
    assert!(summaries.iter().any(|t| t.contains("50.0% clean")
        && t.contains("15.0% frame blur")
        && t.contains("20.0% depth of field")
        && t.contains("15.0% other effects")));
    assert!(summaries.iter().any(|t| t.contains("Room pinhole focus")));
    assert!(summaries.iter().any(|t| t.contains("Selected blur radius")));
    assert_eq!(world.entities().len(), count);
    assert_eq!(initial, state.applied);
    assert!(edit(&mut state, "@custom_sensor_size", json!(true)).unwrap());
    let range = format!("{sensor}/depth_of_field/sensor_short_edge_mm/0");
    assert!(fields::items(&state)
        .iter()
        .any(|item| matches!(item, fields::Item::Field(f) if f.path == range)));
    edit(&mut state, &range, json!(12.)).unwrap();
    apply(world, &mut state, false).unwrap();
    let config = world.resource::<BevyZeroverseConfig>();
    let policy = config
        .effective_indoor_appearance()
        .unwrap()
        .unwrap()
        .sensor;
    assert_eq!(policy.depth_of_field.sensor_short_edge_mm, Some([12., 24.]));
    assert_eq!(policy.sampling.blur.strength.spread, 0.);
    let url = super::super::query::encode(config, &state.view);
    assert!(url.contains("appearance.sensor.sampling.blur.strength.bias=0.75"));
    assert!(!url.contains("sampling.smudge") && !url.contains("%7B"));
    let restored = super::super::query::parse(base, decode_query(&url)).unwrap();
    assert_eq!(
        restored
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor,
        policy
    );
    assert!(edit(&mut state, "@custom_sensor_size", json!(false)).unwrap());
    assert_eq!(
        state
            .config()
            .unwrap()
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor
            .depth_of_field
            .sensor_short_edge_mm,
        None
    );
}

#[test]
fn studio_group_navigation_shares_compactly_without_pending_generation() {
    let mut state = EditorState::new(&BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        ..super::super::web_viewer_defaults()
    });
    state.view.page = Page::Cameras;
    navigation::toggle(&mut state, "cameras.rig");
    navigation::open(&mut state, "cameras.fisheye");
    let (config, view) = share::snapshot(&state).unwrap();
    let query = share::query(&config, &view);
    assert!(!query.contains("pending"));
    let parsed =
        super::super::config_with_query(super::super::web_viewer_defaults(), decode_query(&query))
            .unwrap();
    let restored = EditorState::new(&parsed);
    assert_eq!(restored.view.expanded, state.view.expanded);
    assert_eq!(restored.view.closed_sections, state.view.closed_sections);
    assert_eq!(restored.applied, state.applied);
    assert!(!restored.pending());
}

#[test]
fn f1_presents_and_restores_every_viewport_without_rebuilding_controls() {
    for mode in ["editor", "grid", "schematic"] {
        let mut app = studio_app(Page::Cameras);
        let world = app.world_mut();
        world
            .resource_mut::<Actions>()
            .0
            .push(Action::Set("@viewport".into(), json!(mode)));
        update(world);
        world.flush();
        let root = world
            .query::<(Entity, &Name)>()
            .iter(world)
            .find(|(_, n)| n.as_str() == "zeroverse_editor")
            .unwrap()
            .0;
        let revision = world.resource::<EditorState>().revision;
        let field = world.spawn_empty().id();
        world
            .resource_mut::<InputFocus>()
            .set(field, bevy::input_focus::FocusCause::Navigated);
        let window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720)
                .with_scale_factor_override(2.),
            ..default()
        };
        for hidden in [true, false] {
            let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
            keys.reset(KeyCode::F1);
            keys.press(KeyCode::F1);
            world.run_system_once(presentation_shortcut).unwrap();
            update(world);
            let state = world.resource::<EditorState>();
            assert_eq!(state.view.viewport_only, hidden);
            assert_eq!(value(state, "@viewport"), json!(mode));
            assert_eq!(state.revision, revision);
            assert_eq!(
                world.get::<Visibility>(root),
                Some(if hidden {
                    &Visibility::Hidden
                } else {
                    &Visibility::Inherited
                })
            );
            assert!(world.resource::<InputFocus>().get().is_none());
            let viewport = shell::Insets::for_view(&state.view, &window).viewport(&window);
            if hidden {
                assert_eq!(viewport.physical_position, UVec2::ZERO);
                assert_eq!(viewport.physical_size, UVec2::new(1280, 720));
                let (config, view) = share::snapshot(state).unwrap();
                assert!(share::query(&config, &view).contains("view.viewport_only=true"));
            } else {
                assert!(viewport.physical_position.min_element() > 0);
            }
        }
    }
}

#[test]
fn display_controls_are_live_and_do_not_require_regeneration() {
    let mut app = App::new();
    let config = super::super::web_viewer_defaults();
    app.insert_resource(config.clone());
    let mut state = EditorState::new(&config);
    state.view.page = Page::View;
    for (path, value) in [
        ("/hdr", json!(true)),
        ("/tonemapping", json!("agx")),
        ("/preview_aa", json!("msaa-4")),
        ("/fullscreen", json!(true)),
    ] {
        assert!(fields::items(&state)
            .iter()
            .any(|i| matches!(i,fields::Item::Field(f) if f.path==path)));
        edit(&mut state, path, value).unwrap();
        live_update(app.world_mut(), &mut state, path).unwrap();
    }
    assert!(!state.pending());
    let active = app.world().resource::<BevyZeroverseConfig>();
    assert!(active.hdr && active.fullscreen);
    assert_eq!(
        active.preview_aa,
        crate::render::anti_alias::PreviewAa::Msaa4
    );
    let query = share::query(active, &state.view);
    assert!(query.contains("preview_aa=msaa-4"));
    let restored =
        super::super::config_with_query(super::super::web_viewer_defaults(), decode_query(&query))
            .unwrap();
    assert_eq!(restored.preview_aa, active.preview_aa);
    assert_eq!(
        active.tonemapping,
        crate::render::color::RgbTonemapping::AgX
    );
    for (mode, schematic) in [("Depth", false), ("Color", true)] {
        state.draft["render_mode"] = json!(mode);
        state.draft["room_schematic"] = json!(schematic);
        let items = fields::items(&state);
        assert!(items
            .iter()
            .any(|i| matches!(i,fields::Item::Field(f) if f.path=="/fullscreen")));
        assert!(!items.iter().any(
            |i| matches!(i,fields::Item::Field(f) if ["/hdr","/tonemapping","/preview_aa"].contains(&f.path.as_str()))
        ));
    }
}

#[cfg(all(feature = "solari", not(target_arch = "wasm32")))]
#[test]
fn preview_lighting_is_live_and_device_aware() {
    use crate::render::lighting::{PreviewLighting, SolariPreviewStatus};
    let mut app = App::new();
    let config = super::super::web_viewer_defaults();
    let mut state = EditorState::new(&config);
    state.view.page = Page::View;
    app.insert_resource(config);
    assert!(fields::items(&state)
        .iter()
        .any(|i| matches!(i, fields::Item::Field(f) if f.path == "/preview_lighting")));
    edit(&mut state, "/preview_lighting", json!("solari")).unwrap();
    assert!(live_update(app.world_mut(), &mut state, "/preview_lighting").is_err());
    assert!(!state.pending());
    app.insert_resource(SolariPreviewStatus {
        supported: true,
        ..default()
    });
    for lighting in [
        PreviewLighting::Solari,
        PreviewLighting::SolariRestir,
        PreviewLighting::Raster,
    ] {
        edit(&mut state, "/preview_lighting", json!(lighting)).unwrap();
        live_update(app.world_mut(), &mut state, "/preview_lighting").unwrap();
        assert_eq!(
            app.world()
                .resource::<BevyZeroverseConfig>()
                .preview_lighting,
            lighting
        );
        assert!(!state.pending());
    }
}

#[test]
fn preview_aa_defaults_and_explicit_launch_settings_roundtrip() {
    use crate::render::anti_alias::PreviewAa;
    use bevy_args::{Parser, ValueEnum};
    let default = super::super::web_viewer_defaults();
    assert_eq!(default.preview_aa, PreviewAa::Auto);
    assert!(!share::query(&default, &model::ViewState::default()).contains("preview_aa"));
    let mut legacy = serde_json::to_value(&default).unwrap();
    legacy.as_object_mut().unwrap().remove("preview_aa");
    assert_eq!(
        serde_json::from_value::<BevyZeroverseConfig>(legacy)
            .unwrap()
            .preview_aa,
        PreviewAa::Auto
    );
    for &mode in PreviewAa::value_variants() {
        let token = serde_json::to_value(mode).unwrap();
        let cli = BevyZeroverseConfig::try_parse_from([
            "bevy_zeroverse",
            "--kiosk",
            "--preview-aa",
            token.as_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(cli.preview_aa, mode);
        let parsed = super::super::config_with_query(
            default.clone(),
            [("preview_aa".into(), token.as_str().unwrap().into())],
        )
        .unwrap();
        assert_eq!(parsed.preview_aa, mode);
        assert_eq!(parsed.ssaa_factor, default.ssaa_factor);
    }
}

#[test]
fn preview_aa_status_shows_each_grid_lens_and_its_actual_supersampling() {
    use crate::{
        camera::{lens::LensCamera, ZeroverseCamera},
        render::{anti_alias, ssaa::SsaaCamera},
        scene::SceneLoadedEvent,
    };
    let mut app = App::new();
    app.insert_resource(BevyZeroverseConfig {
        kiosk: true,
        camera_grid: true,
        preview_aa: anti_alias::PreviewAa::TaaFxaa,
        ..default()
    })
    .init_resource::<RenderMode>()
    .add_message::<SceneLoadedEvent>()
    .add_systems(Last, widgets::show_active_aa);
    anti_alias::install(&mut app);
    let label = app
        .world_mut()
        .spawn((Text::default(), widgets::ActiveAaLabel))
        .id();
    app.world_mut().spawn((
        Camera3d::default(),
        ZeroverseCamera::default(),
        Msaa::Off,
        LensCamera::test_camera(),
    ));
    app.world_mut().spawn((
        Camera3d::default(),
        ZeroverseCamera::default(),
        Msaa::Off,
        SsaaCamera::new(default(), default(), UVec2::splat(128), 2),
    ));
    app.update();
    assert_eq!(
        app.world().get::<Text>(label).unwrap().0,
        "Active · SMAA Ultra + lens resolve / TAA + FXAA + 2× SSAA"
    );
}

#[test]
fn dynamic_studio_uses_metric_time_and_keeps_an_explicit_preview_speed() {
    let mut state = EditorState::new(&super::super::web_viewer_defaults());
    edit(&mut state, "/dynamic_scene", json!(true)).unwrap();
    assert_eq!(
        state.config().unwrap().playback_mode,
        PlaybackMode::PingPong
    );
    assert_eq!(state.config().unwrap().playback_speed, 0.125);
    edit(&mut state, "/indoor_camera/duration_seconds", json!(4.)).unwrap();
    let config = state.config().unwrap();
    assert_eq!(config.playback_speed, 0.25);
    assert_eq!(config.effective_human_motion().unwrap().unwrap().frames, 80);
    edit(&mut state, "/human_motion/frames", json!(120)).unwrap();
    let motion = state
        .config()
        .unwrap()
        .effective_human_motion()
        .unwrap()
        .unwrap();
    assert!(!motion.fit_room_duration);
    assert_eq!(motion.frames, 120);
    edit(&mut state, "/playback_speed", json!(0.4)).unwrap();
    edit(&mut state, "/indoor_camera/duration_seconds", json!(6.)).unwrap();
    assert_eq!(state.config().unwrap().playback_speed, 0.4);
}

#[test]
fn toggling_kiosk_dynamics_updates_only_the_preset_timeline_speed() {
    let config = super::super::query::parse(
        super::super::web_viewer_defaults(),
        [("kiosk".into(), "".into())],
    )
    .unwrap();
    let mut state = EditorState::new(&config);
    edit(&mut state, "/dynamic_scene", json!(false)).unwrap();
    assert_eq!(state.applied["playback_speed"], json!(0.125));
    assert_eq!(state.config().unwrap().playback_speed, 1. / 30.);
    edit(&mut state, "/dynamic_scene", json!(true)).unwrap();
    assert_eq!(state.config().unwrap().playback_speed, 0.125);
    edit(&mut state, "/playback_speed", json!(0.4)).unwrap();
    edit(&mut state, "/dynamic_scene", json!(false)).unwrap();
    assert_eq!(state.config().unwrap().playback_speed, 0.4);
}

#[test]
fn dynamic_scene_preset_applies_on_regeneration_and_preserves_camera_and_material_controls() {
    let config = super::super::web_viewer_defaults();
    let mut state = EditorState::new(&config);
    let camera = state.draft["indoor_camera"].clone();
    edit(&mut state, "/indoor_appearance/material_detail", json!(0.7)).unwrap();
    assert!(edit(&mut state, "/dynamic_scene", json!(true)).unwrap());
    assert!(state.pending());
    assert_eq!(state.applied["dynamic_scene"], false);
    assert_eq!(state.draft["human_motion"]["engine"], "procedural");
    assert!(
        state.draft["indoor_motion"]["light_change_fraction"]
            .as_f64()
            .unwrap()
            > 0.
    );
    assert_eq!(
        state.draft["indoor_appearance"]["sensor"]["probability"],
        0.25
    );
    let share_path = "/indoor_appearance/sensor/depth_of_field/probability";
    assert_eq!(state.draft.pointer(share_path), Some(&json!(0.20_f32)));
    edit(&mut state, share_path, json!(0.)).unwrap();
    edit(&mut state, "@motion", json!(false)).unwrap();
    edit(&mut state, "@indoor_motion", json!(false)).unwrap();
    let partial = state.config().unwrap();
    assert!(partial.dynamic_scene && partial.effective_human_motion().unwrap().is_none());
    assert!(partial.effective_indoor_motion().unwrap().is_none());
    let share = super::super::query::encode(&partial, &state.view);
    assert!(share.contains("human_motion=false") && share.contains("object_motion=false"));
    let restored = super::super::query::parse(config, decode_query(&share)).unwrap();
    assert!(restored.effective_human_motion().unwrap().is_none());
    assert!(restored.effective_indoor_motion().unwrap().is_none());
    assert_eq!(
        restored
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor
            .depth_of_field
            .probability,
        0.
    );
    edit(&mut state, "@motion", json!(true)).unwrap();
    assert_eq!(state.draft["human_motion"]["engine"], "procedural");
    edit(&mut state, "/dynamic_scene", json!(false)).unwrap();
    assert!(state
        .config()
        .unwrap()
        .effective_human_motion()
        .unwrap()
        .is_none());
    assert!(state
        .config()
        .unwrap()
        .effective_indoor_motion()
        .unwrap()
        .is_none());
    assert_eq!(
        state.draft["indoor_appearance"]["sensor"]["probability"],
        0.
    );
    assert!(
        (state.draft["indoor_appearance"]["material_detail"]
            .as_f64()
            .unwrap()
            - 0.7)
            .abs()
            < 1e-6
    );
    assert_eq!(state.draft["indoor_camera"], camera);
}
