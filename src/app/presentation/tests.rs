use super::*;
use crate::app::{query, web_viewer_defaults};
use crate::scene::ZeroverseSceneType;

fn url(pairs: &[(&str, &str)]) -> Result<BevyZeroverseConfig, String> {
    query::parse(
        web_viewer_defaults(),
        pairs.iter().map(|&(k, v)| (k.into(), v.into())),
    )
}

fn policy(config: &BevyZeroverseConfig) -> CameraSettings {
    CameraSettings::parse(config.indoor_camera.as_deref().unwrap()).unwrap()
}

fn view(config: &BevyZeroverseConfig) -> ViewState {
    ViewState::parse(config.viewer_state.as_deref().unwrap()).unwrap()
}

#[test]
fn metric_motion_uses_the_room_duration_in_studio_and_preserves_authored_settings() {
    let dynamic = [("dynamic_scene", "true"), ("camera.duration_seconds", "4")];
    let cfg = url(&dynamic).unwrap();
    let frames = |cfg: &BevyZeroverseConfig| cfg.effective_human_motion().unwrap().unwrap().frames;
    assert_eq!(
        (cfg.playback_mode, cfg.playback_speed, frames(&cfg)),
        (PlaybackMode::PingPong, 0.25, 80)
    );
    let authored = url(&[
        dynamic[0],
        dynamic[1],
        ("human_motion.frames", "160"),
        ("playback_speed", "0.4"),
    ])
    .unwrap();
    assert_eq!((frames(&authored), authored.playback_speed), (160, 0.4));
    let sine = url(&[dynamic[0], dynamic[1], ("playback_mode", "sin")]).unwrap();
    assert_eq!(sine.playback_speed, 0.125);
    for extra in [
        ("human_motion.frames", "240"),
        ("human_motion.fit_room_duration", "false"),
    ] {
        let request = url(&[dynamic[0], dynamic[1], extra]).unwrap();
        let encoded = query::encode(&request, &view(&request));
        let replay = url(&encoded
            .split('&')
            .map(|p| p.split_once('=').unwrap())
            .collect::<Vec<_>>())
        .unwrap();
        assert_eq!(frames(&request), frames(&replay));
        assert_eq!(request.playback_speed, replay.playback_speed);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let native = parse_cli([
            "bevy_zeroverse",
            "--dynamic-scene",
            "--indoor-camera",
            r#"{"duration_seconds":4}"#,
        ])
        .unwrap();
        assert_eq!(
            (native.playback_mode, native.playback_speed, frames(&native)),
            (cfg.playback_mode, cfg.playback_speed, frames(&cfg))
        );
    }
}

#[test]
fn viewer_launch_defaults_and_kiosk_share_the_same_policy_on_both_platforms() {
    let web = url(&[]).unwrap();
    assert_eq!(web.scene_type, ZeroverseSceneType::ProceduralIndoor);
    assert_eq!(web.preview_aa, PreviewAa::Auto);
    assert!(!web.kiosk && !web.fullscreen && !web.camera_grid && !view(&web).viewport_only);
    assert_eq!(
        BevyZeroverseConfig::default().scene_type,
        ZeroverseSceneType::Object
    );
    let web = url(&[("kiosk", "")]).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    let configs = {
        let cli = parse_cli(["bevy_zeroverse"]).unwrap();
        assert_eq!(cli.scene_type, ZeroverseSceneType::ProceduralIndoor);
        assert_eq!(cli.preview_aa, PreviewAa::Auto);
        assert!(!cli.kiosk);
        assert_eq!(
            parse_cli(["bevy_zeroverse", "--headless"])
                .unwrap()
                .num_cameras,
            1
        );
        [web, parse_cli(["bevy_zeroverse", "--kiosk"]).unwrap()]
    };
    #[cfg(target_arch = "wasm32")]
    let configs = [web];
    for config in configs {
        assert!(
            config.kiosk && config.hdr && config.fullscreen && config.camera_grid && config.editor
        );
        assert!(view(&config).viewport_only);
        assert!(view(&config).fade_light_switches);
        assert_eq!(config.preview_aa, PreviewAa::Taa);
        assert_eq!(config.num_cameras, 1);
        assert_eq!(config.regenerate_ms, 30_000);
        assert_eq!(config.playback_mode, PlaybackMode::Smoothstep);
        assert_eq!(config.playback_speed, 0.125);
        let camera = policy(&config);
        assert_eq!(camera.motion_fraction, 1.);
        assert_eq!(camera.path_length_min, 2.);
        assert_eq!(camera.roll.support_degrees(), 10.);
        assert_eq!(camera.roll.wide_probability, 0.);
        assert_eq!(camera.lenses.unwrap().circular_probability, 0.);
    }
}

#[test]
fn dynamic_kiosk_clock_retraces_in_sixteen_seconds_at_the_same_room_interval() {
    use crate::app::{
        settings, Playback, RenderMode, ZeroverseSceneSettings, ZeroverseSemanticRoomSettings,
    };
    use crate::scene::{RegenerateSceneEvent, SceneLoadedEvent};
    use bevy::prelude::*;
    use std::time::Duration;

    let config = url(&[("kiosk", "")]).unwrap();
    assert_eq!(config.regenerate_ms, 30_000);
    let mut app = App::new();
    app.insert_resource(config)
        .init_resource::<Playback>()
        .init_resource::<Time>()
        .init_resource::<RenderMode>()
        .init_resource::<ZeroverseSceneSettings>()
        .init_resource::<ZeroverseSemanticRoomSettings>()
        .add_message::<RegenerateSceneEvent>()
        .add_message::<SceneLoadedEvent>()
        .add_systems(First, settings::synchronize)
        .add_systems(Update, crate::camera::update_camera_trajectory);
    for position in [0.15625, 0.5, 0.84375, 1., 0.84375, 0.5, 0.15625, 0.] {
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(Duration::from_secs(2));
        app.update();
        assert_eq!(
            app.world().resource::<Playback>().trajectory_progress(),
            position
        );
    }
}

#[test]
fn kiosk_people_density_follows_the_scene_preset_and_round_trips_explicit_values() {
    for (dynamic, explicit, expected) in [
        (true, None, 0.55),
        (false, None, 0.25),
        (true, Some("0"), 0.),
        (true, Some("0.25"), 0.25),
        (false, Some("0.8"), 0.8),
    ] {
        let state = if dynamic { "true" } else { "false" };
        let mut pairs = vec![("kiosk", ""), ("dynamic_scene", state)];
        if let Some(value) = explicit {
            pairs.push(("indoor_human_density", value));
        }
        let cfg = url(&pairs).unwrap();
        assert_eq!(cfg.indoor_human_density, expected);
        let encoded = query::encode(&cfg, &view(&cfg));
        let replay = url(&encoded
            .split('&')
            .map(|p| p.split_once('=').unwrap_or((p, "")))
            .collect::<Vec<_>>())
        .unwrap();
        assert_eq!(replay.indoor_human_density, expected, "{encoded}");
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut args = vec!["bevy_zeroverse", "--kiosk"];
            if !dynamic {
                args.push("--dynamic-scene=false");
            }
            if let Some(value) = explicit {
                args.extend(["--indoor-human-density", value]);
            }
            assert_eq!(parse_cli(args).unwrap().indoor_human_density, expected);
        }
    }
}

#[test]
fn kiosk_timeline_uses_the_selected_preset_and_round_trips_speed_overrides() {
    fn pairs(query: &str) -> Vec<(&str, &str)> {
        query
            .split('&')
            .map(|p| p.split_once('=').unwrap_or((p, "")))
            .collect()
    }

    for (input, expected) in [
        ("kiosk&dynamic_scene=false", 1. / 30.),
        ("kiosk&scene_type=object", 1. / 30.),
        ("dynamic_scene=true", 0.125),
        ("regenerate_ms=45000&kiosk", 0.125),
        ("playback_speed=0&kiosk", 0.),
        ("kiosk&playback_speed=0.033333335", 1. / 30.),
        ("kiosk&dynamic_scene=false&playback_speed=0.125", 0.125),
    ] {
        let config = url(&pairs(input)).unwrap();
        assert_eq!(config.playback_speed, expected, "{input}");
        let encoded = query::encode(&config, &view(&config));
        assert_eq!(
            encoded.contains("playback_speed="),
            input.contains("playback_speed="),
            "{encoded}"
        );
        let restored = url(&pairs(&encoded)).unwrap();
        assert_eq!(restored.playback_speed, config.playback_speed);
        assert_eq!(restored.dynamic_scene, config.dynamic_scene);
        assert_eq!(restored.regenerate_ms, config.regenerate_ms);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut args = vec!["bevy_zeroverse".to_owned()];
            for (name, value) in pairs(input) {
                let flag = format!("--{}", name.replace('_', "-"));
                args.push(if value.is_empty() {
                    flag
                } else {
                    format!("{flag}={value}")
                });
            }
            let native = parse_cli(args).unwrap();
            assert_eq!(native.playback_speed, expected);
            assert_eq!(native.dynamic_scene, config.dynamic_scene);
        }
    }
}

#[test]
fn kiosk_links_are_sparse_and_preserve_edits_including_revealed_controls() {
    for name in ["kiosk", "--kiosk"] {
        for flag in ["", "true"] {
            let config = url(&[(name, flag)]).unwrap();
            assert_eq!(query::encode(&config, &view(&config)), "kiosk=true");
        }
    }
    assert!(!url(&[("kiosk", "false")]).unwrap().kiosk);
    assert!(url(&[("kiosk", "yes")]).is_err());
    assert!(url(&[("kiosk", ""), ("kiosk", "false")]).is_err());
    assert!(url(&[("--kiosk", "false"), ("kiosk", "")]).is_err());
    let pairs = [
        ("fullscreen", "false"),
        ("preview_aa", "off"),
        ("view.viewport_only", "false"),
        ("view.fade_light_switches", "false"),
        ("camera.path_length_min", "3"),
        ("kiosk", "true"),
    ];
    let config = url(&pairs).unwrap();
    assert_eq!(config.preview_aa, PreviewAa::Off);
    assert_eq!(policy(&config).path_length_min, 3.);
    assert!(!config.fullscreen && !view(&config).viewport_only);
    let encoded = query::encode(&config, &view(&config));
    let decoded = encoded
        .split('&')
        .map(|p| p.split_once('=').unwrap())
        .collect::<Vec<_>>();
    assert_eq!(decoded.len(), pairs.len(), "{encoded}");
    let restored = url(&decoded).unwrap();
    assert_eq!(query::expand(&restored), query::expand(&config));
    assert!(!view(&restored).viewport_only);
    assert!(!view(&restored).fade_light_switches);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn explicit_cli_values_override_kiosk_even_when_equal_to_normal_defaults() {
    let config = parse_cli([
        "bevy_zeroverse",
        "--num-cameras",
        "0",
        "--camera-grid=false",
        "--hdr=false",
        "--preview-aa",
        "auto",
        "--fullscreen=false",
        "--regenerate-ms",
        "0",
        "--scene-type",
        "object",
        "--indoor-camera",
        "{}",
        "--viewer-state",
        "{}",
        "--playback-mode",
        "sin",
        "--kiosk",
    ])
    .unwrap();
    assert_eq!(config.scene_type, ZeroverseSceneType::Object);
    assert_eq!((config.num_cameras, config.regenerate_ms), (0, 0));
    assert!(
        !config.hdr && !config.fullscreen && !config.camera_grid && !view(&config).viewport_only
    );
    assert_eq!(config.playback_mode, PlaybackMode::Sin);
    assert_eq!(config.preview_aa, PreviewAa::Auto);
    assert_eq!(policy(&config), CameraSettings::default());
}

#[test]
fn kiosk_generated_paths_clear_furnishings_and_stay_within_the_roll_limit() {
    use crate::calibration::FisheyeFit;
    use crate::scene::procedural_indoor::{cameras::horizon_roll_radians, layout::IndoorManifest};
    let config = url(&[("kiosk", "true")]).unwrap();
    let mut fisheyes = 0;
    for seed in 0..24 {
        let mut room = IndoorManifest::generate_with_humans(
            seed,
            config.indoor_layout,
            config.indoor_density,
            0,
            config.indoor_human_density,
        )
        .unwrap();
        let size = if seed % 2 == 0 {
            [640, 360]
        } else {
            [384, 384]
        };
        let [width, height] = size.map(|v| v as f32);
        let aspect = width / height;
        room.resample_cameras(config.num_cameras, policy(&config), aspect)
            .unwrap();
        assert_eq!(room.cameras.len(), 1);
        let camera = &room.cameras[0];
        assert!(room.camera_curve_clear(camera));
        assert!(camera.path_length() >= 2. - 1e-4, "seed {seed}");
        if let Some(lens) = camera.fisheye {
            assert_eq!(lens.fit, FisheyeFit::Diagonal);
            let offset = camera.principal_point_offset.unwrap_or_default().to_array();
            let calibration = lens.calibration(size, offset).unwrap();
            for x in [0.5, width - 0.5] {
                for y in [0.5, height - 0.5] {
                    assert!(calibration.ray([x, y]).is_some(), "seed {seed}");
                }
            }
            fisheyes += 1;
        }
        for i in 0..=16 {
            let roll = horizon_roll_radians(camera.transform_at(i as f32 / 16.).rotation).unwrap();
            assert!(roll.to_degrees().abs() <= 10.001, "seed {seed}");
        }
    }
    assert!((1..24).contains(&fisheyes));
}

#[test]
fn dynamic_scene_kiosk_and_capture_share_the_same_overridable_defaults() {
    use crate::human_motion::HumanMotionEngine::{Ardy, Procedural};
    let ordinary = url(&[]).unwrap();
    assert!(!ordinary.dynamic_scene);
    assert!(ordinary.effective_human_motion().unwrap().is_none());
    assert!(ordinary.effective_indoor_motion().unwrap().is_none());
    assert_eq!(
        ordinary
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor
            .probability,
        0.
    );

    for config in [
        url(&[("kiosk", "")]).unwrap(),
        url(&[("dynamic_scene", "")]).unwrap(),
    ] {
        assert!(config.dynamic_scene);
        let people = config.effective_human_motion().unwrap().unwrap();
        assert_eq!(people.engine, Procedural);
        assert_eq!((people.fraction, people.max_actors), (0.95, 12));
        people.check_runtime().unwrap();
        let objects = config.effective_indoor_motion().unwrap().unwrap();
        assert!(objects.chair_fraction > 0. && objects.prop_fraction > 0.);
        assert_eq!(objects.prop_pickup_fraction, 0.);
        assert!(objects.prop_travel_m > 0.);
        assert_eq!(
            (
                objects.screen_change_fraction,
                objects.screen_followup_fraction
            ),
            (0.45, 0.80)
        );
        assert!(objects.light_change_fraction > 0.);
        assert_eq!(objects.supported_person_fraction, 0.);
        assert_eq!(
            config
                .effective_indoor_appearance()
                .unwrap()
                .unwrap()
                .sensor
                .probability,
            0.25
        );
        assert_eq!(
            query::encode(&config, &view(&config)),
            if config.kiosk {
                "kiosk=true"
            } else {
                "dynamic_scene=true"
            }
        );
    }
    let overrides = url(&[
        ("human_motion.engine", "ardy"),
        ("object_motion.light_change_fraction", "0"),
        ("object_motion.prop_pickup_fraction", "0.65"),
        ("object_motion.screen_followup_fraction", "0"),
        ("appearance.material_seed", "73"),
        ("appearance.sensor.probability", "0"),
        ("kiosk", "true"),
    ])
    .unwrap();
    assert_eq!(
        overrides.effective_human_motion().unwrap().unwrap().engine,
        Ardy
    );
    let objects = overrides.effective_indoor_motion().unwrap().unwrap();
    assert_eq!(objects.light_change_fraction, 0.);
    assert_eq!(objects.prop_pickup_fraction, 0.65);
    assert_eq!(objects.screen_followup_fraction, 0.);
    assert!(objects.screen_change_fraction > 0.);
    let appearance = overrides.effective_indoor_appearance().unwrap().unwrap();
    assert_eq!(appearance.material_seed, Some(73));
    assert_eq!(appearance.sensor.probability, 0.);
    let independent = url(&[
        ("kiosk", ""),
        ("human_motion", "null"),
        ("object_motion.supported_person_fraction", "1"),
    ])
    .unwrap();
    assert!(independent.effective_human_motion().unwrap().is_none());
    assert_eq!(
        independent
            .effective_indoor_motion()
            .unwrap()
            .unwrap()
            .supported_person_fraction,
        0.
    );
    assert!(query::encode(&independent, &view(&independent)).contains("human_motion=false"));
    assert!(url(&[
        ("dynamic_scene", "true"),
        ("human_motion", "false"),
        ("human_motion.fraction", "1")
    ])
    .is_err());
    assert!(url(&[("dynamic_scene", "invalid")]).is_err());

    #[cfg(not(target_arch = "wasm32"))]
    {
        let native = parse_cli(["bevy_zeroverse", "--kiosk"]).unwrap();
        assert!(native.dynamic_scene);
        assert_eq!(
            native.effective_human_motion().unwrap().unwrap().engine,
            Procedural
        );
        let native = parse_cli(["bevy_zeroverse", "--kiosk", "--dynamic-scene=false"]).unwrap();
        assert!(native.kiosk && !native.dynamic_scene);
        assert!(native.effective_human_motion().unwrap().is_none());
        assert!(native.effective_indoor_motion().unwrap().is_none());
        let native = parse_cli([
            "bevy_zeroverse",
            "--dynamic-scene",
            "--human-motion",
            "false",
            "--indoor-motion",
            "false",
        ])
        .unwrap();
        assert!(
            native.dynamic_scene
                && native.effective_human_motion().unwrap().is_none()
                && native.effective_indoor_motion().unwrap().is_none()
        );
    }
}

#[test]
fn dynamic_scene_sparse_programs_keep_explicit_zeroes_and_legacy_ardy() {
    use crate::human_motion::HumanMotionEngine::{Ardy, Procedural};
    let mut config = BevyZeroverseConfig {
        dynamic_scene: true,
        human_motion: Some(r#"{"fraction":0.42}"#.into()),
        indoor_motion: Some(r#"{"door_fraction":0,"screen_change_fraction":0}"#.into()),
        indoor_appearance: Some(r#"{"exposure_ev100_offset":0.4,"sensor":{"noise":0}}"#.into()),
        ..Default::default()
    };
    let people = config.effective_human_motion().unwrap().unwrap();
    assert_eq!((people.fraction, people.engine), (0.42, Procedural));
    let objects = config.effective_indoor_motion().unwrap().unwrap();
    assert_eq!(
        (objects.door_fraction, objects.screen_change_fraction),
        (0., 0.)
    );
    assert!(objects.light_change_fraction > 0.);
    let appearance = config.effective_indoor_appearance().unwrap().unwrap();
    assert_eq!(
        (
            appearance.exposure_ev100_offset,
            appearance.sensor.noise,
            appearance.sensor.probability
        ),
        (0.4, 0., 0.25)
    );
    let roundtrip: BevyZeroverseConfig =
        serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
    assert_eq!(
        roundtrip.effective_indoor_motion().unwrap().unwrap(),
        objects
    );
    config.dynamic_scene = false;
    assert_eq!(
        config.effective_human_motion().unwrap().unwrap().engine,
        Ardy
    );
    assert_eq!(
        config
            .effective_indoor_motion()
            .unwrap()
            .unwrap()
            .light_change_fraction,
        0.
    );
}
