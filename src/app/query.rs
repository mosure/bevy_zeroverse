//! Shared native/browser URL codec. Dotted policy fields, sparse defaults,
//! deterministic ordering, and backwards-compatible whole-policy JSON links.
use super::*;
use crate::scene::procedural_indoor::cameras::CameraSettings;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn root(name: &str) -> &str {
    match name {
        "camera" => "indoor_camera",
        "appearance" => "indoor_appearance",
        "clutter" => "indoor_clutter",
        "object_motion" => "indoor_motion",
        "view" => "viewer_state",
        _ => name,
    }
}
fn short(name: &str) -> &str {
    match name {
        "indoor_camera" => "camera",
        "indoor_appearance" => "appearance",
        "indoor_clutter" => "clutter",
        "indoor_motion" => "object_motion",
        "viewer_state" => "view",
        _ => name,
    }
}

/// Default for a nullable typed program. `{}` explicitly enables it.
fn optional(path: &str) -> Option<Value> {
    use crate::scene::procedural_indoor::{cameras, motion};
    Some(match path {
        "indoor_camera.lenses" | "indoor_camera.ceiling_mount.lenses" => {
            json!(crate::camera::lens::LensSampling::default())
        }
        "indoor_camera.ceiling_mount" => json!(cameras::ceiling::CeilingCameraSettings::default()),
        "indoor_camera.multiview" => json!(cameras::multiview::MultiViewSettings::default()),
        "indoor_camera.handheld" => json!(cameras::handheld::HandheldSettings::default()),
        "indoor_camera.overlap_mixture" => json!(cameras::mixture::OverlapMixture::default()),
        "indoor_appearance.sensor.depth_of_field.sensor_short_edge_mm" => json!([24., 24.]),
        "human_motion" => json!(crate::human_motion::HumanMotionConfig::default()),
        "indoor_motion" => json!(motion::IndoorMotionConfig::default()),
        "viewer_state" => json!(super::view_state::ViewState::default()),
        _ => return None,
    })
}

/// Pairs are decoded by URLSearchParams. Reject ambiguous duplicates rather than
/// making replay depend on browser query ordering. Dotted fields override legacy
/// whole-policy values, independently of their order in the URL.
pub fn parse(
    defaults: BevyZeroverseConfig,
    pairs: impl IntoIterator<Item = (String, String)>,
) -> Result<BevyZeroverseConfig, String> {
    let mut old = BTreeMap::new();
    let mut dotted = BTreeMap::new();
    let mut bytes = 0;
    for (key, value) in pairs {
        bytes += key.len() + value.len();
        if bytes > 262_144 || old.len() + dotted.len() >= 4096 {
            return Err("Viewer URL exceeds size limit".into());
        }
        let key = key.strip_prefix("--").unwrap_or(&key).replace('-', "_");
        let (head, tail) = key.split_once('.').unwrap_or((&key, ""));
        let head = root(head);
        let key = if tail.is_empty() {
            head.to_owned()
        } else {
            format!("{head}.{tail}")
        };
        let map = if !tail.is_empty() {
            &mut dotted
        } else {
            &mut old
        };
        if map.insert(key.clone(), value).is_some() {
            return Err(format!("duplicate viewer setting: {key}"));
        }
    }
    let mut defaults = match old.remove("kiosk").as_deref() {
        Some("" | "true") => super::presentation::kiosk_defaults(defaults, |_| true),
        Some("false") | None => defaults,
        Some(_) => return Err("kiosk must be true or false".into()),
    };
    let uses_kiosk_speed = defaults.kiosk
        && defaults.playback_speed
            == super::presentation::kiosk_playback_speed(defaults.dynamic_scene);
    let uses_kiosk_people = defaults.kiosk
        && defaults.indoor_human_density
            == super::presentation::kiosk_people_density(defaults.dynamic_scene);
    if let Some(flag) = old.remove("dynamic_scene") {
        defaults.dynamic_scene = match flag.as_str() {
            "" | "true" => true,
            "false" => false,
            _ => return Err("dynamic_scene must be true or false".into()),
        };
    } else if defaults.kiosk
        && old.get("scene_type").is_some_and(|v| {
            ZeroverseSceneType::from_str(v, true)
                .ok()
                .or_else(|| serde_json::from_value(json!(v)).ok())
                .or_else(|| serde_json::from_str(v).ok())
                .is_some_and(|scene| scene != ZeroverseSceneType::ProceduralIndoor)
        })
    {
        defaults.dynamic_scene = false;
    }
    if uses_kiosk_speed {
        defaults.playback_speed = super::presentation::kiosk_playback_speed(defaults.dynamic_scene);
    }
    if uses_kiosk_people {
        defaults.indoor_human_density =
            super::presentation::kiosk_people_density(defaults.dynamic_scene);
    }
    for name in ["human_motion", "indoor_motion"] {
        if let Some(value) = old
            .get_mut(name)
            .filter(|v| defaults.dynamic_scene && v.trim() == "null")
        {
            *value = "false".into();
        }
    }
    let mut disabled: Vec<String> = old
        .iter()
        .filter(|(k, v)| {
            v.trim() == "null"
                || (matches!(k.as_str(), "human_motion" | "indoor_motion") && v.trim() == "false")
        })
        .map(|(k, _)| k.clone())
        .collect();
    let inherit_mode = !old.contains_key("playback_mode");
    let inherit_speed = !old.contains_key("playback_speed");
    let config = legacy(defaults, old)?;
    // Resolve sparse overrides before expanding them into individually editable controls.
    super::dynamics::human(config.dynamic_scene, config.human_motion.as_deref())?;
    config.effective_indoor_motion()?;
    config.effective_indoor_appearance()?;
    let mut value = expand(&config);
    value["viewer_state"] = config
        .viewer_state
        .as_deref()
        .map(super::view_state::ViewState::parse)
        .transpose()?
        .map(|s| json!(s))
        .unwrap_or_else(|| json!(super::view_state::ViewState::default()));
    // The populated editor draft includes the inherited timing switch. An
    // explicit source count in a sparse URL has the same meaning as in JSON.
    let explicit_frames = dotted.contains_key("human_motion.frames");
    let sparse_people =
        value["human_motion"].is_null() && dotted.keys().any(|k| k.starts_with("human_motion."));
    let infer_fit = !dotted.contains_key("human_motion.fit_room_duration")
        && (explicit_frames || sparse_people);
    let mut paths: Vec<_> = dotted.into_iter().collect();
    paths.sort_by(|(a, _), (b, _)| {
        a.split('.')
            .count()
            .cmp(&b.split('.').count())
            .then_with(|| {
                // Numeric path segments must apply in numeric order when growing arrays.
                a.split('.')
                    .zip(b.split('.'))
                    .map(|(a, b)| match (a.parse::<usize>(), b.parse::<usize>()) {
                        (Ok(a), Ok(b)) => a.cmp(&b),
                        _ => a.cmp(b),
                    })
                    .find(|o| !o.is_eq())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    for (path, raw) in paths {
        if disabled.iter().any(|p| path.starts_with(&format!("{p}."))) {
            return Err(format!(
                "setting inside explicitly disabled program: {path}"
            ));
        }
        let parsed = serde_json::from_str(&raw).unwrap_or(Value::String(raw));
        if parsed.is_null() {
            disabled.push(path.clone());
        }
        set(&mut value, &path.split('.').collect::<Vec<_>>(), "", parsed)?;
    }
    if infer_fit && value["human_motion"].is_object() {
        let engine = value["human_motion"]["engine"].as_str();
        value["human_motion"]["fit_room_duration"] =
            json!(!explicit_frames && matches!(engine, Some("procedural" | "fast")));
    }
    let view: super::view_state::ViewState =
        serde_json::from_value(value["viewer_state"].clone()).map_err(|e| e.to_string())?;
    view.validate()?;
    value["viewer_state"] = json!(view).to_string().into();
    let mut config: BevyZeroverseConfig =
        serde_json::from_value(value).map_err(|e| e.to_string())?;
    super::presentation::apply_dynamic_playback(&mut config, inherit_mode, inherit_speed);
    config.validate_render_config()?;
    if config.scene_type != crate::scene::ZeroverseSceneType::ProceduralIndoor {
        config.effective_human_motion()?;
    }
    Ok(config)
}

fn set(value: &mut Value, keys: &[&str], path: &str, replacement: Value) -> Result<(), String> {
    if keys.is_empty() {
        *value = if replacement == json!({}) {
            optional(path).unwrap_or(replacement)
        } else {
            replacement
        };
        return Ok(());
    }
    if keys.len() > 32 || keys[0].is_empty() {
        return Err("Invalid viewer setting path".into());
    }
    if value.is_null() {
        *value = optional(path).unwrap_or_else(|| {
            if keys[0].parse::<usize>().is_ok() {
                json!([])
            } else {
                json!({})
            }
        });
    }
    let next = if path.is_empty() {
        keys[0].to_owned()
    } else {
        format!("{path}.{}", keys[0])
    };
    if let Some(array) = value.as_array_mut() {
        let index: usize = keys[0]
            .parse()
            .map_err(|_| format!("expected array index: {next}"))?;
        if index > array.len() || index >= 4096 {
            return Err(format!("non-contiguous or excessive index: {next}"));
        }
        if index == array.len() {
            array.push(Value::Null);
        }
        set(&mut array[index], &keys[1..], &next, replacement)
    } else if let Some(object) = value.as_object_mut() {
        if path.is_empty() && !object.contains_key(keys[0]) {
            return Err(format!("unknown viewer setting: {next}"));
        }
        // Final typed deserialization rejects unknown policy fields. Dynamic
        // pending edits/actor waypoint records are validated by their owner.
        set(
            object.entry(keys[0]).or_insert(Value::Null),
            &keys[1..],
            &next,
            replacement,
        )
    } else {
        Err(format!("setting is not a group: {path}"))
    }
}

/// Sparse, readable URL fields. Arrays use numeric path segments; only empty
/// arrays/objects need two-character markers, never an encoded JSON document.
pub fn encode(config: &BevyZeroverseConfig, view: &super::view_state::ViewState) -> String {
    let mut current = expand(config);
    let mut base = super::web_viewer_defaults();
    let default_dynamic = config.kiosk && config.scene_type == ZeroverseSceneType::ProceduralIndoor;
    base.dynamic_scene = config.dynamic_scene;
    if config.kiosk {
        base = super::presentation::kiosk_defaults(base, |key| key != "dynamic_scene");
    }
    let mut defaults = expand(&base);
    if config.dynamic_scene
        && !config.headless
        && config.scene_type == ZeroverseSceneType::ProceduralIndoor
    {
        defaults["playback_mode"] = json!(super::presentation::dynamic_playback_mode(config.kiosk));
        defaults["playback_speed"] = json!(super::presentation::viewer_playback_speed(
            config,
            config.playback_mode
        ));
    }
    defaults["dynamic_scene"] = json!(default_dynamic);
    // Keep the preset in the URL and encode only edits relative to it.
    defaults["kiosk"] = json!(false);
    current["viewer_state"] = json!(view);
    defaults["viewer_state"] = json!(super::presentation::default_view(config.kiosk));
    let mut pairs = Vec::new();
    for (key, value) in current.as_object().unwrap() {
        flatten(value, &defaults[key], key, &mut pairs);
    }
    if current["human_motion"]["engine"] == "procedural"
        && !pairs
            .iter()
            .any(|(p, _)| p == "human_motion.fit_room_duration")
    {
        let explicit_frames = pairs.iter().any(|(p, _)| p == "human_motion.frames");
        let fit = &current["human_motion"]["fit_room_duration"];
        let inferred_fit = !explicit_frames;
        if (explicit_frames || defaults["human_motion"].is_null())
            && fit.as_bool() != Some(inferred_fit)
        {
            pairs.push(("human_motion.fit_room_duration".into(), fit.clone()));
        }
    }
    pairs
        .into_iter()
        .map(|(path, value)| {
            let (head, tail) = path.split_once('.').unwrap_or((&path, ""));
            let path = if tail.is_empty() {
                short(head).to_owned()
            } else {
                format!("{}.{tail}", short(head))
            };
            let value = if let Some(s) = value
                .as_str()
                .filter(|s| tail.is_empty() || serde_json::from_str::<Value>(s).is_err())
            {
                s.to_owned()
            } else if let Some(n) = value.as_f64().filter(|n| {
                // Expanded typed f32 policies are stored as f64 JSON numbers.
                // Use their shortest round-tripping f32 spelling instead of
                // exposing conversion tails such as 0.6000000238418579.
                value.is_f64() && (*n as f32) as f64 == *n
            }) {
                serde_json::to_string(&(n as f32)).expect("finite JSON number")
            } else {
                value.to_string()
            };
            format!("{}={}", escape(&path), escape(&value))
        })
        .collect::<Vec<_>>()
        .join("&")
}

fn flatten(value: &Value, base: &Value, path: &str, pairs: &mut Vec<(String, Value)>) {
    if value == base {
        return;
    }
    match value {
        Value::Object(object) => {
            let enabled = if !base.is_object() {
                pairs.push((path.into(), json!({})));
                optional(path).unwrap_or(json!({}))
            } else {
                base.clone()
            };
            for (k, v) in object {
                if v.is_null() && enabled.get(k).is_none() {
                    // In a sparse pending patch, null is an explicit deletion.
                    pairs.push((format!("{path}.{k}"), Value::Null));
                } else {
                    flatten(v, &enabled[k], &format!("{path}.{k}"), pairs);
                }
            }
        }
        Value::Array(array) => {
            let reset = base.as_array().is_none_or(|a| a.len() != array.len());
            // A numbered child enables a nullable array on its own.
            if reset && (!base.is_null() || array.is_empty()) {
                pairs.push((path.into(), json!([])));
            }
            for (i, v) in array.iter().enumerate() {
                if reset && v.is_null() {
                    pairs.push((format!("{path}.{i}"), Value::Null));
                    continue;
                }
                flatten(
                    v,
                    if reset { &Value::Null } else { &base[i] },
                    &format!("{path}.{i}"),
                    pairs,
                );
            }
        }
        _ => pairs.push((path.into(), value.clone())),
    }
}
fn escape(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            write!(out, "%{b:02X}").unwrap();
        }
    }
    out
}

pub fn expand(config: &BevyZeroverseConfig) -> Value {
    let mut v = serde_json::to_value(config).expect("serializable config");
    let camera = config
        .indoor_camera
        .as_deref()
        .and_then(|s| CameraSettings::parse(s).ok())
        .unwrap_or_default();
    v["indoor_camera"] = json!(camera);
    // Compact camera records omit PrimaryRoom. The editable draft and the
    // defaults used for query diffs both need a concrete choice here.
    v["indoor_camera"]["reconstruction_scope"] = json!(camera.reconstruction_scope);
    for key in [
        "duration_seconds",
        "handheld",
        "overlap_mixture",
        "lenses",
        "ceiling_mount",
    ] {
        v["indoor_camera"]
            .as_object_mut()
            .unwrap()
            .entry(key)
            .or_insert(Value::Null);
    }
    let appearance = config
        .effective_indoor_appearance()
        .ok()
        .flatten()
        .unwrap_or_default();
    v["indoor_appearance"] = json!(appearance);
    v["indoor_clutter"] = json!(
        crate::scene::procedural_indoor::items::distribution::ClutterSettings::parse(
            config.indoor_clutter.as_deref().unwrap_or("{}")
        )
        .unwrap_or_default()
    );
    // Null means inherit in an authored config. In an expanded dynamic draft an
    // absent effective group must stay explicitly disabled through Apply and Share.
    let off = if config.dynamic_scene {
        Value::Bool(false)
    } else {
        Value::Null
    };
    v["human_motion"] =
        super::dynamics::human(config.dynamic_scene, config.human_motion.as_deref())
            .ok()
            .flatten()
            .map(|v| json!(v))
            .unwrap_or(off.clone());
    v["indoor_motion"] = config
        .effective_indoor_motion()
        .ok()
        .flatten()
        .map(|v| json!(v))
        .unwrap_or(off);
    v["viewer_state"] = Value::Null;
    v
}

/// Active optical prior; mounting and free-camera policies remain independently editable.
fn legacy(
    defaults: BevyZeroverseConfig,
    pairs: impl IntoIterator<Item = (String, String)>,
) -> Result<BevyZeroverseConfig, String> {
    let mut json = serde_json::to_value(defaults).map_err(|e| e.to_string())?;
    for (key, value) in pairs {
        let key = key.replace('-', "_");
        let field = json
            .get_mut(&key)
            .ok_or_else(|| format!("unknown viewer setting: {key}"))?;
        let parsed = serde_json::from_str(&value)
            .unwrap_or_else(|_| serde_json::Value::String(value.clone()));
        *field = match key.as_str() {
            "scene_type" => ZeroverseSceneType::from_str(&value, true)
                .ok()
                .map(serde_json::to_value)
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(parsed),
            "indoor_layout" => IndoorLayout::from_str(&value, true)
                .ok()
                .map(serde_json::to_value)
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(parsed),
            "indoor_quality" => {
                crate::scene::procedural_indoor::IndoorQuality::from_str(&value, true)
                    .ok()
                    .map(serde_json::to_value)
                    .transpose()
                    .map_err(|e| e.to_string())?
                    .unwrap_or(parsed)
            }
            "render_mode" => RenderMode::from_str(&value, true)
                .ok()
                .map(serde_json::to_value)
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(parsed),
            "playback_mode" => crate::camera::PlaybackMode::from_str(&value, true)
                .ok()
                .map(serde_json::to_value)
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(parsed),
            _ if field.is_string() => serde_json::Value::String(value),
            _ => parsed,
        };
    }
    serde_json::from_value(json).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_room_controls_share_the_cli_and_sparse_studio_url() {
        use crate::scene::procedural_indoor::motion;
        let policy = r#"{"prop_pickup_fraction":0.75,"prop_lift_m":0.21,"screen_change_fraction":0.37,"screen_followup_fraction":0.56,"light_change_fraction":0.5,"desk_fan_fraction":0.63,"projection_screen_fraction":0.78,"teaching_board_fraction":0.42,"window_sash_fraction":0.62,"operation_return_fraction":0.81,"washer_spin_fraction":0.57,"washer_spin_turns":[1.5,7.25]}"#;
        let cli =
            BevyZeroverseConfig::try_parse_from(["bevy_zeroverse", "--indoor-motion", policy])
                .unwrap();
        let base = web_viewer_defaults();
        let parsed = parse(
            base.clone(),
            [
                ("object_motion.prop_pickup_fraction".into(), "0.75".into()),
                ("object_motion.prop_lift_m".into(), "0.21".into()),
                ("object_motion.screen_change_fraction".into(), "0.37".into()),
                (
                    "object_motion.screen_followup_fraction".into(),
                    "0.56".into(),
                ),
                ("object_motion.light_change_fraction".into(), "0.5".into()),
                (
                    "object_motion.projection_screen_fraction".into(),
                    "0.78".into(),
                ),
                (
                    "object_motion.teaching_board_fraction".into(),
                    "0.42".into(),
                ),
                (
                    "object_motion.operation_return_fraction".into(),
                    "0.81".into(),
                ),
                ("object_motion.window_sash_fraction".into(), "0.62".into()),
                ("object_motion.desk_fan_fraction".into(), "0.63".into()),
                ("object_motion.washer_spin_fraction".into(), "0.57".into()),
                ("object_motion.washer_spin_turns.0".into(), "1.5".into()),
                ("object_motion.washer_spin_turns.1".into(), "7.25".into()),
            ],
        )
        .unwrap();
        let policy_of = |c: &BevyZeroverseConfig| {
            motion::IndoorMotionConfig::parse(c.indoor_motion.as_ref().unwrap()).unwrap()
        };
        assert_eq!(policy_of(&cli), policy_of(&parsed));
        let url = encode(&parsed, &Default::default());
        assert!(url.contains("object_motion.screen_change_fraction="));
        assert!(url.contains("object_motion.desk_fan_fraction="));
        assert!(url.contains("object_motion.projection_screen_fraction="));
        assert!(url.contains("object_motion.operation_return_fraction="));
        assert!(url.contains("object_motion.teaching_board_fraction="));
        assert!(url.contains("object_motion.window_sash_fraction="));
        assert_eq!(
            policy_of(&parse(base, decode(&url)).unwrap()),
            policy_of(&cli)
        );
    }

    #[test]
    fn interval_links_accept_cli_and_saved_playback_modes() {
        for &mode in crate::camera::PlaybackMode::value_variants() {
            let possible = mode.to_possible_value().unwrap();
            let cli = possible.get_name();
            let saved = serde_json::to_value(mode).unwrap();
            assert_eq!(
                BevyZeroverseConfig::try_parse_from(["viewer", "--playback-mode", cli])
                    .unwrap()
                    .playback_mode,
                mode
            );
            for name in [cli, saved.as_str().unwrap()] {
                let config = parse(
                    crate::app::web_viewer_defaults(),
                    [
                        ("regenerate_ms".into(), "2500".into()),
                        ("playback_mode".into(), name.into()),
                    ],
                )
                .unwrap();
                assert_eq!(config.regenerate_ms, 2500);
                assert_eq!(config.playback_mode, mode);
            }
        }
    }
    #[test]
    fn camera_gizmo_scales_validate_share_sparsely_and_restore_defaults() {
        let base = web_viewer_defaults();
        let mut old = serde_json::to_value(&base).unwrap();
        for key in ["camera_gizmo_scale", "schematic_camera_gizmo_scale"] {
            old.as_object_mut().unwrap().remove(key);
        }
        let restored: BevyZeroverseConfig = serde_json::from_value(old).unwrap();
        assert_eq!(restored.camera_gizmo_scale, 4.);
        assert_eq!(BevyZeroverseConfig::default().camera_gizmo_scale, 4.);
        assert_eq!(
            BevyZeroverseConfig::try_parse_from(["viewer"])
                .unwrap()
                .camera_gizmo_scale,
            4.
        );
        assert_eq!(restored.schematic_camera_gizmo_scale, 1.);
        assert!(!encode(&base, &Default::default()).contains("gizmo_scale"));
        for scale in [0.1, 0.5, 1., 2., 4.] {
            let config = BevyZeroverseConfig::try_parse_from([
                "viewer",
                "--camera-gizmo-scale",
                &scale.to_string(),
                "--schematic-camera-gizmo-scale",
                "0.5",
            ])
            .unwrap();
            assert_eq!(config.camera_gizmo_scale, scale);
            assert_eq!(config.schematic_camera_gizmo_scale, 0.5);
            let shared =
                parse(base.clone(), decode(&encode(&config, &Default::default()))).unwrap();
            assert_eq!(shared.camera_gizmo_scale, scale);
            assert_eq!(shared.schematic_camera_gizmo_scale, 0.5);
        }
        for key in ["camera_gizmo_scale", "schematic_camera_gizmo_scale"] {
            for invalid in ["NaN", "inf", "-1", "0", "0.09", "4.1"] {
                assert!(BevyZeroverseConfig::try_parse_from([
                    "viewer",
                    &format!("--{}={invalid}", key.replace('_', "-")),
                ])
                .is_err());
                assert!(parse(base.clone(), [(key.into(), invalid.into())]).is_err());
            }
        }
        let aliases = parse(base, [("camera-gizmo-scale".into(), "2".into())]).unwrap();
        assert_eq!(aliases.camera_gizmo_scale, 2.);
    }
    #[test]
    fn rgb_gizmos_round_trip_sparse_urls_cli_and_older_configs() {
        let base = web_viewer_defaults();
        assert!(!encode(&base, &Default::default()).contains("rgb_gizmos"));
        let mut old = serde_json::to_value(&base).unwrap();
        old.as_object_mut().unwrap().remove("rgb_gizmos");
        assert_eq!(
            serde_json::from_value::<BevyZeroverseConfig>(old)
                .unwrap()
                .rgb_gizmos,
            Default::default()
        );
        let cli = BevyZeroverseConfig::try_parse_from([
            "viewer",
            "--rgb-human-poses",
            "--rgb-camera-frustums",
            "--rgb-camera-gizmo-scale",
            "1.5",
        ])
        .unwrap();
        let mut config = base.clone();
        config.rgb_gizmos = cli.rgb_gizmos;
        let url = encode(&config, &Default::default());
        assert!(
            url.contains("rgb_gizmos.camera_frustums=true")
                && url.contains("rgb_gizmos.human_poses=true")
        );
        assert!(!url.contains("object_obbs") && !url.contains("camera_trajectories"));
        assert_eq!(
            parse(base.clone(), decode(&url)).unwrap().rgb_gizmos,
            config.rgb_gizmos
        );
        assert!(parse(base, [("rgb_gizmos.camera_scale".into(), "0".into())]).is_err());
    }

    fn decode(query: &str) -> Vec<(String, String)> {
        fn unescape(s: &str) -> String {
            let mut bytes = Vec::new();
            let mut input = s.bytes();
            while let Some(b) = input.next() {
                if b == b'%' {
                    let hex: String = [input.next().unwrap(), input.next().unwrap()]
                        .into_iter()
                        .map(char::from)
                        .collect();
                    bytes.push(u8::from_str_radix(&hex, 16).unwrap());
                } else {
                    bytes.push(b);
                }
            }
            String::from_utf8(bytes).unwrap()
        }
        query
            .split('&')
            .filter(|s| !s.is_empty())
            .map(|s| {
                let (a, b) = s.split_once('=').unwrap();
                (unescape(a), unescape(b))
            })
            .collect()
    }
    #[test]
    fn kiosk_depth_of_field_uses_sparse_defaults_and_preserves_explicit_zero() {
        let base = web_viewer_defaults();
        let kiosk = ("kiosk".to_string(), "true".to_string());
        let preset = parse(base.clone(), [kiosk.clone()]).unwrap();
        let view = super::super::presentation::default_view(true);
        let field = "appearance.sensor.depth_of_field.probability";
        assert_eq!(
            preset
                .effective_indoor_appearance()
                .unwrap()
                .unwrap()
                .sensor
                .depth_of_field
                .probability,
            0.20
        );
        assert!(!encode(&preset, &view).contains("depth_of_field"));
        let uniform = parse(base.clone(), [kiosk, (field.into(), "0".into())]).unwrap();
        let query = encode(&uniform, &view);
        assert!(query.contains(&format!("{field}=0")), "{query}");
        let sensor = parse(base, decode(&query))
            .unwrap()
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor;
        assert_eq!(sensor.probability, 0.25);
        assert_eq!(sensor.depth_of_field.probability, 0.);
    }

    #[test]
    fn dotted_policies_are_sparse_order_independent_and_reject_malformed_paths() {
        let base = web_viewer_defaults();
        let pairs = [
            ("appearance.sensor.probability", "0.6"),
            ("appearance.sensor.flare", "0.25"),
            ("appearance.sensor.depth_of_field.probability", "0.45"),
            (
                "appearance.sensor.depth_of_field.combine_with_uniform_blur",
                "true",
            ),
            (
                "appearance.sensor.depth_of_field.focus_distance_m.0",
                "1.25",
            ),
            (
                "appearance.sensor.depth_of_field.sensor_short_edge_mm.0",
                "12",
            ),
            (
                "appearance.sensor.depth_of_field.sensor_short_edge_mm.1",
                "16",
            ),
            ("clutter.probability", "0.35"),
            ("clutter.bias", "0.7"),
            ("camera.lenses.fov_degrees.1", "210"),
            ("camera.lenses.probability", "0.8"),
            ("indoor_seed", "18446744073709551615"),
        ]
        .map(|(a, b)| (a.into(), b.into()));
        let config = parse(base.clone(), pairs.clone()).unwrap();
        let view = super::super::view_state::ViewState::default();
        let query = encode(&config, &view);
        assert!(query.contains("appearance.sensor.probability=0.6"));
        assert!(query.contains("appearance.sensor.depth_of_field.probability=0.45"));
        assert!(query.contains("appearance.sensor.depth_of_field.focus_distance_m.0=1.25"));
        assert!(!query.contains("appearance.sensor.smudge"));
        assert!(query.contains("clutter.probability="));
        assert!(query.contains("clutter.probability=0.35"), "{query}");
        assert!(!query.contains("0.349999994"), "{query}");
        assert!(!query.contains("%7B") && !query.contains("%5B"), "{query}");
        assert_eq!(
            expand(&config),
            expand(&parse(base.clone(), pairs.into_iter().rev()).unwrap())
        );
        assert_eq!(
            expand(&config),
            expand(&parse(base.clone(), decode(&query)).unwrap())
        );
        for pairs in [
            vec![("appearance.sensor.noise", "-1")],
            vec![("clutter.typo", "1")],
            vec![("camera.lenses.probability", "2")],
            vec![("camera.lenses.fov_degrees.200", "90")],
            vec![("unknown.foo", "1")],
            vec![
                ("clutter.probability", "0.4"),
                ("indoor_clutter.probability", "0.6"),
            ],
            vec![
                ("camera.lenses", "null"),
                ("camera.lenses.probability", "0.5"),
            ],
        ] {
            assert!(parse(
                base.clone(),
                pairs.into_iter().map(|(a, b)| (a.into(), b.into()))
            )
            .is_err());
        }
    }
    #[test]
    fn scalar_looking_window_names_roundtrip_as_strings() {
        let base = web_viewer_defaults();
        for name in ["123", "true", "null", "\"quoted\"", "Room & café + 1"] {
            let config = BevyZeroverseConfig {
                name: name.into(),
                ..base.clone()
            };
            let text = encode(&config, &Default::default());
            assert_eq!(parse(base.clone(), decode(&text)).unwrap().name, name);
        }
    }
    #[test]
    fn old_json_links_and_dynamic_view_arrays_survive_roundtrip() {
        let base = web_viewer_defaults();
        let config = parse(
            base.clone(),
            vec![
                (
                    "indoor_camera".into(),
                    r#"{"handheld":{},"lenses":null}"#.into(),
                ),
                ("indoor_clutter".into(), r#"{"probability":0}"#.into()),
            ],
        )
        .unwrap();
        let view = super::super::view_state::ViewState {
            expanded: (0..12)
                .map(|i| format!("Section {i} • & + = 日本語"))
                .collect(),
            pending: Some(
                json!({"indoor_camera":{"intrinsics":{"ultra_wide_probability":null}},"indoor_clutter":{"bias":0.6}}),
            ),
            ..Default::default()
        };
        let query = encode(&config, &view);
        let restored = parse(base, decode(&query)).unwrap();
        assert_eq!(expand(&config), expand(&restored));
        let recovered =
            super::super::view_state::ViewState::parse(restored.viewer_state.as_deref().unwrap())
                .unwrap();
        assert_eq!(json!(view), json!(recovered));
    }
}
