//! The seed-local boundary applies only to freshly generated CPU scene data.
//! External settings, loaded manifests, renderer/IPC errors and retirement
//! failures never pass through this conversion. No diagnostic string matching.
use super::*;
use crate::sample::failure::SceneRejectionKind;
use crate::scene::procedural_indoor::humans;

pub(super) struct Inputs {
    pub clutter: crate::scene::procedural_indoor::items::distribution::ClutterSettings,
    pub appearance: Option<appearance::AppearanceSettings>,
    pub camera: cameras::CameraSettings,
    pub motion: Option<crate::human_motion::HumanMotionConfig>,
    pub indoor_motion: Option<crate::scene::procedural_indoor::motion::IndoorMotionConfig>,
}
impl Inputs {
    pub fn parse(request: &Request) -> Result<Self, CaptureError> {
        if request.quality.diffuse_gi() && request.gi_enabled {
            request.gi.validate_capture()?;
        }
        for bits in [request.density, request.humans] {
            if !(0.0..=1.0).contains(&f32::from_bits(bits)) {
                return Err("indoor densities must be finite and in [0,1]".into());
            }
        }
        let aspect = f32::from_bits(request.aspect);
        if request.cameras == 0
            || request.cameras > cameras::MAX_INDOOR_CAMERAS
            || !aspect.is_finite()
            || aspect <= 0.
        {
            return Err("indoor capture needs 1..=256 cameras and a finite positive aspect".into());
        }
        let mut camera = request
            .camera
            .as_deref()
            .map(cameras::CameraSettings::parse)
            .transpose()?
            .unwrap_or_default();
        if let Some(bank) = &request.camera_extents {
            camera.formats = Some(
                bevy_zeroverse_capture::formats::CameraFormatPolicy::PerCamera {
                    extents: bank.clone(),
                },
            );
        }
        if let Some(formats) = &camera.formats {
            formats.max_plane_bytes(request.cameras)?;
        }
        Ok(Self {
            clutter: crate::scene::procedural_indoor::items::distribution::ClutterSettings::parse(
                request.clutter.as_deref().unwrap_or("{}"),
            )?,
            appearance: crate::app::dynamics::appearance(
                request.dynamic_scene,
                request.appearance.as_deref(),
            )?,
            motion: crate::app::dynamics::human(request.dynamic_scene, request.motion.as_deref())?
                .map(|policy| policy.for_room_duration(camera.duration_seconds))
                .transpose()?,
            camera,
            indoor_motion: crate::app::dynamics::objects(
                request.dynamic_scene,
                request.indoor_motion.as_deref(),
                request.motion.as_deref(),
            )?,
        })
    }
}

pub(super) fn failure(seed: u64, stage: &str, error: CaptureError) -> CaptureError {
    match error {
        // Keep existing construction categories and diagnostics unchanged.
        CaptureError::Rejected { .. } => error,
        CaptureError::Failed(reason) => CaptureError::rejected(
            seed,
            SceneRejectionKind::PlacementClearance,
            format!("generated scene {stage} rejected for seed {seed}: {reason}"),
        ),
    }
}

pub(super) fn validate(scene: &IndoorManifest) -> Result<(), CaptureError> {
    validation::validate_prepared_layout(scene)
        .map_err(|error| failure(scene.seed, "validation", error))
}

/// The worker and local paths call the identical seed-local oracle. Only owned
/// manifest data crosses the browser boundary. GPU and Bevy handles stay local.
#[cfg_attr(
    any(test, target_arch = "wasm32"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub(super) struct Plan {
    pub scene: IndoorManifest,
    pub late_rig: Option<rig::RigRequest>,
    pub moving_humans: Vec<usize>,
    pub model_motion: Option<String>,
    pub layout_seconds: f64,
    pub cameras_seconds: f64,
    pub validation_seconds: f64,
    pub motion_planning_seconds: f64,
}
pub(super) fn plan(request: &Request) -> Result<Plan, CaptureError> {
    // Configuration is external to the sampled room. Validate it before the
    // seed-local boundary; invalid configuration must not consume every seed.
    let inputs = Inputs::parse(request)?;
    let started = bevy::platform::time::Instant::now();
    let scene = IndoorManifest::generate_with_clutter(
        request.seed,
        request.layout,
        f32::from_bits(request.density),
        0,
        f32::from_bits(request.humans),
        inputs.clutter,
    )
    .map_err(|error| failure(request.seed, "layout", error.into()))?;
    plan_furnished(request, inputs, scene, started, validate)
}

// Both current captures and the original fitted-room regression fixtures
// stage occupants, fit motion and solve the requested rig through this path.
fn plan_furnished(
    request: &Request,
    inputs: Inputs,
    mut scene: IndoorManifest,
    started: bevy::platform::time::Instant,
    validate: fn(&IndoorManifest) -> Result<(), CaptureError>,
) -> Result<Plan, CaptureError> {
    if request.quality.diffuse_gi() && request.gi_enabled {
        request.gi.validate_room(&scene)?;
    }
    if let Some(appearance) = inputs.appearance {
        scene
            .apply_appearance(appearance)
            .map_err(|error| failure(request.seed, "appearance", error.into()))?;
    }
    let layout_seconds = started.elapsed().as_secs_f64();
    let staging_seconds = if let Some(policy) = &inputs.motion {
        let started = bevy::platform::time::Instant::now();
        match policy.engine {
            crate::human_motion::HumanMotionEngine::Ardy => {
                crate::human_motion::planning::stage_walkers(&mut scene, policy);
            }
            crate::human_motion::HumanMotionEngine::Procedural => {
                humans::activity::fast::stage(&mut scene, policy);
            }
        }
        started.elapsed().as_secs_f64()
    } else {
        0.
    };
    let started = bevy::platform::time::Instant::now();
    if request.rotation {
        scene.world_yaw = layout::stream(request.seed, 11).random_range(0.0..std::f32::consts::TAU);
    }
    let model_policy = inputs
        .motion
        .as_ref()
        .filter(|p| p.engine == crate::human_motion::HumanMotionEngine::Ardy);
    let moving_humans = if let Some(config) = model_policy {
        if inputs.indoor_motion.is_none() {
            crate::human_motion::planning::reserve_model_routes(&mut scene, config)
                .map_err(|e| failure(request.seed, "motion planning", e.into()))?
        } else {
            crate::human_motion::planning::plan(&scene, config)
                .map_err(|error| failure(request.seed, "motion planning", error.into()))?
                .0
                .into_iter()
                .map(|p| p.actor_id)
                .collect()
        }
    } else {
        Vec::new()
    };
    if let Some(config) = inputs.indoor_motion {
        scene.indoor_motion =
            Some(crate::scene::procedural_indoor::motion::IndoorMotionReport::new(config));
    }
    if let Some(policy) = inputs
        .motion
        .as_ref()
        .filter(|p| p.engine == crate::human_motion::HumanMotionEngine::Procedural)
    {
        humans::activity::fast::select(&mut scene, policy);
    } else {
        humans::activity::select(&mut scene, &moving_humans, inputs.motion.as_ref());
    }
    let motion_planning_seconds = staging_seconds + started.elapsed().as_secs_f64();
    let rig = rig::RigRequest {
        count: request.cameras,
        settings: inputs.camera,
        aspect: f32::from_bits(request.aspect),
    };
    // Static rooms already have their final physical occupancy and can reject a
    // rig before mesh construction. Dynamic rooms need the fitted skin and joints.
    let needs_fitting = scene.indoor_motion.is_some()
        || !scene.supported_activities.is_empty()
        || scene
            .fast_human_motion
            .as_ref()
            .is_some_and(|f| !f.actors.is_empty());
    let started = bevy::platform::time::Instant::now();
    let late_rig = if needs_fitting {
        scene.model_motion_space = None; // Refit model corridors to admitted world motion.
        Some(rig)
    } else {
        if let Err(error) = rig.sample(&mut scene) {
            if matches!(error, CaptureError::Rejected { .. }) {
                validate(&scene)?;
            }
            return Err(error);
        }
        None
    };
    let cameras_seconds = started.elapsed().as_secs_f64();
    let started = bevy::platform::time::Instant::now();
    validate(&scene)?;
    let validation_seconds = started.elapsed().as_secs_f64();
    Ok(Plan {
        scene,
        moving_humans,
        late_rig,
        model_motion: model_policy
            .map(|p| serde_json::to_string(p).expect("validated human motion policy")),
        layout_seconds,
        cameras_seconds,
        validation_seconds,
        motion_planning_seconds,
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod performance;

#[cfg(test)]
mod camera_recovery;
#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ZeroverseSceneSettings {
        ZeroverseSceneSettings {
            num_cameras: 3,
            ..default()
        }
    }

    #[test]
    fn dynamic_scene_prepares_the_same_room_as_its_explicit_policies() {
        let dynamic = BevyZeroverseConfig {
            dynamic_scene: true,
            indoor_layout: layout::IndoorLayout::OpenOffice,
            indoor_human_density: 0.85,
            ..default()
        };
        let request =
            |config: &BevyZeroverseConfig| Request::new(93000, config, &settings(), default());
        let actual = plan(&request(&dynamic)).unwrap();
        let explicit = BevyZeroverseConfig {
            dynamic_scene: false,
            human_motion: Some(
                serde_json::to_string(&dynamic.effective_human_motion().unwrap().unwrap()).unwrap(),
            ),
            indoor_motion: Some(
                serde_json::to_string(&dynamic.effective_indoor_motion().unwrap().unwrap())
                    .unwrap(),
            ),
            indoor_appearance: Some(
                serde_json::to_string(&dynamic.effective_indoor_appearance().unwrap().unwrap())
                    .unwrap(),
            ),
            ..dynamic.clone()
        };
        let reference = plan(&request(&explicit)).unwrap();
        assert_eq!(actual.scene, reference.scene);
        assert_eq!(actual.moving_humans, reference.moving_humans);
        assert!(actual.model_motion.is_none());
        assert!(!actual
            .scene
            .fast_human_motion
            .as_ref()
            .unwrap()
            .selected
            .is_empty());

        let still = plan(&request(&BevyZeroverseConfig {
            dynamic_scene: false,
            ..dynamic.clone()
        }))
        .unwrap();
        assert!(still.scene.fast_human_motion.is_none() && still.scene.indoor_motion.is_none());
        let objects_only = plan(&request(&BevyZeroverseConfig {
            human_motion: Some("false".into()),
            indoor_motion: Some(r#"{"supported_person_fraction":1}"#.into()),
            ..dynamic
        }))
        .unwrap();
        assert!(!objects_only.scene.humans.is_empty());
        assert!(
            objects_only.scene.fast_human_motion.is_none()
                && objects_only.scene.supported_activities.is_empty()
        );
        assert_eq!(
            objects_only
                .scene
                .indoor_motion
                .unwrap()
                .policy
                .supported_person_fraction,
            0.
        );
    }

    #[test]
    fn human_motion_single_camera_solve_matches_restaging_a_furnished_room() {
        use crate::human_motion::planning;
        let args = BevyZeroverseConfig {
            indoor_layout: layout::IndoorLayout::Hallway,
            indoor_density: 0.4,
            indoor_human_density: 0.8,
            indoor_camera: Some(r#"{"motion_fraction":0}"#.into()),
            human_motion: Some(
                r#"{"frames":240,"fraction":1,"locomotion_fraction":1,"max_actors":1}"#.into(),
            ),
            ..default()
        };
        let mut request = Request::new(120, &args, &settings(), default());
        request.aspect = 1.6f32.to_bits();
        request.rotation = false;
        let actual = plan(&request).unwrap();
        let inputs = Inputs::parse(&request).unwrap();
        let policy = inputs.motion.unwrap();
        let mut room = IndoorManifest::generate_with_clutter(
            120,
            args.indoor_layout,
            args.indoor_density,
            0,
            args.indoor_human_density,
            inputs.clutter,
        )
        .unwrap();
        room.resample_cameras_typed(request.cameras, inputs.camera, 1.6)
            .unwrap();
        let initial = room.humans.clone();
        planning::prepare_scene(&mut room, &policy).unwrap();
        assert_ne!(initial, room.humans);
        assert_eq!(actual.scene, room);
        let (plans, _) = planning::plan(&room, &policy).unwrap();
        assert!(!plans.is_empty());
        assert_eq!(
            actual.moving_humans,
            plans.iter().map(|p| p.actor_id).collect::<Vec<_>>()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn invalid_active_irradiance_settings_fail_before_scene_generation() {
        let mut request = Request::new(614440199, &default(), &settings(), default());
        request.gi_gpu = true;
        for (spacing, rays, bounces) in [
            (0.0, 256, 3),
            (f32::NAN, 256, 3),
            (0.85, 15, 3),
            (0.85, 65_537, 3),
            (0.85, 256, 33),
        ] {
            request.gi.spacing = spacing;
            request.gi.rays_per_probe = rays;
            request.gi.diffuse_bounces = bounces;
            assert!(matches!(plan(&request), Err(CaptureError::Failed(_))));
        }
        request.gi_gpu = false;
        request.gi.rays_per_probe = u32::MAX;
        request.gi.diffuse_bounces = 3;
        assert!(matches!(plan(&request), Err(CaptureError::Failed(_))));
        request.gi_enabled = false;
        assert!(Inputs::parse(&request).is_ok());
        request.gi_enabled = true;
        request.quality = IndoorQuality::Portable;
        assert!(Inputs::parse(&request).is_ok());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oversized_gym_irradiance_grid_returns_a_configuration_error() {
        let mut request = Request::new(400, &default(), &settings(), default());
        request.layout = layout::IndoorLayout::Gymnasium;
        request.gi.spacing = 0.2;
        let Err(CaptureError::Failed(error)) = plan(&request) else {
            panic!("an oversized irradiance volume must fail the request");
        };
        assert!(error.contains("100000-probe budget"), "{error}");
    }

    #[test]
    fn studio_worker_wire_preserves_full_seed_camera_poses_and_typed_errors() {
        let mut key = Request::new((1u64 << 60) + 9, &default(), &settings(), default());
        key.humans = 0.5f32.to_bits();
        key.indoor_motion = Some("{}".into());
        let bytes = rmp_serde::to_vec_named(&key).unwrap();
        let received: Request = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(received, key);
        let original = plan(&received).unwrap();
        let bytes = rmp_serde::to_vec_named(&Ok::<_, CaptureError>(&original)).unwrap();
        let restored: Result<Plan, CaptureError> = rmp_serde::from_slice(&bytes).unwrap();
        let restored = restored.unwrap();
        assert_eq!(original.scene, restored.scene);
        assert_eq!(original.moving_humans, restored.moving_humans);
        // A dynamic plan has no cameras until the second worker request.
        let mut local = original.scene;
        let remote_rig = restored.late_rig.unwrap();
        let payload = rmp_serde::to_vec_named(&(remote_rig, restored.scene)).unwrap();
        let (rig, mut remote): (rig::RigRequest, IndoorManifest) =
            rmp_serde::from_slice(&payload).unwrap();
        assert!(remote.cameras.is_empty());
        original.late_rig.unwrap().sample(&mut local).unwrap();
        rig.solve(&mut remote).unwrap();
        let payload = rmp_serde::to_vec_named(&remote.cameras).unwrap();
        let cameras: Vec<layout::IndoorCamera> = rmp_serde::from_slice(&payload).unwrap();
        assert_eq!(cameras.len(), key.cameras);
        assert_eq!(cameras, local.cameras);
        let error = CaptureError::rejected(
            key.seed,
            SceneRejectionKind::CameraPlacement,
            "camera".into(),
        );
        let bytes = rmp_serde::to_vec_named(&Err::<Plan, _>(&error)).unwrap();
        let decoded: Result<Plan, CaptureError> = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded.err(), Some(error));
    }
    #[test]
    fn generated_validation_is_seed_local_but_direct_manifest_validation_is_not() {
        // This historical failure now validates after the upstream scene update.
        let scene = IndoorManifest::generate_with_humans(
            66242909,
            layout::IndoorLayout::Mixed,
            0.65,
            0,
            0.,
        )
        .unwrap();
        validation::validate_prepared_layout(&scene).unwrap();
        validate(&scene).unwrap();
        // Deterministically invalid generated data must still be rejected, while
        // direct validation of loaded manifests remains a fatal integrity error.
        let mut invalid = scene.clone();
        invalid.objects[0].position.x = f32::NAN;
        assert!(matches!(
            validation::validate_prepared_layout(&invalid),
            Err(CaptureError::Failed(_))
        ));
        match validate(&invalid).unwrap_err() {
            CaptureError::Rejected {
                rejection,
                retired: false,
            } => {
                assert_eq!(rejection.seed, 66242909);
                assert_eq!(rejection.kind, SceneRejectionKind::PlacementClearance);
            }
            other => panic!("wrong recovery boundary: {other:?}"),
        }
        // Future geometric validation messages are not a growing string allowlist.
        let mut scene = IndoorManifest::generate_with_humans(
            65538610,
            layout::IndoorLayout::Mixed,
            0.65,
            0,
            0.,
        )
        .unwrap();
        scene.objects[0].position.x = f32::NAN;
        assert!(validate(&scene).is_err()); // never accept an invalid scene
        assert!(matches!(
            validate(&scene),
            Err(CaptureError::Rejected { .. })
        ));
        assert!(matches!(
            validation::validate_prepared_layout(&scene),
            Err(CaptureError::Failed(_))
        ));
    }

    #[test]
    fn malformed_external_configuration_is_not_a_seed_rejection() {
        let base = Request::new(66242909, &default(), &settings(), default());
        Inputs::parse(&base).unwrap();
        for field in 0..9 {
            let mut request = base.clone();
            match field {
                0 => request.density = f32::NAN.to_bits(),
                1 => request.humans = (-1_f32).to_bits(),
                2 => request.aspect = 0_f32.to_bits(),
                3 => request.cameras = 257,
                4 => request.camera = Some("not json".into()),
                5 => request.appearance = Some("not json".into()),
                6 => request.motion = Some("not json".into()),
                7 => request.clutter = Some("not json".into()),
                _ => request.indoor_motion = Some("not json".into()),
            }
            assert!(matches!(
                Inputs::parse(&request),
                Err(CaptureError::Failed(_))
            ));
        }
    }

    fn assert_fatal(request: Request) {
        // Exercise the real entry point, not only the parser. An invalid setting
        // must fail before generating geometry, even with a valid scene seed.
        let error = bevy::tasks::block_on(request.prepare(
            StagedAssets::new(&Assets::<Image>::default()),
            StagedAssets::new(&Assets::<StandardMaterial>::default()),
            StagedAssets::new(&Assets::<Mesh>::default()),
        ))
        .err()
        .expect("invalid configuration was accepted");
        assert!(matches!(error, CaptureError::Failed(_)), "{error:?}");
    }

    #[test]
    fn invalid_external_ranges_fail_before_generating_a_room() {
        let base = Request::new(66242909, &default(), &settings(), default());
        Inputs::parse(&base).unwrap();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            for humans in [false, true] {
                let mut request = base.clone();
                if humans {
                    request.humans = value.to_bits();
                } else {
                    request.density = value.to_bits();
                }
                assert_fatal(request);
            }
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1., 0.] {
            assert_fatal(Request {
                aspect: value.to_bits(),
                ..base.clone()
            });
        }
        for count in [0, 257, usize::MAX] {
            let settings = ZeroverseSceneSettings {
                num_cameras: count,
                ..default()
            };
            let args = BevyZeroverseConfig {
                headless: true,
                ..default()
            };
            assert_fatal(Request::new(base.seed, &args, &settings, default()));
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0., -1.] {
            for width in [false, true] {
                let mut args = BevyZeroverseConfig::default();
                if width {
                    args.width = value;
                } else {
                    args.height = value;
                }
                assert_fatal(Request::new(base.seed, &args, &settings(), default()));
            }
        }
        for field in 0..5 {
            for json in [
                "not json",
                r#"{"unknown_setting":1}"#,
                match field {
                    0 => r#"{"probability":1.1}"#,
                    1 => r#"{"illumination_scale":0.0}"#,
                    2 => r#"{"motion_fraction":-0.1}"#,
                    3 => r#"{"diffusion_steps":0}"#,
                    _ => r#"{"chair_fraction":1.1}"#,
                },
            ] {
                let mut request = base.clone();
                let slot = match field {
                    0 => &mut request.clutter,
                    1 => &mut request.appearance,
                    2 => &mut request.camera,
                    3 => &mut request.motion,
                    _ => &mut request.indoor_motion,
                };
                *slot = Some(json.into());
                assert_fatal(request);
            }
        }
    }

    #[test]
    fn editor_without_capture_views_keeps_its_reference_camera() {
        let request = Request::new(66242909, &default(), &default(), default());
        assert_eq!(request.cameras, 1);
        Inputs::parse(&request).unwrap();
    }

    #[test]
    fn existing_rejection_categories_and_retirement_are_preserved() {
        for kind in [
            SceneRejectionKind::CameraPlacement,
            SceneRejectionKind::PlacementClearance,
            SceneRejectionKind::MissingProgramAnchor,
            SceneRejectionKind::InsufficientProgramCapacity,
        ] {
            for retired in [false, true] {
                let mut error = CaptureError::rejected(17, kind, "original diagnostic".into());
                if let CaptureError::Rejected { retired: state, .. } = &mut error {
                    *state = retired;
                }
                assert_eq!(failure(99, "validation", error.clone()), error);
            }
        }
    }

    #[test]
    fn generated_failures_keep_seed_stage_and_full_diagnostic() {
        for stage in [
            "layout",
            "appearance",
            "camera placement",
            "validation",
            "motion preparation",
            "motion planning",
        ] {
            let reason = "new geometric invariant: object 19 intersects object 7";
            let raw = CaptureError::from(reason);
            assert!(matches!(raw, CaptureError::Failed(_)));
            let error = failure(42, stage, raw);
            assert!(
                matches!(&error, CaptureError::Rejected { rejection, retired: false }
                if rejection.seed == 42 && rejection.kind == SceneRejectionKind::PlacementClearance
                    && rejection.reason.contains(stage) && rejection.reason.contains(reason))
            );
            let wire = serde_json::to_string(&error).unwrap();
            assert_eq!(error, serde_json::from_str(&wire).unwrap());
        }
    }

    #[test]
    fn scene_specific_motion_failure_is_rejected_after_valid_external_settings() {
        let args = BevyZeroverseConfig {
            indoor_human_density: 0.,
            human_motion: Some(r#"{"trajectories":[{"actor_id":999,"prompt":"walking","waypoints":[{"frame":0,"position":[0,0,0]},{"frame":40,"position":[0,0,1]}]}]}"#.into()),
            ..default()
        };
        let request = Request::new(66242909, &args, &settings(), default());
        Inputs::parse(&request).unwrap();
        let error = bevy::tasks::block_on(request.prepare(
            StagedAssets::new(&Assets::<Image>::default()),
            StagedAssets::new(&Assets::<StandardMaterial>::default()),
            StagedAssets::new(&Assets::<Mesh>::default()),
        ))
        .err()
        .expect("a missing motion actor must not be accepted");
        assert!(
            matches!(&error, CaptureError::Rejected { rejection, retired: false }
            if rejection.seed == 66242909 && rejection.kind == SceneRejectionKind::PlacementClearance
                && rejection.reason.contains("motion planning")
                && rejection.reason.contains("actor 999 does not exist")),
            "{error:?}"
        );
    }
}
