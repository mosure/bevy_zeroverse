//! Small reproducible portrait/contact-sheet capture for human appearance review.
//! cargo run --example review_humans --features human_motion -- out/human_review
//! Add --standing after the output directory to review the same wardrobes upright.
//! --fit-review stages short, muscular bodies across all six garment cuts.
//! --beard-review cycles through the five fitted short facial-hair cuts.
//! --portraits-only --people 4 captures just the four face views.
//! --hair-views captures front, profile and rear with anatomical framing.
//! Add --hair-start to cycle from a specific cut on the same seeded wearers.
//! --size sets the square output size (default 640).
use bevy::prelude::*;
use bevy_zeroverse::{
    app::BevyZeroverseConfig,
    camera::{
        ExtrinsicsSampler, ExtrinsicsSamplerType, LookingAtSampler, PerspectiveSampler,
        TrajectorySampler, ZeroverseCamera,
    },
    headless::{create_app, setup_globals, try_update_capture},
    render::RenderMode,
    sample::{CaptureFailure, CaptureReadiness, SamplerState, StartupDelay},
    scene::{
        procedural_indoor::{
            humans,
            layout::{IndoorLayout, IndoorManifest},
            materials::IndoorMaterials,
        },
        SceneAabbNode, ZeroverseSceneRoot, ZeroverseSceneType,
    },
};
use std::time::{Duration, Instant};

fn main() {
    std::env::set_var("BEVY_ASSET_ROOT", env!("CARGO_MANIFEST_DIR"));
    setup_globals(None);
    let output =
        std::path::PathBuf::from(std::env::args().nth(1).unwrap_or("out/human_review".into()));
    std::fs::create_dir_all(&output).unwrap();
    let args: Vec<_> = std::env::args().collect();
    let size: u32 = args
        .windows(2)
        .find(|p| p[0] == "--size")
        .map_or(640, |p| p[1].parse().expect("--size integer"));
    assert!((64..=1024).contains(&size), "--size must be in 64..=1024");
    let first_seed: u64 = args
        .windows(2)
        .find(|p| p[0] == "--seed")
        .map_or(0, |p| p[1].parse().expect("--seed integer"));
    let hair_start: u8 = args
        .windows(2)
        .find(|p| p[0] == "--hair-start")
        .map_or(0, |p| p[1].parse().expect("--hair-start integer"));
    let hair_review = args.iter().any(|p| p == "--hair-start");
    let hair_views = args.iter().any(|p| p == "--hair-views");
    let body_review = args.iter().any(|p| p == "--body-review");
    let fit_review = args.iter().any(|p| p == "--fit-review");
    std::fs::write(
        output.join("provenance.json"),
        serde_json::to_vec_pretty(&bevy_zeroverse::provenance::capture_provenance()).unwrap(),
    )
    .unwrap();
    let mut scene =
        IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.35, 0, 1.0).unwrap();
    scene.humans.clear();
    let portraits_only = args.iter().any(|p| p == "--portraits-only");
    let people: usize = args
        .windows(2)
        .find(|p| p[0] == "--people")
        .map_or(8, |p| p[1].parse().expect("--people integer"));
    assert!((1..=8).contains(&people), "--people must be in 1..=8");
    for seed in 0..people as u64 {
        let first = if body_review || fit_review || args.iter().any(|a| a == "--same-person") {
            first_seed
        } else {
            first_seed.wrapping_add(seed)
        };
        let mut h = (0..64)
            .find_map(|i| {
                IndoorManifest::generate_with_humans(
                    first.wrapping_add(i),
                    IndoorLayout::Mixed,
                    0.35,
                    0,
                    1.,
                )
                .ok()?
                .humans
                .into_iter()
                .next()
            })
            .expect("portrait cohort contains an occupied room");
        if std::env::args().any(|a| a == "--standing") {
            h.pose = humans::HumanPoseKind::StandingRelaxed;
            let program = humans::poses::PoseProgram::sample(h.seed, h.pose);
            h.joints = program.solve(h.stature, h.build, h.shoulder_width, false);
            h.pose_program = Some(program);
        }
        h.position = Vec3::new(
            seed as f32
                * if body_review || fit_review || hair_views {
                    3.0
                } else {
                    1.5
                },
            0.0,
            0.0,
        );
        h.yaw = 0.0;
        if !hair_views {
            h.glasses = seed % 2 == 0;
        }
        if hair_review || !hair_views {
            let styles = humans::hair::HairStyle::ALL;
            h.set_hairstyle(styles[(hair_start as usize + seed as usize) % styles.len()]);
        }
        if args.iter().any(|a| a == "--female") {
            h.appearance.as_mut().unwrap().body_gender = Some(0.95);
        }
        if args.iter().any(|a| a == "--beard-review") {
            let appearance = h.appearance.as_mut().unwrap();
            appearance.body_gender = Some(0.05);
            appearance.face.stubble = 1.0;
            use humans::grooming::{FacialGroom, FacialHairStyle::*};
            appearance.face.groom = Some(FacialGroom {
                style: [Stubble, Boxed, Goatee, Moustache, Chinstrap][seed as usize % 5],
                ..FacialGroom::sample(h.seed)
            });
        }
        if body_review {
            // Same wardrobe/pose/pigments and fixed full-body cameras: compare
            // dimensions without hiding differences through per-person zoom.
            h.stature = if seed & 1 == 0 { 1.50 } else { 1.95 };
            h.build = if seed & 2 == 0 { 0.82 } else { 1.22 };
            h.shoulder_width = humans::morphology::shoulder_span(h.stature, h.build, 0.37);
            let a = h.appearance.as_mut().unwrap();
            a.body_program = Some(humans::morphology::BodyProgram {
                gender: if seed & 4 == 0 { 0.05 } else { 0.95 },
                age: 0.70,
                muscle: 0.5,
                proportions: 0.5,
            });
            h.hairstyle = humans::hair::HairStyle::Bald as u8;
            h.glasses = false;
            h.outfit = humans::HumanOutfit::Tee;
            h.pose = humans::HumanPoseKind::StandingRelaxed;
            let program = humans::poses::PoseProgram::sample(h.seed, h.pose);
            h.joints = program.solve(h.stature, h.build, h.shoulder_width, false);
            h.pose_program = Some(program);
        }
        if fit_review {
            h.stature = 1.50;
            h.build = 1.22;
            h.shoulder_width = humans::morphology::shoulder_span(h.stature, h.build, 0.37);
            h.appearance.as_mut().unwrap().body_program = Some(humans::morphology::BodyProgram {
                gender: if seed < 6 { 0.05 } else { 0.95 },
                age: 0.70,
                muscle: 0.88,
                proportions: 0.5,
            });
            h.hairstyle = humans::hair::HairStyle::Bald as u8;
            h.glasses = false;
            h.outfit = [
                humans::HumanOutfit::Shirt,
                humans::HumanOutfit::Knitwear,
                humans::HumanOutfit::Blazer,
                humans::HumanOutfit::Tee,
                humans::HumanOutfit::Polo,
                humans::HumanOutfit::Cardigan,
            ][seed as usize % 6];
            h.pose = humans::HumanPoseKind::StandingRelaxed;
            let program = humans::poses::PoseProgram::sample(h.seed, h.pose);
            h.joints = program.solve(h.stature, h.build, h.shoulder_width, false);
            h.pose_program = Some(program);
        }
        h.id = seed as usize;
        scene.humans.push(h);
    }
    std::fs::write(
        output.join("people.json"),
        serde_json::to_vec_pretty(&scene.humans).unwrap(),
    )
    .unwrap();
    let mut app = create_app(
        None,
        Some(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::Custom,
            initialize_scene: false,
            headless: true,
            editor: false,
            gizmos: false,
            keybinds: false,
            image_copiers: true,
            num_cameras: people
                * if hair_views {
                    3
                } else if portraits_only {
                    1
                } else {
                    4
                },
            width: size as f32,
            height: size as f32,
            render_modes: vec![RenderMode::Color, RenderMode::Semantic],
            playback_steps: 1,
            ..default()
        }),
        false,
    );
    let mesh_report = output.join("hair-mesh.json");
    if hair_views {
        app.insert_resource(bevy::light::GlobalAmbientLight {
            brightness: 18.,
            ..default()
        });
        app.insert_resource(ClearColor(Color::srgb(0.22, 0.24, 0.25)));
    }
    app.add_systems(
        Startup,
        move |mut commands: Commands,
              mut meshes: ResMut<Assets<Mesh>>,
              mut images: ResMut<Assets<Image>>,
              mut materials: ResMut<Assets<StandardMaterial>>| {
            let set = IndoorMaterials::build_for_parts(&scene, &mut *images, &mut *materials, []);
            let root = commands
                .spawn((
                    ZeroverseSceneRoot,
                    SceneAabbNode,
                    Transform::IDENTITY,
                    Visibility::default(),
                ))
                .id();
            humans::spawn_people(
                &scene,
                root,
                &mut commands,
                &mut meshes,
                &mut materials,
                &set,
            );
            commands.spawn((
                DirectionalLight {
                    illuminance: if hair_views { 320. } else { 850. },
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::from_xyz(-3.0, 6.0, -5.0).looking_at(Vec3::ZERO, Vec3::Y),
            ));
            commands.spawn((
                DirectionalLight {
                    illuminance: if hair_views { 80. } else { 250. },
                    shadow_maps_enabled: false,
                    ..default()
                },
                Transform::from_xyz(5.0, 2.0, -1.0).looking_at(Vec3::ZERO, Vec3::Y),
            ));
            let mut counts = Vec::new();
            for (index, h) in scene.humans.iter().enumerate() {
                let dressed = humans::build_human(h);
                if hair_views {
                    // Anatomical framing keeps the cameras identical when a
                    // geometry revision changes the silhouette of the same cut.
                    let eyes = &dressed.parts[&humans::HumanSurface::Eye].positions;
                    let eye =
                        eyes.iter().map(|&p| Vec3::from_array(p)).sum::<Vec3>() / eyes.len() as f32;
                    let cut = humans::hair::HairStyle::from_id(h.hairstyle).unwrap();
                    let hair = dressed.parts.get(&humans::HumanSurface::Hair);
                    counts.push(serde_json::json!({
                        "seed": h.seed, "style": cut, "vertices": hair.map_or(0, |g| g.positions.len()),
                        "triangles": hair.map_or(0, |g| g.indices.len() / 3),
                    }));
                    let drop = if cut.falls()
                        && !matches!(
                            cut,
                            humans::hair::HairStyle::Bob | humans::hair::HairStyle::AsymmetricBob
                        ) {
                        h.appearance.as_ref().unwrap().hair_program.drop_m
                    } else {
                        0.04
                    };
                    let target = h.transform().transform_point(eye)
                        + dressed.local_head_rotation * Vec3::new(0., 0.03, 0.065)
                        - Vec3::Y * (drop * 0.42);
                    let distance = (0.39 + drop * 0.94) / (2. * 16_f32.to_radians().tan());
                    for (angle, view) in [
                        Vec3::new(0.12, 0.03, -1.),
                        Vec3::new(1., 0.06, -0.08),
                        Vec3::new(-0.16, 0.12, 1.),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let from =
                            target + dressed.local_head_rotation * view.normalize() * distance;
                        commands.spawn((
                            bevy_zeroverse::camera::CaptureCameraIndex(angle * people + index),
                            ZeroverseCamera {
                                perspective_sampler: PerspectiveSampler::exact(32.0),
                                trajectory: TrajectorySampler::Static {
                                    start: ExtrinsicsSampler {
                                        looking_at: LookingAtSampler::Exact(target),
                                        position: ExtrinsicsSamplerType::Transform(
                                            Transform::from_translation(from),
                                        ),
                                        ..default()
                                    },
                                },
                                ..default()
                            },
                            bevy::light::EnvironmentMapLight {
                                // The environment maps already store luminance in cd/m².
                                intensity: 0.32,
                                ..set.environment.clone()
                            },
                            ChildOf(root),
                        ));
                    }
                    continue;
                }
                let hair_points: Vec<_> = dressed
                    .parts
                    .get(&humans::HumanSurface::Hair)
                    .into_iter()
                    .flat_map(|g| &g.positions)
                    .map(|p| Vec3::from_array(*p))
                    .collect();
                let (hair_lo, hair_hi) = if hair_points.is_empty() {
                    (
                        h.joints[4] - Vec3::splat(0.13),
                        h.joints[4] + Vec3::splat(0.13),
                    )
                } else {
                    hair_points.iter().copied().fold(
                        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), p| (lo.min(p), hi.max(p)),
                    )
                };
                let hair_target = h.position + (hair_lo + hair_hi) * 0.5;
                let hair_distance =
                    (hair_hi - hair_lo).length() * 0.5 / 16_f32.to_radians().sin() * 1.12;
                for &full_body in if portraits_only {
                    &[false][..]
                } else {
                    &[false, true][..]
                } {
                    let target = if full_body {
                        h.position
                            + if body_review || fit_review {
                                Vec3::Y
                            } else {
                                (h.joints[0] + h.joints[2]) * 0.5
                            }
                    } else {
                        h.position + h.joints[4] + Vec3::Y * 0.025
                    };
                    let mut from = target
                        + Vec3::new(
                            0.05,
                            0.025,
                            if full_body && (body_review || fit_review) {
                                -4.3
                            } else if full_body {
                                -3.7
                            } else {
                                -0.72
                            },
                        );
                    let target = if hair_review && !full_body {
                        from =
                            hair_target + Vec3::new(0.02, 0.015, -1.).normalize() * hair_distance;
                        hair_target
                    } else {
                        target
                    };
                    commands.spawn((
                        bevy_zeroverse::camera::CaptureCameraIndex(
                            index + if full_body { people } else { 0 },
                        ),
                        ZeroverseCamera {
                            perspective_sampler: PerspectiveSampler::exact(32.0),
                            trajectory: TrajectorySampler::Static {
                                start: ExtrinsicsSampler {
                                    looking_at: LookingAtSampler::Exact(target),
                                    position: ExtrinsicsSamplerType::Transform(
                                        Transform::from_translation(from),
                                    ),
                                    ..default()
                                },
                            },
                            ..default()
                        },
                        set.environment.clone(),
                        ChildOf(root),
                    ));
                }
                if portraits_only {
                    continue;
                }
                let (lo, hi) = dressed
                    .parts
                    .iter()
                    .filter(|(s, _)| {
                        matches!(
                            s,
                            humans::HumanSurface::Shoes
                                | humans::HumanSurface::Sole
                                | humans::HumanSurface::ShoeDetail
                        )
                    })
                    .flat_map(|(_, g)| &g.positions)
                    .map(|p| Vec3::from_array(*p))
                    .fold(
                        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), p| (lo.min(p), hi.max(p)),
                    );
                let target = h.position + (lo + hi) * 0.5;
                let radius = (hi - lo).length() * 0.5;
                let distance = radius / 21_f32.to_radians().sin() * 1.12;
                let from = target + Vec3::new(0.25, 0.22, -1.).normalize() * distance;
                commands.spawn((
                    bevy_zeroverse::camera::CaptureCameraIndex(people * 2 + index),
                    ZeroverseCamera {
                        perspective_sampler: PerspectiveSampler::exact(42.0),
                        trajectory: TrajectorySampler::Static {
                            start: ExtrinsicsSampler {
                                looking_at: LookingAtSampler::Exact(target),
                                position: ExtrinsicsSamplerType::Transform(
                                    Transform::from_translation(from),
                                ),
                                ..default()
                            },
                        },
                        ..default()
                    },
                    set.environment.clone(),
                    ChildOf(root),
                ));
                {
                    let target = hair_target;
                    commands.spawn((
                        bevy_zeroverse::camera::CaptureCameraIndex(people * 3 + index),
                        ZeroverseCamera {
                            perspective_sampler: PerspectiveSampler::exact(32.0),
                            trajectory: TrajectorySampler::Static {
                                start: ExtrinsicsSampler {
                                    looking_at: LookingAtSampler::Exact(target),
                                    position: ExtrinsicsSamplerType::Transform(
                                        Transform::from_translation(
                                            target
                                                + Vec3::new(0.5, 0.04, 0.87).normalize()
                                                    * hair_distance,
                                        ),
                                    ),
                                    ..default()
                                },
                            },
                            ..default()
                        },
                        set.environment.clone(),
                        ChildOf(root),
                    ));
                }
            }
            if hair_views {
                std::fs::write(&mesh_report, serde_json::to_vec_pretty(&counts).unwrap()).unwrap();
            }
        },
    );
    app.finish();
    app.cleanup();
    app.insert_resource(StartupDelay {
        frames: 3,
        done: false,
    });
    app.insert_resource(SamplerState {
        enabled: true,
        regenerate_scene: false,
        render_modes: vec![RenderMode::Color, RenderMode::Semantic],
        warmup_frames: 3,
        frames: 3,
        timesteps: vec![],
        ..default()
    });
    let start = Instant::now();
    loop {
        try_update_capture(&mut app).expect("portrait renderer exited");
        if let Some(error) = &app.world().resource::<CaptureFailure>().0 {
            panic!("portrait capture failed: {error}");
        }
        assert!(
            start.elapsed() < Duration::from_secs(180),
            "portrait capture timed out: {:?}, {:?}, {:?}",
            app.world().resource::<CaptureReadiness>(),
            app.world().resource::<StartupDelay>(),
            app.world().resource::<SamplerState>()
        );
        if let Ok(sample) = bevy_zeroverse::io::channels::sample_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .try_recv()
        {
            assert_eq!(sample.object_obbs.len(), people);
            let mut cameras = Vec::new();
            for (i, view) in sample.views.iter().enumerate() {
                let values: &[f32] = bytemuck::cast_slice(&view.color);
                let rgb: Vec<u8> = values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| {
                        p[..3].iter().map(|v| {
                            let v = bevy_zeroverse::render::color::linear_to_srgb(*v);
                            (v.clamp(0.0, 1.0) * 255.0).round() as u8
                        })
                    })
                    .collect();
                image::RgbImage::from_raw(size, size, rgb)
                    .unwrap()
                    .save(output.join(format!(
                        "{}_{index}.png",
                        if hair_views {
                            ["front", "profile", "rear"][i / people]
                        } else if i < people {
                            "portrait"
                        } else if i < people * 2 {
                            "body"
                        } else if i < people * 3 {
                            "footwear"
                        } else {
                            "rear"
                        },
                        index = if i < people * 3 {
                            i % people
                        } else {
                            i - people * 3
                        }
                    )))
                    .unwrap();
                let semantics: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
                let person = bevy_zeroverse::render::semantic::SemanticLabel::Person
                    .color()
                    .to_linear()
                    .to_f32_array();
                let visible = semantics
                    .iter()
                    .filter(|p| (0..3).all(|axis| (p[axis] - person[axis]).abs() < 0.012))
                    .count();
                assert!(visible > 0, "no visible person in portrait {i}");
                cameras.push(serde_json::json!({
                    "world_from_view": view.world_from_view,
                    "calibration": view.calibration,
                    "person_pixels": visible
                }));
            }
            std::fs::write(
                output.join("cameras.json"),
                serde_json::to_vec_pretty(&cameras).unwrap(),
            )
            .unwrap();
            println!(
                "saved {} portraits; {} person boxes",
                sample.views.len(),
                sample.object_obbs.len()
            );
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}
