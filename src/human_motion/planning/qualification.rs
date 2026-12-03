//! Route sampling, timed clearance and opt-in qualification with the pinned motion model.
use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
#[ignore = "population measurements across clip durations"]
fn measure_human_routes_by_clip_duration() {
    let layouts = [
        IndoorLayout::Hallway,
        IndoorLayout::OpenOffice,
        IndoorLayout::Courtyard,
        IndoorLayout::Mixed,
        IndoorLayout::Conference,
        IndoorLayout::Gallery,
    ];
    for seed in 120..144 {
        let scene = IndoorManifest::generate_with_humans(
            seed,
            layouts[seed as usize % layouts.len()],
            0.6,
            2,
            0.85,
        )
        .unwrap();
        for frames in [80, 160, 480, 640, 1200] {
            let config = HumanMotionConfig {
                frames,
                fraction: 1.,
                max_actors: 2,
                ..Default::default()
            };
            let mut room = scene.clone();
            let stage = std::time::Instant::now();
            prepare_scene(&mut room, &config).unwrap();
            let stage_ms = stage.elapsed().as_secs_f64() * 1000.;
            let start = std::time::Instant::now();
            let (plans, rejected) = plan(&room, &config).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let routes: Vec<_> = plans.iter().map(|plan| {
                let points = &plan.request.waypoints;
                let origin = points[0].position.xz();
                let length: f32 = points.windows(2).map(|pair| pair[0].position.xz().distance(pair[1].position.xz())).sum();
                let extent = points.iter().map(|w| origin.distance(w.position.xz())).fold(0., f32::max);
                serde_json::json!({
                    "actor": plan.actor_id, "behavior": plan.behavior, "path_m": length,
                    "excursion_m": extent, "gait": plan.prompt_recipe.as_ref().is_some_and(|r| r.gait.is_some())
                })
            }).collect();
            eprintln!(
                "route_sample {}",
                serde_json::json!({"seed":seed,"layout":room.layout,"frames":frames,"people":room.humans.len(),"plans":routes,"rejected":rejected.len(),"plan_ms":ms,"stage_ms":stage_ms,"reasons":rejected})
            );
        }
    }
}

#[test]
fn travel_assignment_obeys_fraction_and_family_weights() {
    let mut policy = HumanMotionConfig::default();
    for fraction in [0., 0.25, 0.50, 0.85, 1.] {
        policy.locomotion_fraction = fraction;
        let count: usize = (0..512).map(|s| travel_count(s, &policy, 1)).sum();
        assert!(
            (count as f32 / 512. - fraction).abs() < 0.045,
            "{fraction}: {count}"
        );
        if fraction == 0. || fraction == 1. {
            assert_eq!(count, (fraction * 512.) as usize);
        }
    }
    policy.locomotion_fraction = 0.5;
    policy.prompt_sampling.locomotion = 0.;
    assert_eq!(travel_count(12, &policy, 16), 0);
    policy.prompt_sampling.locomotion = 1.;
    let low = policy.prompt_sampling.travel_share(0.5);
    policy.prompt_sampling.locomotion = 8.;
    assert!(low < 0.5 && policy.prompt_sampling.travel_share(0.5) > 0.5);
}

#[test]
fn a_long_walk_turns_inside_the_room_and_keeps_its_metric_interval() {
    let policy = HumanMotionConfig {
        frames: 480,
        fraction: 1.,
        max_actors: 1,
        locomotion_fraction: 1.,
        travel_distance_m: [16., 19.],
        ..Default::default()
    };
    let mut accepted = 0;
    for seed in 120..132 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::OpenOffice, 0.45, 2, 0.85)
                .unwrap();
        prepare_scene(&mut room, &policy).unwrap();
        let (plans, rejected) = plan(&room, &policy).unwrap();
        eprintln!(
            "long-route seed {seed}: {} people, {} planned, {rejected:?}",
            room.humans.len(),
            plans.len()
        );
        assert_eq!(plans.len() + rejected.len(), room.humans.len().min(1));
        for plan in plans {
            let recipe = plan.prompt_recipe.as_ref().unwrap();
            assert!(recipe.gait.is_some());
            let route = &plan.request.waypoints;
            assert!(crate::human_motion::navigation::walking_timing_fits(route));
            plan.request.validate().unwrap();
            assert_eq!((route[0].frame, route.last().unwrap().frame), (0, 479));
            let person = room.humans.iter().find(|p| p.id == plan.actor_id).unwrap();
            let obstacles = obstacles(&room, person.id, None);
            let mut length = 0.;
            for edge in route.windows(2) {
                length += edge[0].position.xz().distance(edge[1].position.xz());
                assert!(segment_clear(
                    edge[0].position,
                    edge[1].position,
                    person.stature,
                    travel::WALK_RADIUS,
                    &obstacles
                ));
            }
            assert!((15.999..=19.001).contains(&length), "{seed}: {length}");
            assert!((recipe.navigation.as_ref().unwrap().path_length_m - length).abs() < 0.002);
            accepted += 1;
        }
    }
    assert!(
        accepted >= 6,
        "only {accepted} rooms supplied a checked long walk"
    );
}

#[test]
fn a_long_take_samples_room_scale_walks_at_a_walking_pace() {
    let policy = HumanMotionConfig {
        frames: 1200,
        fraction: 1.,
        max_actors: 1,
        locomotion_fraction: 1.,
        sequence_fraction: 1.,
        ..Default::default()
    };
    let mut lengths = Vec::new();
    for seed in 120..128 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.4, 2, 0.8).unwrap();
        prepare_scene(&mut room, &policy).unwrap();
        for p in plan(&room, &policy).unwrap().0 {
            let r = p.prompt_recipe.unwrap();
            let length = r.navigation.as_ref().unwrap().path_length_m;
            assert!((1.2..=15.0001).contains(&length));
            assert!(r.travel_speed_mps.unwrap() >= 0.54);
            let route = &p.request.waypoints;
            let moving: Vec<_> = route
                .windows(2)
                .filter(|k| k[0].position.xz() != k[1].position.xz())
                .collect();
            let first = moving.first().unwrap()[0].frame;
            let last = moving.last().unwrap()[1].frame;
            assert!(last - first < policy.frames / 2);
            assert_eq!((route[0].frame, route.last().unwrap().frame), (0, 1199));
            for a in r.actions {
                assert!(a.start_frame > first && a.end_frame < last);
                let stop = route.iter().find(|k| k.frame == a.start_frame).unwrap();
                let resume = route.iter().find(|k| k.frame == a.end_frame).unwrap();
                assert_eq!(stop.position.xz(), resume.position.xz());
            }
            lengths.push(length);
        }
    }
    assert!(lengths.len() >= 4, "{lengths:?}");
    lengths.sort_by(f32::total_cmp);
    assert!(
        lengths[lengths.len() / 2] > 5. && lengths.last().unwrap() - lengths[0] > 1.,
        "{lengths:?}"
    );
}

#[test]
fn ground_routes_reserve_thin_rugs_but_body_checks_use_physical_thickness() {
    use crate::scene::procedural_indoor::layout::floor::area::RugSupport;
    let mut room =
        IndoorManifest::generate_with_humans(120, IndoorLayout::Hallway, 0.35, 0, 0.).unwrap();
    let rug = RugSupport {
        object: usize::MAX,
        outline: vec![],
        min: Vec2::splat(-0.9),
        max: Vec2::splat(0.9),
        bottom: 0.,
        top: 0.012,
    };
    room.rug_supports = vec![rug];
    let footprint =
        |p: &&(Vec3, Vec3)| p.0.xz() == Vec2::splat(-0.9) && p.1.xz() == Vec2::splat(0.9);
    let physical = *obstacles(&room, usize::MAX, None)
        .iter()
        .find(footprint)
        .unwrap();
    let clearance = *room_obstacles(&room, usize::MAX, None, true)
        .iter()
        .find(footprint)
        .unwrap();
    assert_eq!(physical.1.y, 0.012);
    assert!(!segment_clear(
        -Vec3::Z * 2.,
        Vec3::Z * 2.,
        1.72,
        travel::WALK_RADIUS,
        &[clearance]
    ));
    assert!(segment_clear(
        Vec3::X * 2.,
        Vec3::X * 3.,
        1.72,
        travel::WALK_RADIUS,
        &[clearance]
    ));
}

#[test]
fn arclength_rounding_preserves_close_endpoint_and_corner_frames() {
    let path = [
        Vec3::ZERO,
        Vec3::Z * 0.008,
        Vec3::Z * 3.,
        Vec3::Z * 3. + Vec3::X * 0.005,
    ];
    let p = waypoints(&path, 40);
    assert_eq!(
        p.iter().map(|w| w.frame).collect::<Vec<_>>(),
        [0, 1, 38, 39]
    );
    assert_eq!(p.iter().map(|w| w.position).collect::<Vec<_>>(), path);
}

#[test]
fn narrow_corners_get_time_to_turn_and_an_impossible_schedule_is_rejected() {
    use crate::human_motion::navigation::{pace_turns, walking_timing_fits};
    let points = [
        Vec3::ZERO,
        Vec3::Z * 3.,
        Vec3::Z * 3. + 0.04 * Vec3::X,
        0.08 * Vec3::X,
    ];
    let mut keys = waypoints(&points, 160);
    for key in &mut keys {
        key.frame += 40;
    }
    assert!(!walking_timing_fits(&keys));
    assert!(pace_turns(&mut keys));
    assert!(walking_timing_fits(&keys));
    assert_eq!((keys[0].frame, keys[3].frame), (40, 199));
    assert_eq!(keys.iter().map(|w| w.position).collect::<Vec<_>>(), points);
    assert!(!pace_turns(&mut waypoints(&points, 40)));
}

#[test]
fn dense_partial_routes_condition_endpoint_holds_while_sparse_keeps_authored_keys() {
    let mut keys = waypoints(&[Vec3::new(1., 0.95, 2.), Vec3::new(2., 0.99, 3.)], 120);
    keys[0].frame = 30;
    keys[1].frame = 95;
    keys[0].constrain_height = true;
    for dense_trajectory in [false, true] {
        let policy = HumanMotionConfig {
            frames: 240,
            dense_trajectory,
            ..Default::default()
        };
        let request = policy.request("Walk between two stops.".into(), 7, keys.clone());
        request.validate().unwrap();
        let expected: &[usize] = if dense_trajectory {
            &[0, 30, 95, 239]
        } else {
            &[30, 95]
        };
        assert_eq!(
            request
                .waypoints
                .iter()
                .map(|w| w.frame)
                .collect::<Vec<_>>(),
            expected
        );
        for (actual, key) in [
            (request.waypoints.first().unwrap(), &keys[0]),
            (request.waypoints.last().unwrap(), &keys[1]),
        ] {
            assert_eq!(actual.position, key.position);
            assert_eq!(actual.heading, key.heading);
            assert_eq!(actual.constrain_height, key.constrain_height);
        }
    }
}

#[cfg(feature = "human_motion")]
#[test]
fn ardy_observes_the_timed_room_route_across_all_thirty_windows() {
    use burn_ardy::config::{ArdyConfig, Stats};
    let stats = |n| Stats {
        mean: vec![0.; n],
        std: vec![1.; n],
    };
    let model = ArdyConfig {
        architecture: "ardy-core-rp-v1".into(),
        fps: 20,
        horizon: 40,
        frames_per_token: 4,
        motion_stats: stats(334),
        latent_stats: stats(128),
        skeleton: burn_human_motion::RigDefinition {
            id: "unused-for-root-conditioning".into(),
            joints: vec![],
        },
    };
    let config = HumanMotionConfig {
        frames: 1200,
        ..Default::default()
    };
    let bends = [
        Vec3::new(4., 0.94, -2.),
        Vec3::new(-1., 0.94, 3.),
        Vec3::new(-7., 0.94, -3.),
        Vec3::new(-1., 0.94, -8.),
    ];
    let mut w = waypoints(&bends, config.frames);
    for p in &mut w {
        p.constrain_height = true;
    }
    let plan = MotionPlan {
        actor_id: 5,
        behavior: "walk".into(),
        support_chair: None,
        prompt_recipe: None,
        request: config.request("A person walks.".into(), 17, w),
    };
    let (mut req, world) = canonical_request(&plan, 0.);
    for dense in [true, false] {
        req.dense_trajectory = dense;
        let (values, mask) =
            burn_ardy::representation::trajectory_conditions(&model, &req).unwrap();
        for f in 0..req.frames {
            let offset = f * 330;
            let observed = dense || req.waypoints.iter().any(|w| w.frame == f);
            assert!(mask[offset..offset + 5]
                .iter()
                .all(|&m| m == (if observed { 1. } else { 0. })));
            if !observed {
                continue;
            }
            let feature = |i: usize| values[offset + i] * model.motion_stats.scale(i);
            let p = world.transform_point(Vec3::new(feature(0), feature(1), feature(2)));
            assert!(
                p.distance(crate::human_motion::validation::expected_position(&plan, f)) < 0.00002
            );
            let pair = plan
                .request
                .waypoints
                .windows(2)
                .find(|w| w[1].frame >= f)
                .unwrap();
            let t = (f - pair[0].frame) as f32 / (pair[1].frame - pair[0].frame) as f32;
            let first = pair[0].heading.unwrap();
            let delta = pair[1].heading.unwrap() - first;
            let yaw = first + t * delta.sin().atan2(delta.cos());
            let forward = world.rotation * Vec3::new(feature(4), 0., feature(3));
            assert!(forward.distance(Vec3::new(yaw.sin(), 0., yaw.cos())) < 0.00002);
        }
    }
}

#[cfg(all(feature = "human_motion", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires a pinned ARDY bundle and matching precomputed text embedding"]
fn generated_root_follows_a_long_route_and_responds_to_a_midclip_stop() {
    use crate::human_motion::{skin, validation};
    let root = std::env::var("ZEROVERSE_ARDY_MODEL_ROOT").unwrap();
    let embedding: burn_human_motion::TextEmbedding = serde_json::from_slice(
        &std::fs::read(std::env::var("ZEROVERSE_WALK_EMBEDDING").unwrap()).unwrap(),
    )
    .unwrap();
    let frames: usize =
        std::env::var("ZEROVERSE_MOTION_FRAMES").map_or(240, |value| value.parse().unwrap());
    let seconds = frames as f32 / 20.;
    let config = HumanMotionConfig {
        frames,
        fraction: 1.,
        max_actors: 1,
        locomotion_fraction: 1.,
        travel_distance_m: [0.75 * seconds, seconds],
        energetic_fraction: 0.,
        sequence_fraction: 0.,
        ..Default::default()
    };
    let fixture_seed = std::env::var("ZEROVERSE_MOTION_SEED")
        .ok()
        .map(|value| value.parse::<u64>().unwrap());
    let (scene, mut plan) = (fixture_seed.unwrap_or(120)..=fixture_seed.unwrap_or(169))
        .find_map(|seed| {
            let mut room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.4, 2, 0.8)
                    .unwrap();
            prepare_scene(&mut room, &config).unwrap();
            let p = plan(&room, &config)
                .unwrap()
                .0
                .into_iter()
                .find(|p| p.behavior == "walk")?;
            Some((room, p))
        })
        .unwrap();
    plan.request.prompt = embedding.prompt.clone();
    let mut stop = plan.clone();
    let cut = frames / 3;
    let anchor = validation::expected_position(&plan, cut);
    let ws = &mut stop.request.waypoints;
    let (a, b) = ws
        .windows(2)
        .find(|p| p[1].frame >= cut)
        .map(|w| (&w[0], &w[1]))
        .unwrap();
    let t = (cut - a.frame) as f32 / (b.frame - a.frame) as f32;
    let first = a.heading.unwrap();
    let diff = b.heading.unwrap() - first;
    let heading = Some(first + t * diff.sin().atan2(diff.cos()));
    ws.retain(|w| w.frame < cut);
    ws.extend([cut, config.frames - 1].map(|frame| Waypoint {
        frame,
        position: anchor,
        heading,
        constrain_height: true,
    }));
    let (requests, transforms): (Vec<_>, Vec<_>) = [&plan, &stop]
        .map(|p| canonical_request(p, 0.))
        .into_iter()
        .unzip();
    let clips = if let Ok(path) = std::env::var("ZEROVERSE_MOTION_REPLAY") {
        let (recorded, clips): (
            Vec<burn_human_motion::MotionRequest>,
            Vec<burn_human_motion::MotionClip>,
        ) = rmp_serde::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(recorded).unwrap(),
            serde_json::to_value(&requests).unwrap()
        );
        clips
    } else {
        let device = burn::tensor::Device::default();
        let clips = pollster::block_on(async {
            let model = burn_ardy::Ardy::load_pretrained_from(&root, &device, |_, _| {})
                .await
                .unwrap();
            model
                .generate_batch(&requests, &[embedding.clone(), embedding], |frame| {
                    eprintln!("model frame {frame}");
                    true
                })
                .await
                .unwrap()
        });
        if let Ok(path) = std::env::var("ZEROVERSE_MOTION_RECORD") {
            std::fs::write(path, rmp_serde::to_vec_named(&(&requests, &clips)).unwrap()).unwrap();
        }
        clips
    };
    let clips: Vec<_> = clips
        .into_iter()
        .zip(transforms)
        .map(|(c, t)| scene_clip(c, t))
        .collect();
    let person = scene.humans.iter().find(|h| h.id == plan.actor_id).unwrap();
    for (i, (plan, clip)) in [&plan, &stop].into_iter().zip(&clips).enumerate() {
        let mut error = 0.0_f32;
        let mut after_cut = 0.0_f32;
        for (f, p) in clip.frames.iter().enumerate() {
            error = error.max(
                p.root_translation
                    .xz()
                    .distance(validation::expected_position(plan, f).xz()),
            );
            if f > cut {
                after_cut = after_cut.max(p.root_translation.xz().distance(anchor.xz()));
            }
        }
        let travelled: f32 = clip
            .frames
            .windows(2)
            .map(|p| {
                p[0].root_translation
                    .xz()
                    .distance(p[1].root_translation.xz())
            })
            .sum();
        eprintln!(
            "model_route {}",
            serde_json::json!({"seed":scene.seed,"actor":person.id,"walk":i==0,"path_m":travelled,"after_cut_excursion_m":after_cut,"max_timed_error_m":error})
        );
        assert!(error <= 0.75, "{error} m root error");
        if i == 0 {
            let requested_extent = (cut..config.frames)
                .map(|f| {
                    validation::expected_position(plan, f)
                        .xz()
                        .distance(anchor.xz())
                })
                .fold(0., f32::max);
            assert!(requested_extent > 1.);
            assert!((after_cut - requested_extent).abs() < 0.20);
            let actual_length: f32 = clip.frames[cut..]
                .windows(2)
                .map(|w| {
                    w[0].root_translation
                        .xz()
                        .distance(w[1].root_translation.xz())
                })
                .sum();
            let requested_length: f32 = (cut..config.frames - 1)
                .map(|f| {
                    validation::expected_position(plan, f)
                        .xz()
                        .distance(validation::expected_position(plan, f + 1).xz())
                })
                .sum();
            assert!(actual_length >= 0.85 * requested_length);
        } else {
            assert!(after_cut < 0.20);
        }
    }
    if let Ok(file) = std::env::var("ZEROVERSE_MOTION_TRACE") {
        let traces: Vec<_> = [&plan, &stop]
            .into_iter()
            .zip(&clips)
            .map(|(p, c)| {
                let planned: Vec<_> = (0..config.frames)
                    .map(|f| validation::expected_position(p, f).xz().to_array())
                    .collect();
                let actual: Vec<_> = c
                    .frames
                    .iter()
                    .map(|f| f.root_translation.xz().to_array())
                    .collect();
                serde_json::json!({"planned":planned,"actual":actual})
            })
            .collect();
        std::fs::write(
            file,
            serde_json::to_vec(
                &serde_json::json!({"seed":scene.seed,"actor":person.id,"cut":cut,"traces":traces}),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let actor = skin::prepare(&scene, person, plan.clone(), clips[0].clone()).unwrap();
    let annotated: f32 = actor
        .frames
        .windows(2)
        .map(|p| p[0].joints[0].xz().distance(p[1].joints[0].xz()))
        .sum();
    let path = plan
        .prompt_recipe
        .as_ref()
        .unwrap()
        .navigation
        .as_ref()
        .unwrap()
        .path_length_m;
    eprintln!(
        "model_admission {}",
        serde_json::json!({"frames":actor.frames.len(),"planned_m":path,"annotated_pelvis_m":annotated})
    );
    assert!(annotated > 0.80 * path);
}

#[cfg(all(feature = "human_motion", not(target_arch = "wasm32")))]
#[test]
#[ignore = "exports a sampled room request or replays its pinned model output through dressed admission"]
fn review_sampled_gait_context() {
    use crate::human_motion::skin;
    use std::{env, fs, path::PathBuf};
    let dir = PathBuf::from(env::var("ZEROVERSE_POSE_REVIEW_DIR").unwrap());
    fs::create_dir_all(&dir).unwrap();
    let seed: u64 = env::var("ZEROVERSE_MOTION_SEED").unwrap().parse().unwrap();
    let frames = env::var("ZEROVERSE_MOTION_FRAMES")
        .unwrap()
        .parse()
        .unwrap();
    let config = HumanMotionConfig {
        frames,
        fraction: 1.,
        max_actors: 2,
        ..Default::default()
    };
    let layouts = [
        IndoorLayout::Hallway,
        IndoorLayout::OpenOffice,
        IndoorLayout::Courtyard,
        IndoorLayout::Mixed,
        IndoorLayout::Conference,
        IndoorLayout::Gallery,
    ];
    let mut room = IndoorManifest::generate_with_humans(
        seed,
        layouts[seed as usize % layouts.len()],
        0.6,
        2,
        0.85,
    )
    .unwrap();
    prepare_scene(&mut room, &config).unwrap();
    let mut plan = plan(&room, &config)
        .unwrap()
        .0
        .into_iter()
        .find(|p| {
            p.prompt_recipe
                .as_ref()
                .is_some_and(|r| r.navigation.is_some())
        })
        .unwrap();
    let attempt =
        env::var("ZEROVERSE_MOTION_ATTEMPT").map_or(1, |value| value.parse::<usize>().unwrap());
    assert!((1..=config.max_attempts).contains(&attempt));
    for _ in 1..attempt {
        plan = plan.next_attempt();
    }
    let person = room.humans.iter().find(|h| h.id == plan.actor_id).unwrap();
    let (request, transform) = canonical_request(&plan, person.yaw + std::f32::consts::PI);
    fs::write(
        dir.join("plan.json"),
        serde_json::to_vec_pretty(&plan).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("request.json"),
        serde_json::to_vec(&[&request]).unwrap(),
    )
    .unwrap();
    let Some(replay) = env::var_os("ZEROVERSE_MOTION_REPLAY") else {
        return;
    };
    let (recorded, mut clips): (
        Vec<burn_human_motion::MotionRequest>,
        Vec<burn_human_motion::MotionClip>,
    ) = rmp_serde::from_slice(&fs::read(replay).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(recorded).unwrap(),
        serde_json::to_value([request]).unwrap()
    );
    assert_eq!(clips.len(), 1);
    let actor = skin::prepare(
        &room,
        person,
        plan,
        scene_clip(clips.pop().unwrap(), transform),
    )
    .unwrap();
    // Optional optical fixture check; an arbitrary valid gait may legitimately
    // exclude a camera from its path.
    if env::var_os("ZEROVERSE_MOTION_CHECK_RIGS").is_some() {
        let fitted = actor.motion_space.clone().unwrap();
        for count in [1, room.cameras.len()] {
            let mut observed = room.clone();
            observed
                .resample_cameras(
                    count,
                    room.camera_settings.clone(),
                    room.camera_aspect_ratio,
                )
                .unwrap();
            let (requests, _) = super::plan(&observed, &config).unwrap();
            let mut request = requests
                .into_iter()
                .find(|p| p.actor_id == actor.plan.actor_id)
                .unwrap();
            for _ in 1..attempt {
                request = request.next_attempt();
            }
            assert_eq!(
                serde_json::to_value(&request).unwrap(),
                serde_json::to_value(&actor.plan).unwrap()
            );
            crate::human_motion::runtime::qualify_fitted_rig(&mut observed, vec![fitted.clone()])
                .unwrap();
            assert_eq!(
                observed.model_motion_space.as_deref(),
                Some(std::slice::from_ref(&fitted))
            );
        }
    }
    fs::write(
        dir.join("joints.msgpack"),
        rmp_serde::to_vec(&actor.frames.iter().map(|f| &f.joints).collect::<Vec<_>>()).unwrap(),
    )
    .unwrap();
    for i in [
        0,
        frames / 6,
        frames / 3,
        frames / 2,
        frames * 2 / 3,
        frames * 5 / 6,
        frames - 1,
    ] {
        let frame = &actor.frames[i];
        let bones: Vec<_> = frame
            .bones
            .iter()
            .zip(&actor.inverse_bind)
            .map(|(b, m)| b.to_matrix() * *m)
            .collect();
        let parts: Vec<_> = actor
            .parts
            .iter()
            .map(|(&surface, (g, s))| {
                (
                    person.material_color(surface).to_srgba().to_f32_array(),
                    &g.indices,
                    s.deform(&bones).positions,
                )
            })
            .collect();
        fs::write(
            dir.join(format!("mesh-{i}.msgpack")),
            rmp_serde::to_vec(&(&frame.joints, parts)).unwrap(),
        )
        .unwrap();
    }
}
