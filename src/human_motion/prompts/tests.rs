use super::*;
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::Vec3;
use std::collections::BTreeSet;

#[test]
fn long_endpoint_holds_receive_a_matching_grounded_prompt() {
    let cue = |start, active, frames| {
        EndpointHolds::for_take(start, active, frames).map(|h| h.prompt("walks", ""))
    };
    assert_eq!(cue(0, 159, 160), None);
    assert_eq!(cue(100, 300, 480), None);
    assert_eq!(
        cue(0, 400, 1200).as_deref(),
        Some("A person walks, then stops and stands with both feet planted.")
    );
    assert_eq!(
        cue(799, 400, 1200).as_deref(),
        Some("A person stands, then walks.")
    );
    assert_eq!(
        cue(169, 351, 1200).as_deref(),
        Some("A person stands, walks, then stops and stands with both feet planted.")
    );

    let config = HumanMotionConfig::default();
    let holds = EndpointHolds::for_take(169, 351, 1200);
    let mut ordinary = 0;
    let mut specialised = 0;
    for seed in 0..96 {
        let mut route = path(352);
        for point in &mut route {
            point.position *= 5.;
        }
        let direct = locomotion(
            "walk",
            &mut route.clone(),
            &config,
            1.0,
            None,
            &mut stream(seed, 7),
        );
        let held = locomotion(
            "walk",
            &mut route,
            &config,
            1.0,
            holds,
            &mut stream(seed, 7),
        );
        if direct.recipe.gait.as_deref() == Some("walk") {
            assert_eq!(held.text, direct.text);
            ordinary += 1;
        } else {
            assert!(held.text.contains("stands with both feet planted"));
            specialised += 1;
        }
    }
    assert!(ordinary > 0 && specialised > 0);
}

fn check_token_budget(texts: &BTreeSet<String>) {
    #[cfg(feature = "human_motion")]
    if let Some(path) = std::env::var_os("ZEROVERSE_PROMPT_TEST_TOKENIZER") {
        let tokenizer =
            burn_llama::tokenizer::PromptTokenizer::from_bytes(&std::fs::read(path).unwrap())
                .unwrap();
        let max_tokens = texts
            .iter()
            .map(|text| {
                tokenizer
                    .encode(text)
                    .unwrap_or_else(|e| panic!("{e}: {text}"))
                    .attention
                    .into_iter()
                    .filter(|&v| v)
                    .count()
            })
            .max()
            .unwrap();
        println!(
            "validated {} unique prompts with pinned tokenizer; max {max_tokens}/64 tokens including header",
            texts.len()
        );
    }
    #[cfg(not(feature = "human_motion"))]
    let _ = texts;
}

fn path(frames: usize) -> Vec<Waypoint> {
    vec![
        Waypoint {
            frame: 0,
            position: Vec3::ZERO,
            heading: Some(0.0),
            constrain_height: false,
        },
        Waypoint {
            frame: frames / 2,
            position: Vec3::Z,
            heading: Some(std::f32::consts::FRAC_PI_2),
            constrain_height: false,
        },
        Waypoint {
            frame: frames - 1,
            position: Vec3::Z + Vec3::X,
            heading: Some(std::f32::consts::FRAC_PI_2),
            constrain_height: false,
        },
    ]
}

#[test]
fn grammar_spans_actions_and_gaits_with_bounded_coherent_text() {
    let config = HumanMotionConfig::default();
    let mut texts = BTreeSet::new();
    let mut actions = BTreeSet::new();
    let mut gaits = BTreeSet::new();
    for seed in 0..4096 {
        let mut rng = stream(seed, 712);
        let sample =
            sample_action(&config.prompt_sampling, None, 159, 1.0, false, &mut rng).unwrap();
        let mut points = path(config.frames);
        let draft = stationary(sample, &mut points, &config, None, &mut rng);
        assert!(fits(&draft.text));
        assert!(
            [
                &draft.recipe.style,
                &draft.recipe.arm_style,
                &draft.recipe.gaze
            ]
            .iter()
            .filter(|v| v.is_some())
            .count()
                <= 1
        );
        assert!(!draft.text.contains(['{', '}']));
        assert!(!draft.text.contains("  "));
        assert!(!draft.text.contains("one jumping jacks"));
        actions.insert(draft.recipe.actions[0].action.clone());
        texts.insert(draft.text);
        let mut points = path(config.frames);
        let scale = 0.8 + (seed % 8) as f32 * 0.6;
        for w in &mut points {
            w.position *= scale;
        }
        let draft = locomotion("walk", &mut points, &config, 1.0, None, &mut rng);
        gaits.insert(draft.recipe.gait.unwrap());
        assert!(fits(&draft.text));
        assert!(
            [
                &draft.recipe.style,
                &draft.recipe.arm_style,
                &draft.recipe.gaze
            ]
            .iter()
            .filter(|v| v.is_some())
            .count()
                <= 1
        );
        texts.insert(draft.text);
    }
    assert_eq!(actions.len(), catalog::ACTIONS.len());
    assert_eq!(gaits.len(), GAITS.len());
    assert!(
        texts.len() > 500,
        "lost core action/side/count diversity: {}",
        texts.len()
    );
    check_token_budget(&texts);
}

#[test]
fn sequences_preserve_routes_and_bind_actions_to_ordered_waypoints() {
    let config = HumanMotionConfig {
        frames: 240,
        sequence_fraction: 1.0,
        ..Default::default()
    };
    let mut pairs = BTreeSet::new();
    let mut texts = BTreeSet::new();
    for seed in 0..512 {
        let mut points = path(config.frames);
        let before = points.clone();
        let mut rng = stream(seed, 33);
        let draft = walking_sequence(&mut points, &config, 0, 1.8, 1.0, &[], &mut rng).unwrap();
        assert!(fits(&draft.text));
        assert!(
            [
                &draft.recipe.style,
                &draft.recipe.arm_style,
                &draft.recipe.gaze
            ]
            .iter()
            .filter(|v| v.is_some())
            .count()
                <= 1
        );
        texts.insert(draft.text.clone());
        assert_eq!(points.first().unwrap().frame, 0);
        assert_eq!(points.last().unwrap().frame, 239);
        assert!(points.windows(2).all(|p| p[0].frame < p[1].frame));
        assert!(draft
            .recipe
            .actions
            .windows(2)
            .all(|a| a[0].end_frame < a[1].start_frame));
        for original in &before {
            assert!(points
                .iter()
                .any(|p| p.position.with_y(0.0).distance(original.position) < 1e-6));
        }
        for a in &draft.recipe.actions {
            let keys: Vec<_> = points
                .iter()
                .filter(|w| w.frame >= a.start_frame && w.frame <= a.end_frame)
                .collect();
            assert_eq!(keys.len(), a.repetitions * 2 + 1);
            assert!(keys.iter().all(|w| {
                w.position
                    .with_y(0.0)
                    .distance(keys[0].position.with_y(0.0))
                    < 1e-6
            }));
            assert!(keys
                .iter()
                .any(|w| (w.position.y - a.peak_pelvis_height).abs() < 1e-6));
        }
        config
            .request(draft.text.clone(), seed, points.clone())
            .validate()
            .unwrap();
        pairs.insert(
            draft
                .recipe
                .actions
                .iter()
                .map(|a| a.action.as_str())
                .collect::<Vec<_>>()
                .join("/"),
        );
        let mut replay = before;
        let again = walking_sequence(
            &mut replay,
            &config,
            0,
            1.8,
            1.0,
            &[],
            &mut stream(seed, 33),
        )
        .unwrap();
        assert_eq!(draft.text, again.text);
        assert_eq!(
            serde_json::to_string(&points).unwrap(),
            serde_json::to_string(&replay).unwrap()
        );
    }
    assert!(pairs.len() > 80, "sequence action coverage {}", pairs.len());
    check_token_budget(&texts);
}

#[test]
fn weights_space_support_and_duration_filter_actions() {
    let only_floor = PromptSamplingConfig {
        locomotion: 0.0,
        gesture: 0.0,
        exercise: 0.0,
        dance: 0.0,
        floor: 1.0,
        idle: 0.0,
        ..Default::default()
    };
    let config = HumanMotionConfig {
        prompt_sampling: only_floor.clone(),
        ..Default::default()
    };
    for seed in 0..128 {
        let mut rng = stream(seed, 7);
        assert_eq!(only_floor.sample_family(&mut rng), Family::Floor);
        let a = sample_action(&only_floor, None, 159, 0.0, false, &mut rng).unwrap();
        assert_eq!(a.spec.family, Family::Floor);
        assert!(sample_action(&only_floor, None, 159, 1.0, true, &mut rng).is_none());
        assert!(sample_action(&only_floor, None, 20, 1.0, false, &mut rng).is_none());
        let mut points = path(160);
        let draft = walking_sequence(
            &mut points,
            &config,
            0,
            1.8,
            0.0,
            &[(Vec3::splat(-20.0), Vec3::splat(20.0))],
            &mut rng,
        );
        assert!(
            draft.is_none(),
            "an action was placed inside a solid obstacle"
        );
        let a = sample_action(
            &PromptSamplingConfig::default(),
            None,
            80,
            0.0,
            true,
            &mut rng,
        )
        .unwrap();
        assert!(a.spec.seated && a.spec.headroom == 0.0);
        let mut seated_points = path(160);
        let seated_height = rng.random_range(0.50..0.96);
        let seated = stationary(
            a,
            &mut seated_points,
            &config,
            Some(seated_height),
            &mut rng,
        );
        assert_eq!(seated.recipe.actions[0].peak_pelvis_height, seated_height);
        assert!(seated_points
            .iter()
            .all(|w| w.constrain_height && w.position.y == seated_height));
    }
    for invalid in [
        r#"{"prompt_sampling":{"gesture":-1}}"#,
        r#"{"prompt_sampling":{"max_sequence_actions":3}}"#,
        r#"{"prompt_sampling":{"locomotion":0,"gesture":0,"exercise":0,"dance":0,"floor":0,"idle":0}}"#,
    ] {
        assert!(HumanMotionConfig::parse(invalid).is_err());
    }
}

#[test]
fn backward_and_sideways_gaits_condition_facing_without_reversing_the_route() {
    for g in GAITS.iter().filter(|g| g.heading_offset != 0.0) {
        let mut points = path(160);
        let before = points.clone();
        condition_gait(&mut points, g);
        for (a, b) in before.iter().zip(&points) {
            assert_eq!(a.position.with_y(0.0), b.position.with_y(0.0));
            assert!((b.heading.unwrap() - a.heading.unwrap() - g.heading_offset).abs() < 1e-6);
        }
    }
}

#[test]
fn full_room_tours_and_short_bouts_sample_different_gaits() {
    let mut short = BTreeSet::new();
    for seed in 0..256 {
        let mut rng = stream(seed, 805);
        short.insert(gait(2., 0.6, 1., 0., &mut rng).id);
        assert_eq!(gait(43., 0.8, 1., 0., &mut rng).id, "walk");
        assert_eq!(gait(43., 0.8, 1., 1., &mut rng).id, "jog");
        assert_eq!(gait(43., 0.5, 1., 1., &mut rng).id, "walk");
    }
    assert!([
        "walk",
        "side_step",
        "backward_walk",
        "shuffle",
        "tiptoe",
        "march"
    ]
    .iter()
    .all(|id| short.contains(id)));
}

#[test]
fn widely_separated_stops_do_not_share_a_compound_prompt() {
    let config = HumanMotionConfig {
        frames: 1200,
        sequence_fraction: 1.,
        ..HumanMotionConfig::default()
    };
    let mut outcomes = 0;
    for seed in 0..128 {
        let mut points = path(config.frames);
        for p in &mut points {
            p.position *= 23.;
        }
        if let Some(draft) =
            walking_sequence(&mut points, &config, 0, 1.8, 1., &[], &mut stream(seed, 33))
        {
            assert_eq!(draft.recipe.actions.len(), 1);
            assert_eq!(points.last().unwrap().frame, 1199);
            outcomes += 1;
        }
    }
    assert!(outcomes > 100);
}

#[test]
fn a_prompted_left_pivot_faces_the_core27_left_side() {
    let config = PromptSamplingConfig::default();
    let mut rng = stream(327, 14);
    let mut action = sample_action(&config, Some(Family::Dance), 159, 1., false, &mut rng).unwrap();
    action.spec = catalog::ACTIONS.iter().find(|a| a.turn).unwrap();
    action.phase.repetitions = 1;
    for (side, sign) in [("left", 1.), ("right", -1.)] {
        action.phase.side = side.into();
        let anchor = path(160)[0].clone();
        let keys = action_keys(&action, &anchor, 0, 40, None);
        let facing = bevy::math::Quat::from_rotation_y(keys[1].heading.unwrap()) * Vec3::Z;
        assert!((facing - sign * Vec3::X).length() < 1e-5);
        assert_eq!(keys[0].heading, keys[2].heading);
    }
}

#[test]
fn elastic_height_observations_preserve_turns_and_action_keys() {
    let key = |frame, x, z, heading: f32, y, constrain_height| Waypoint {
        frame,
        position: Vec3::new(x, y, z),
        heading: Some(heading.to_radians()),
        constrain_height,
    };
    let original = vec![
        key(0, 0., 0., 170., 0.94, false),
        key(45, 0.2, -1., -170., 0.94, true),
        key(57, 0.2, -1., -150., 0.65, true),
        key(67, 0.2, -1., -170., 0.94, true),
        key(119, 0.4, -3., -165., 0.94, false),
    ];
    let mut sparse = original.clone();
    anchor_elastic_gait(&mut sparse, Some("skip"), false);
    assert_eq!(sparse.len(), original.len());
    for (a, b) in sparse.iter().zip(&original) {
        assert_eq!(
            (a.frame, a.position, a.heading),
            (b.frame, b.position, b.heading)
        );
        assert!(a.constrain_height);
    }
    let mut dense = original.clone();
    anchor_elastic_gait(&mut dense, Some("jog"), true);
    assert!(dense.windows(2).all(|w| w[0].frame < w[1].frame));
    for key in &original {
        let k = dense.iter().find(|k| k.frame == key.frame).unwrap();
        assert_eq!((k.position, k.heading), (key.position, key.heading));
    }
    assert_eq!(
        dense
            .iter()
            .filter(|k| (45..=67).contains(&k.frame))
            .count(),
        3
    );
    for (frame, height) in [
        (0, true),
        (12, false),
        (24, true),
        (36, false),
        (72, true),
        (84, false),
        (119, true),
    ] {
        assert_eq!(
            dense
                .iter()
                .find(|k| k.frame == frame)
                .unwrap()
                .constrain_height,
            height
        );
    }
    for w in &dense {
        let edge = original
            .windows(2)
            .find(|p| p[0].frame <= w.frame && w.frame <= p[1].frame)
            .unwrap();
        let alpha = (w.frame - edge[0].frame) as f32 / (edge[1].frame - edge[0].frame) as f32;
        assert!(
            edge[0]
                .position
                .lerp(edge[1].position, alpha)
                .distance(w.position)
                < 1e-5
        );
        let a = edge[0].heading.unwrap();
        let d = edge[1].heading.unwrap() - a;
        assert!((w.heading.unwrap() - (a + alpha * d.sin().atan2(d.cos()))).cos() > 0.99999);
    }
}
