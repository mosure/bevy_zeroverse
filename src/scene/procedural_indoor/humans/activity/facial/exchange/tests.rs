use super::*;
use crate::{
    human_motion::{HumanMotionConfig, POSE_HZ},
    scene::procedural_indoor::{layout::IndoorLayout, motion, preparation::SceneGeometry},
};

fn policy() -> HumanMotionConfig {
    HumanMotionConfig::parse(POLICY).unwrap()
}

#[test]
fn only_admitted_interlocutors_share_timing_and_camera_count_never_selects_the_pair() {
    let cfg = policy();
    let mut conversations = 0;
    for seed in 93001..93017 {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.9)
                .unwrap();
        fast::stage(&mut scene, &cfg);
        fast::select(&mut scene, &cfg);
        let original = pairs(&scene);
        scene.sample_cameras(2).unwrap();
        assert_eq!(original, pairs(&scene));
        scene.humans.reverse();
        scene.supported_activities.reverse();
        assert_eq!(original, pairs(&scene));
        let mut old = scene.clone();
        old.generator_version = PHRASE_VERSION - 1;
        assert!(pairs(&old).is_empty());
        let mut quiet = scene.clone();
        quiet.fast_human_motion = None;
        assert!(pairs(&quiet).is_empty());
        let Some(pair) = original.iter().find(|p| p.dialogue) else {
            continue;
        };
        conversations += 1;
        scene
            .supported_activities
            .retain(|a| a.actor_id != pair.reply);
        assert!(!pairs(&scene)
            .iter()
            .any(|p| p.lead == pair.reply || p.reply == pair.reply));
    }
    assert!(conversations > 0);
}

#[test]
fn interruptions_and_listening_keep_physical_time_even_in_short_exports() {
    let mut support = [[0usize; 4]; 2];
    let mut responses = 0;
    for seed in 0..128 {
        for dialogue in [false, true] {
            let pair = Pair {
                lead: 0,
                reply: 1,
                seed,
                dialogue,
            };
            let voices = |seconds| {
                [0, 1].map(|i| {
                    Track::ongoing(FacialMotion {
                        seed: seed * 2 + i,
                        speaking: i == 0 || dialogue,
                        seconds,
                        articulated: true,
                    })
                })
            };
            let mut long = voices(60.);
            let mut short = voices(1.95);
            let base = long.clone();
            for [a, b] in [&mut long, &mut short] {
                pair.time(a, b);
                for track in [a, b] {
                    for events in track.accents.windows(2) {
                        assert!(events[0].start + events[0].duration < events[1].start);
                    }
                }
            }
            for i in 0..=39 {
                for k in [0, 1] {
                    let t = short[k].lead + i as f32 / 20.;
                    assert_eq!(short[k].at_seconds(t), long[k].at_seconds(t));
                }
            }
            for i in 0..=240 {
                let actions = [&base, &long]
                    .map(|pair| [0, 1].map(|k| pair[k].at_seconds(pair[k].lead + i as f32 / 20.)));
                for k in [0, 1] {
                    assert_eq!(actions[0][k].blink, actions[1][k].blink);
                }
                if dialogue {
                    for (arm, [a, b]) in actions.iter().enumerate() {
                        support[arm][usize::from(a.jaw > 0.06) + 2 * usize::from(b.jaw > 0.06)] +=
                            1;
                    }
                } else {
                    assert_eq!(actions[0][0], actions[1][0]);
                    let reply = actions[1][1];
                    assert_eq!((reply.jaw, reply.tongue, reply.rounding), (0., 0., 0.));
                    responses += usize::from(reply.brow != actions[0][1].brow);
                }
            }
        }
    }
    eprintln!("Two-speaker frames [neither, first, second, both] {support:?}, listener reaction frames changed {responses}");
    assert!(responses > 1000);
    validate_turns(support);
}

fn validate_turns([before, after]: [[usize; 4]; 2]) {
    let frames: usize = after.iter().sum();
    // Preserve interruptions, quieter periods and an active conversation.
    assert!(after[3] > 0 && after[3] * 2 < before[3]);
    assert!(after[0] * 3 < frames);
    for k in [1, 2] {
        assert!(after[k] > before[k]);
        assert!((after[k] + after[3]) * 3 > before[k] + before[3]);
    }
}

#[test]
#[ignore = "seated attention across occupied meeting and dining rooms"]
fn measure_exchanges() {
    let cfg = policy();
    let mut timings = [[0; 4]; 2];
    let (mut seats, mut linked, mut both, mut reactions) = (0, 0, 0, 0);
    for layout in [IndoorLayout::Conference, IndoorLayout::Cafeteria] {
        for seed in 93000..93048 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.9).unwrap();
            fast::stage(&mut scene, &cfg);
            fast::select(&mut scene, &cfg);
            let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            motion::prepare_world(&mut scene, &mut geometry);
            seats += scene.supported_activities.len();
            let matched = pairs(&scene);
            if matched.is_empty() {
                continue;
            }
            let mut people: BTreeMap<_, _> = scene
                .supported_activities
                .iter()
                .map(|a| {
                    let i = scene
                        .humans
                        .iter()
                        .position(|h| h.id == a.actor_id)
                        .unwrap();
                    (
                        a.actor_id,
                        runtime::Participant::new(
                            a.clone(),
                            &mut geometry.humans[i],
                            &scene.humans[i],
                        )
                        .unwrap(),
                    )
                })
                .collect();
            runtime::Participant::coordinate(&scene, &mut people);
            for p in matched {
                let ids = [p.lead, p.reply];
                let admitted = ids.map(|id| people[&id].face_timeline.as_ref().unwrap());
                let original = ids.map(|id| {
                    let motion = scene
                        .supported_activities
                        .iter()
                        .find(|a| a.actor_id == id)
                        .unwrap()
                        .facial_motion
                        .unwrap();
                    Track::ongoing(FacialMotion {
                        seconds: (cfg.frames - 1) as f32 / POSE_HZ,
                        ..motion
                    })
                });
                let mut joint = [[0; 4]; 2];
                for i in 0..cfg.frames {
                    let t = i as f32 / (cfg.frames - 1) as f32;
                    let reference = [0, 1].map(|j| original[j].at(t));
                    let current = admitted.map(|a| a.at(t));
                    for j in [0, 1] {
                        assert_eq!(reference[j].blink, current[j].blink);
                    }
                    if p.dialogue {
                        for (arm, [a, b]) in [reference, current].into_iter().enumerate() {
                            joint[arm]
                                [usize::from(a.jaw > 0.06) + 2 * usize::from(b.jaw > 0.06)] += 1;
                        }
                    } else {
                        assert_eq!(reference[0], current[0]);
                        assert_eq!(current[1].jaw, 0.);
                        reactions += usize::from(current[1].brow != reference[1].brow);
                    }
                }
                linked += 1;
                if p.dialogue {
                    both += 1;
                    for j in 0..2 {
                        for k in 0..4 {
                            timings[j][k] += joint[j][k];
                        }
                    }
                    eprintln!("{layout:?} {seed} {ids:?} [neither, lead, reply, both] {joint:?}");
                }
            }
        }
    }
    eprintln!("{seats} supported actors, {linked} pairs, {both} dialogues, {reactions} changed listener brow frames, simultaneous jaw activity {timings:?}");
    assert!(both >= 4 && linked > both && reactions > 100);
    validate_turns(timings);
}
