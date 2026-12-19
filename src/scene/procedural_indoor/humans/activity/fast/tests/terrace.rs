use super::*;
use crate::scene::procedural_indoor::{humans, motion, preparation::SceneGeometry};

fn preset() -> (HumanMotionConfig, motion::IndoorMotionConfig) {
    let cfg = crate::app::BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    };
    (
        cfg.effective_human_motion()
            .unwrap()
            .unwrap()
            .for_room_duration(Some(4.))
            .unwrap(),
        cfg.effective_indoor_motion().unwrap().unwrap(),
    )
}

fn shared(scene: &IndoorManifest, people: &[IndoorHuman]) -> usize {
    let mut tables = std::collections::BTreeMap::new();
    for table in people.iter().filter_map(|h| h.meeting_table(scene)) {
        *tables.entry(table.id).or_insert(0) += 1;
    }
    tables.values().filter(|&&n| n >= 2).count()
}

#[test]
fn courtyard_diners_can_keep_each_other_company_or_leave_for_a_walk() {
    let (policy, _) = preset();
    let mut all = 0;
    let mut stayed = 0;
    let mut groups = [0; 2];
    let mut standing = 0;
    let mut seated = 0;
    let mut departures = 0;
    let mut walking = 0;
    let mut phrases = 0;
    for seed in 0..96 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.62)
                .unwrap();
        let people = room.humans.clone();
        let selected = cast(&room, &policy);
        for h in &people {
            let p = |x| courtyard_travel_share(&room, h, x);
            assert_eq!((p(0.), p(1.)), (0., 1.));
            assert!(p(0.5) <= p(0.85) && p(0.85) <= p(0.92));
            if !h.pose.seated() {
                assert_eq!(p(0.85), 0.85);
            }
        }
        stage(&mut room, &policy);
        select(&mut room, &policy);
        let motion = room.fast_human_motion.as_ref().unwrap();
        assert_eq!(selected, motion.selected);
        groups[0] += shared(&room, &people);
        groups[1] += shared(&room, &room.humans);
        for (before, h) in people.iter().zip(&room.humans) {
            assert_eq!((before.seed, before.id), (h.seed, h.id));
            if !selected.contains(&h.id) {
                assert_eq!(before, h);
                continue;
            }
            all += 1;
            let on_route = motion
                .actors
                .iter()
                .any(|t| t.actor_id == h.id && t.action == Action::Walk);
            if before.pose.seated() {
                seated += 1;
                if h.pose.seated() {
                    stayed += 1;
                    assert_eq!(before, h);
                    let activity = room
                        .supported_activities
                        .iter()
                        .find(|a| a.actor_id == h.id)
                        .unwrap();
                    assert!(matches!(activity.action, SupportedAction::Seated { .. }));
                    phrases += usize::from(activity.seated_phrases.is_some());
                } else {
                    assert!(wants_walk(&room, h, &policy));
                    departures += usize::from(on_route);
                }
            } else {
                standing += 1;
                walking += usize::from(on_route);
            }
        }
    }
    eprintln!("Courtyard cast {all}, {stayed}/{seated} seated, {phrases} with phrases, groups {groups:?}, walkers {departures} from seats and {walking} of {standing} on foot");
    assert!(seated > 80 && stayed * 2 > seated && departures > 10);
    assert!(groups[0] > 12 && groups[1] * 3 > groups[0] && groups[1] < groups[0]);
    assert!(phrases > 10 && standing > 10 && walking * 2 > standing);
}

#[test]
fn courtyard_walking_override_and_non_terrace_actors_keep_the_original_draw() {
    let (mut cfg, _) = preset();
    cfg.fraction = 1.;
    for layout in [IndoorLayout::Courtyard, IndoorLayout::Conference] {
        let mut checked = 0;
        for seed in 0..24 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.65).unwrap();
            for legacy in [false, true] {
                if legacy {
                    scene.generator_version =
                        crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION - 1;
                }
                for h in &scene.humans {
                    checked += usize::from(h.pose.seated());
                    for p in [0., 0.48, 0.92, 1.] {
                        cfg.locomotion_fraction = p;
                        let base = cfg.prompt_sampling.travel_share(p);
                        let draw = walk_draw(scene.seed, h, base);
                        let actual = wants_walk(&scene, h, &cfg);
                        if legacy || layout != IndoorLayout::Courtyard || p == 0. || p == 1. {
                            assert_eq!(draw, actual);
                        }
                        assert!(!actual || draw);
                    }
                }
            }
        }
        assert!(checked > 0);
    }
}

#[test]
#[ignore = "fitted visitors after collision checks, including quiet and rejected motion"]
fn audit_courtyard_motion_and_seat_contacts() {
    let (policy, objects) = preset();
    let mut original = 0;
    let mut seats = 0;
    let mut animated = 0;
    let mut mobile = 0;
    let mut turns = 0;
    let mut wrists = 0;
    let mut groups = [0; 2];
    let mut people = 0;
    let mut walks = 0;
    let mut active = 0;
    for seed in 0_u64..128 {
        let mut scene = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            0.65,
            0,
            if seed.is_multiple_of(2) { 0.45 } else { 0.85 },
        )
        .unwrap();
        original += scene.humans.iter().filter(|h| h.pose.seated()).count();
        groups[0] += shared(&scene, &scene.humans);
        stage(&mut scene, &policy);
        scene.indoor_motion = Some(motion::IndoorMotionReport::new(objects.clone()));
        select(&mut scene, &policy);
        let (mut geometry, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
        motion::prepare_world(&mut scene, &mut geometry);
        humans::validate(&scene).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let cast = scene.fast_human_motion.as_ref().unwrap();
        groups[1] += shared(&scene, &scene.humans);
        people += scene.humans.len();
        walks += cast
            .actors
            .iter()
            .filter(|t| t.action == Action::Walk)
            .count();
        active += cast.actors.len() + scene.supported_activities.len();
        for (h, b) in scene.humans.iter().zip(&geometry.humans) {
            if !h.pose.seated() {
                continue;
            }
            seats += 1;
            let Some(a) = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
            else {
                continue;
            };
            animated += 1;
            let mut first = None;
            let mut head = 0f32;
            let mut distance = 0f32;
            for i in 0..=32 {
                let f = b.fast_clip.as_ref().unwrap().at(a.phase(i as f32 / 32.));
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert!(
                        f.joints[k].distance(b.local_joints[k]) < 1e-5,
                        "seed {seed} seat {:?} joint {k}",
                        h.chair
                    );
                }
                let (q, r, l) = *first.get_or_insert((f.head, f.joints[7], f.joints[11]));
                head = head.max(f.head.angle_between(q));
                distance = distance
                    .max(f.joints[7].distance(r))
                    .max(f.joints[11].distance(l));
            }
            let turn = head > 0.08;
            turns += usize::from(turn);
            wrists += usize::from(distance > 0.04);
            mobile += usize::from(turn || distance > 0.04);
        }
    }
    eprintln!("128 courtyards, {people} visitors, {active} moving, {walks} walks, {seats}/{original} seated, groups {groups:?}, {animated} supported, head turns {turns}, wrist travel {wrists}, either {mobile}");
    assert!(seats * 2 > original && walks > 20 && groups[1] > 12);
    assert!(animated * 2 > seats && mobile * 2 > animated);
}
