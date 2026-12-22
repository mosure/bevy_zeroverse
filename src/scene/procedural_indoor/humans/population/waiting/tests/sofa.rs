use super::*;
use crate::{
    human_motion::{HumanMotionConfig, HumanMotionEngine},
    scene::procedural_indoor::{
        humans::activity::{fast, Clip},
        program::SOCIAL_SPACE_VERSION,
    },
};

fn lounge(seed: u64) -> IndoorManifest {
    IndoorManifest::furnished_fixture(SOCIAL_SPACE_VERSION, seed, IndoorLayout::Lounge, 0.65, 0.9)
        .unwrap()
}

#[test]
fn sofa_places_are_unique_replayable_and_grounded_during_conversation() {
    let mut counts = [0; 2];
    let mut checked = 0;
    let mut gestured = 0;
    let mut shared = 0;
    let policy = HumanMotionConfig {
        engine: HumanMotionEngine::Procedural,
        fraction: 1.,
        max_actors: 16,
        locomotion_fraction: 0.,
        ..default()
    };
    // Continuous pans, separate pads, waterfall lips, chaise returns, throws
    // and multiple occupants at opposite ends of the same support.
    for suffix in [
        483, 485, 491, 503, 507, 542, 592, 600, 604, 606, 607, 619, 655, 662, 680, 697,
    ] {
        let seed = 7_531_000 + suffix;
        let mut scene = lounge(seed);
        let mut occupied = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        let sofa = |h: &IndoorHuman| {
            h.chair
                .is_some_and(|id| scene.objects[id].kind == ObjectKind::Sofa)
        };
        for h in scene.humans.iter().filter(|h| sofa(h)) {
            let bank = &scene.objects[h.chair.unwrap()];
            let place = h.waiting_seat().unwrap();
            let bays = occupied.entry(bank.id).or_default();
            assert!(!bays.contains(&place.bay));
            bays.push(place.bay);
            assert!(valid(&scene, bank, h, place));
            let mut bad = h.clone();
            bad.yaw += PI;
            assert!(!valid(&scene, bank, &bad, place));
            bad = h.clone();
            bad.position.x += 0.06;
            assert!(!valid(&scene, bank, &bad, place));
            assert!(!valid(
                &scene,
                bank,
                h,
                poses::WaitingSeat {
                    bay: usize::MAX,
                    ..place
                }
            ));
            assert!(!valid(
                &scene,
                bank,
                h,
                poses::WaitingSeat {
                    seat_height_m: place.seat_height_m + 0.01,
                    ..place
                }
            ));
            assert!(
                h.conversation_support(&scene).map(|o| o.id) == Some(bank.id)
                    && h.meeting_table(&scene).is_none()
            );
            assert!(matches!(
                h.pose,
                HumanPoseKind::SeatedListening | HumanPoseKind::SeatedTalking
            ));
            assert!(h.worktop_contact.is_none());
            counts[usize::from(h.pose == HumanPoseKind::SeatedTalking)] += 1;
        }
        if occupied.is_empty() {
            continue;
        }
        shared += occupied.values().filter(|places| places.len() > 1).count();
        assert_eq!(lounge(seed).humans, scene.humans);
        fast::select(&mut scene, &policy);
        humans::validate(&scene).unwrap();
        for h in scene
            .humans
            .iter()
            .filter(|h| h.chair.is_some_and(|id| occupied.contains_key(&id)))
        {
            let bank = &scene.objects[h.chair.unwrap()];
            let place = h.waiting_seat().unwrap();
            let mesh = humans::build_human(h);
            let gap = check_seat_contact(&scene, h, &mesh, bank, place);
            assert!(gap.abs() < 0.025, "{seed} cushion contact {gap}");
            let activity = scene
                .supported_activities
                .iter()
                .find(|a| a.actor_id == h.id)
                .unwrap();
            let clip = Clip::new(activity, h, &mesh);
            let rest = clip.at(activity.phase(0.));
            let mut travel = 0_f32;
            for step in 0..=24 {
                let f = clip.at(activity.phase(step as f32 / 24.));
                for k in [0, 13, 14, 15, 16, 17, 18, 19, 20] {
                    assert!(
                        mesh.local_joints[k].distance(f.joints[k]) < 1e-5,
                        "{seed} joint {k}"
                    );
                }
                for wrist in [7, 11] {
                    travel = travel.max(rest.joints[wrist].distance(f.joints[wrist]));
                }
            }
            gestured += usize::from(travel > 0.05);
            checked += 1;
        }
    }
    eprintln!("sofa listeners and speakers {counts:?}, shared {shared}, moved wrists {gestured}/{checked}");
    assert!(counts.iter().all(|&n| n > 2) && checked >= 12 && gestured > 3);
    assert!(shared > 0);
}

#[cfg(feature = "human_motion")]
#[test]
fn model_motion_uses_the_occupied_cushion_instead_of_the_sofa_origin() {
    use crate::human_motion::{planning, HumanTrajectory};
    let mut assigned = 0;
    for seed in [7_531_607, 7_531_697, 7_531_503] {
        let s = lounge(seed);
        let mut cfg = HumanMotionConfig {
            fraction: 1.,
            locomotion_fraction: 0.,
            max_actors: 16,
            ..default()
        };
        for plan in planning::plan(&s, &cfg).unwrap().0 {
            let Some(id) = plan
                .support_chair
                .filter(|&id| s.objects[id].kind == ObjectKind::Sofa)
            else {
                continue;
            };
            let h = s.humans.iter().find(|h| h.id == plan.actor_id).unwrap();
            assert_eq!(h.chair, Some(id));
            assert!(plan.request.waypoints.iter().any(|w| w
                .position
                .xz()
                .distance(h.position.xz())
                < 0.001));
            cfg.trajectories = vec![HumanTrajectory {
                actor_id: h.id,
                prompt: plan.request.prompt,
                waypoints: plan.request.waypoints,
                support_chair: Some(id),
            }];
            cfg.fraction = 0.;
            let (explicit, _) = planning::plan(&s, &cfg).unwrap();
            assert_eq!(explicit[0].actor_id, h.id);
            assert_eq!(explicit[0].support_chair, Some(id));
            assigned += 1;
        }
    }
    assert!(assigned > 0);
}
