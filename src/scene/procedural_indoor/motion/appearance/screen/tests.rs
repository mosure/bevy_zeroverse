use super::*;
use crate::{
    app::BevyZeroverseConfig,
    scene::procedural_indoor::{layout::IndoorLayout, objects},
};

fn dynamic() -> IndoorMotionConfig {
    BevyZeroverseConfig {
        dynamic_scene: true,
        ..default()
    }
    .effective_indoor_motion()
    .unwrap()
    .unwrap()
}

#[test]
fn page_opportunities_are_nested_spaced_and_specific_to_tvs_and_laptops() {
    let current = dynamic();
    let single = IndoorMotionConfig {
        screen_followup_fraction: 0.,
        ..current.clone()
    };
    let off = IndoorMotionConfig {
        screen_change_fraction: 0.,
        ..current.clone()
    };
    let all = IndoorMotionConfig {
        screen_change_fraction: 1.,
        screen_followup_fraction: 1.,
        ..current.clone()
    };
    for kind in [
        ObjectKind::Display,
        ObjectKind::Laptop,
        ObjectKind::Monitor,
        ObjectKind::Phone,
    ] {
        let extra = matches!(kind, ObjectKind::Display | ObjectKind::Laptop);
        let mut counts = [0_usize; 3];
        let mut initial = 0;
        let mut subclip = [0.0_f64; 2];
        // Fraction of uniformly positioned quarter-length clips spanning this event.
        // The minimum dwell makes the intervals for two events disjoint.
        let hit = |t: f32| f64::from(t.min(0.75) - (t - 0.25).max(0.)) / 0.75;
        let mut obj = objects::audit::fixture(kind, 23);
        for seed in 0..2048 {
            obj.seed = seed;
            let legacy = pages(&obj, &current, FOLLOWUP_VERSION - 1);
            assert_eq!(pages(&obj, &single, FOLLOWUP_VERSION), legacy);
            assert!(pages(&obj, &off, FOLLOWUP_VERSION).is_none());
            let updates = pages(&obj, &current, FOLLOWUP_VERSION);
            let both = pages(&obj, &all, FOLLOWUP_VERSION).unwrap();
            assert_eq!(both.1.is_some(), extra);
            assert_eq!(updates, pages(&obj, &current, FOLLOWUP_VERSION));
            if !extra {
                assert_eq!(legacy, updates);
            }
            if let Some((old, None)) = legacy {
                initial += 1;
                subclip[0] += hit(old.at);
                let (first, later) = updates.expect("old selections remain active");
                assert!(first == old || later == Some(old));
            }
            if let Some((first, later)) = updates {
                let mut n = 1;
                for page in [Some(first), later].into_iter().flatten() {
                    subclip[1] += hit(page.at);
                    assert!(page == both.0 || Some(page) == both.1);
                    assert!((0.06..=0.94).contains(&page.at));
                }
                if let Some(second) = later {
                    assert!(second.at - first.at >= 0.25 - f32::EPSILON);
                    assert_ne!(first.content_seed, second.content_seed);
                    n += 1;
                }
                counts[n] += 1;
            } else {
                counts[0] += 1;
            }
        }
        if extra {
            assert!((630..815).contains(&counts[0]) && (245..410).contains(&counts[2]));
            assert!(counts[1] + counts[2] > initial + 300);
            assert!(subclip[1] > 1.45 * subclip[0]);
        } else {
            assert_eq!(subclip[0], subclip[1]);
        }
        eprintln!("{kind:?}, 2048 seeds: {initial} formerly selected; fixed/one/two {counts:?}; quarter-clip hit rates {:?}", subclip.map(|sum| sum / 2048.));
    }
}

#[test]
fn archived_single_page_reports_replay_without_a_followup() {
    let old =
        serde_json::json!({"object_id":2,"at":0.37,"initial_content_seed":19,"next_page_seed":23});
    let change: ScreenChange = serde_json::from_value(old).unwrap();
    assert_eq!(change.followup, None);
    assert_eq!(change.page_index_at(1.), 1);
    assert_eq!(change.page_index_at(change.at), 1);
    assert_eq!(change.page_index_at(0.), 0);
    assert!(serde_json::to_value(change)
        .unwrap()
        .get("followup")
        .is_none());
}

#[test]
fn furnished_rooms_keep_dark_and_unselected_screens_static() {
    let policy = dynamic();
    let always = IndoorMotionConfig {
        screen_change_fraction: 1.,
        screen_followup_fraction: 1.,
        ..policy.clone()
    };
    let single = IndoorMotionConfig {
        screen_followup_fraction: 0.,
        ..policy.clone()
    };
    // Installed, powered with a face, previous selections, new selections, two changes.
    let mut totals = [[0_usize; 5]; 4];
    let mut example = None;
    for i in 0..256 {
        let layout = [
            IndoorLayout::Coworking,
            IndoorLayout::Conference,
            IndoorLayout::OpenOffice,
            IndoorLayout::Training,
        ][i % 4];
        let seed = 50800 + i as u64;
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
        scene.indoor_motion = Some(IndoorMotionReport::new(policy.clone()));
        let mut both = [false; 2];
        let mut multi = false;
        for o in scene.objects.iter().filter(|o| !o.neighbor) {
            let index = match o.kind {
                ObjectKind::Display => 0,
                ObjectKind::Laptop => 1,
                ObjectKind::Monitor => 2,
                ObjectKind::Phone => 3,
                _ => continue,
            };
            let a = objects::build_manifest_object(&scene, o);
            let all = ScreenChange::sample(&scene, o, &a, &always);
            let old = ScreenChange::sample(&scene, o, &a, &single);
            let new = ScreenChange::sample(&scene, o, &a, &policy);
            let count = &mut totals[index];
            for (cell, hit) in count.iter_mut().zip([
                true,
                all.is_some(),
                old.is_some(),
                new.is_some(),
                new.is_some_and(|c| c.followup.is_some()),
            ]) {
                *cell += usize::from(hit);
            }
            if all.is_none() {
                assert!(old.is_none() && new.is_none());
            }
            if index >= 2 {
                assert_eq!(old, new);
            }
            if let Some(change) = new.filter(|_| index < 2) {
                both[index] = true;
                multi |= change.followup.is_some();
            }
        }
        if both == [true, true] && multi && example.is_none() {
            example = Some((seed, layout));
        }
    }
    for (kind, counts) in ["TV", "Laptop", "Monitor", "Phone"].into_iter().zip(totals) {
        eprintln!("{kind}: installed, powered, previous, current, two changes {counts:?}");
    }
    eprintln!("Room with active TV and laptop including multiple changes: {example:?}");
    for [_, powered, old, current, _] in &totals[..2] {
        assert!(*current > *old && *current < *powered);
    }
    assert!(example.is_some());
}
