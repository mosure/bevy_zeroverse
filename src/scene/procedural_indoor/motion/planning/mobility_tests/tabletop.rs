use super::*;
use crate::app::BevyZeroverseConfig;
use crate::scene::procedural_indoor::layout::IndoorLayout;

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
fn tabletop_pushes_keep_selection_and_include_straight_nudges_and_long_slides() {
    let policy = dynamic();
    let previous = IndoorMotionConfig {
        prop_pickup_fraction: 0.54,
        ..policy.clone()
    };
    let mut travel = Vec::new();
    let mut turns = Vec::new();
    let mut old_lifts = 0;
    for seed in 0..512 {
        let mut mug = fixture(ObjectKind::Mug, seed);
        mug.support = Some(0);
        let proposal = |policy: &IndoorMotionConfig, version| {
            let mut a = Assembly {
                motion_policy: Some(policy.clone()),
                ..default()
            };
            mobility::construct(&mut a, &mug, version);
            a.joints.pop()
        };
        let old = proposal(&previous, SURFACE_SLIDE_VERSION - 1);
        let new = proposal(&policy, SURFACE_SLIDE_VERSION);
        assert_eq!(old.is_some(), new.is_some());
        if let (Some(old), Some(j)) = (old, new) {
            old_lifts += usize::from(old.lift_m > 0.);
            assert_eq!(j.contact, Contact::Surface);
            assert_eq!((j.translation.y, j.lift_m), (0., 0.));
            assert!(j.translation.length() > 0. && j.translation.length() <= policy.prop_travel_m);
            assert!(j.angle.abs() <= policy.prop_rotation_degrees.to_radians());
            travel.push(j.translation.length());
            turns.push(j.angle.abs().to_degrees());
        }
    }
    assert!((395..485).contains(&travel.len()) && (170..300).contains(&old_lifts));
    travel.sort_by(f32::total_cmp);
    turns.sort_by(f32::total_cmp);
    let n = travel.len();
    let straight = turns.iter().take_while(|a| **a == 0.).count();
    assert!(straight > n / 5 && straight < n / 2);
    assert!(travel[n / 10] < 0.12 && travel[9 * n / 10] > 0.45);
    assert!(turns[n / 2] < 25. && turns[9 * n / 10] > 55.);
    eprintln!("{n}/512 selected in both versions, {old_lifts} previous lifts, 0 current lifts, {straight} straight; travel p10/50/90 {:.3}/{:.3}/{:.3} m, median turn {:.1} deg", travel[n/10], travel[n/2], travel[9*n/10], turns[n/2]);
}

#[test]
fn rotation_only_translation_only_and_parked_props_honor_their_limits() {
    let mut cup = fixture(ObjectKind::CoffeeCup, 37);
    cup.support = Some(0);
    for (travel, turn) in [(0.0, 40.), (0.24, 0.), (0., 0.)] {
        let mut a = Assembly {
            motion_policy: Some(IndoorMotionConfig {
                prop_fraction: 1.,
                prop_travel_m: travel,
                prop_rotation_degrees: turn,
                ..dynamic()
            }),
            ..default()
        };
        mobility::construct(&mut a, &cup, SURFACE_SLIDE_VERSION);
        assert_eq!(a.joints.len(), usize::from(travel > 0. || turn > 0.));
        if let Some(j) = a.joints.first() {
            assert_eq!(j.translation.length_squared() > 0., travel > 0.);
            assert_eq!(j.angle != 0., turn > 0.);
            assert_eq!((j.lift_m, j.translation.y), (0., 0.));
        }
    }
}

#[test]
fn put_away_mugs_slide_on_their_rim_or_foot_and_stay_on_the_cut_shelf() {
    use crate::scene::procedural_indoor::{
        clutter::beverages::{self, cups},
        objects::equipment::wall_shelf::ShelfDeck,
    };

    let (mut scene, mut g) = room();
    scene.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
        prop_fraction: 1.,
        max_mechanisms: 64,
        ..dynamic()
    }));
    for seed in 0..36 {
        let mut shelf = fixture(ObjectKind::WallShelf, seed);
        shelf.position = Vec3::new(
            (seed % 6) as f32 * 2. - 5.,
            1.3,
            (seed / 6) as f32 * 2. - 5.,
        );
        shelf.size = Vec3::new(1.18, 0.21, 0.32);
        shelf.yaw = 0.37;
        let mut mug = fixture(ObjectKind::Mug, seed + 57);
        mug.support = Some(scene.objects.len());
        mug.size = Vec3::new(0.122, 0.103, 0.113);
        mug.position = shelf.transform().transform_point(Vec3::Y * shelf.size.y);
        cups::store(&mut mug, seed);
        mug.yaw = shelf.yaw + cups::shelf_heading(&mug, 0.4, scene.generator_version).unwrap_or(0.);
        add(&mut scene, &mut g, shelf);
        add(&mut scene, &mut g, mug);
    }
    prepare(&mut scene, &mut g);
    let mut moved = [0; 2];
    for m in &scene.indoor_motion.as_ref().unwrap().mechanisms {
        if m.rejection.is_some() || m.kind != MotionKind::Prop {
            continue;
        }
        let id = m.object_id.unwrap();
        let mug = &scene.objects[id];
        let shelf = &scene.objects[mug.support.unwrap()];
        let deck = ShelfDeck::sample(shelf);
        let form = cups::CupForm::sample(mug, &beverages::parameters(mug));
        moved[usize::from(form.rim_down)] += 1;
        let inverse = shelf.transform().compute_affine().inverse();
        let joint = &g.objects[id].joints[m.joint];
        for step in (0..=12).rev() {
            let t = step as f32 / 12.;
            let rendered = mug
                .transform()
                .mul_transform(joint.transform(joint.amount(t)));
            let reported = m
                .rigid_transform_at(t)
                .unwrap()
                .mul_transform(mug.transform());
            let mut low = f32::INFINITY;
            for p in g.objects[id].parts.values().flat_map(|g| &g.positions) {
                let v = Vec3::from_array(*p);
                let world = rendered.transform_point(v);
                assert!(world.distance(reported.transform_point(v)) < 0.00002);
                let local = inverse.transform_point3(world);
                low = low.min(local.y);
                assert!(deck.supports(shelf, local.xz(), Vec2::ZERO, 0., 0.));
            }
            assert!((low - shelf.size.y).abs() < 0.00002);
        }
    }
    assert!(moved[0] > 4 && moved[1] > 1, "{moved:?}");
}

#[test]
fn furnished_tabletop_meshes_track_the_support_through_slides_returns_and_rewind() {
    use IndoorLayout::{Cafe, Cafeteria, Conference, OpenOffice};
    let mut props = 0;
    let mut drinkware = 0;
    let mut longest_slide = 0.0_f32;
    for (layout, seed) in [
        (Cafe, 93010),
        (Cafeteria, 84005),
        (Conference, 84001),
        (OpenOffice, 78710),
    ] {
        let mut s = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
        s.indoor_motion = Some(IndoorMotionReport::new(dynamic()));
        let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&s));
        prepare(&mut s, &mut g);
        for m in &s.indoor_motion.as_ref().unwrap().mechanisms {
            let Some(id) = m.object_id else { continue };
            let joint = &g.objects[id].joints[m.joint];
            if m.rejection.is_some()
                || joint.kind != MotionKind::Prop
                || joint.contact != Contact::Surface
            {
                continue;
            }
            let item = &s.objects[id];
            assert!(item.support.is_some());
            assert_eq!(
                (m.requested_lift_m, m.lift_m, m.translation_m.y),
                (0., 0., 0.)
            );
            assert!(m.operation_cycle.is_none_or(|c| c.adjustment.is_none()));
            assert!(m.translation_m.length_squared() > 0. || m.angle_radians != 0.);
            let rest = item.transform();
            let foot = g.objects[id]
                .parts
                .values()
                .flat_map(|part| &part.positions)
                .min_by(|a, b| a[1].total_cmp(&b[1]))
                .copied()
                .map(Vec3::from_array)
                .expect("movable item has a mesh");
            let resting_foot = rest.transform_point(foot);
            for step in (0..=40).rev() {
                let t = step as f32 / 40.;
                let rendered = rest
                    .mul_transform(joint.transform(joint.amount(t)))
                    .transform_point(foot);
                let reported = m
                    .rigid_transform_at(t)
                    .unwrap()
                    .transform_point(resting_foot);
                assert!(rendered.distance(reported) < 0.00002);
                assert!((rendered.y - resting_foot.y).abs() < 0.00001);
            }
            props += 1;
            longest_slide = longest_slide.max(m.translation_m.length());
            if matches!(
                item.kind,
                ObjectKind::Mug | ObjectKind::CoffeeCup | ObjectKind::DrinkingGlass
            ) {
                drinkware += 1;
            }
        }
    }
    assert!(props >= 10 && drinkware >= 1 && longest_slide > 0.15);
    eprintln!(
        "{props} admitted surface props including {drinkware} cups/glasses, 41 seeks per object"
    );
}
