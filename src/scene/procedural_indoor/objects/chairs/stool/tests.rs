use super::*;
use crate::scene::procedural_indoor::{layout::ObjectKind, objects::audit};

#[test]
fn a_recorded_crossbar_keeps_its_pose_when_the_new_chair_has_a_front_step() {
    let mut seen = [false; 3];
    for seed in 0..48 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6 + (seed % 2) as u32;
        chair.size = Vec3::new(0.51, if is_backless(&chair) { 0.74 } else { 1.05 }, 0.54);
        let then = fit::RIM_VERSION - 1;
        let old = parameters_at(&chair, then).support_at(&chair, then);
        let data = serde_json::to_value(old).unwrap();
        assert!(data.get("frame_front_m").is_none());
        let restored: SeatedSupport = serde_json::from_value(data).unwrap();
        assert!(old.matches(restored));
        let p = parameters(&chair);
        seen[p.base as usize] = true;
        let now = p.support(&chair);
        assert!(!now.matches(restored));
        let data = serde_json::to_value(now).unwrap();
        assert!(now.matches(serde_json::from_value(data).unwrap()));
        let frame = now.frame_front_m.unwrap();
        for side in [-1., 1.] {
            let goal = Vec3::new(0.16 * side, 0.105, -0.23);
            let ankle = restored.foot_goal(goal, 1.75);
            assert_eq!(ankle.y, old.rail_top_m + 0.105);
            assert!((ankle.z + old.rail_at(ankle.x) - 0.065).abs() < 1e-6);
            let ankle = now.foot_goal(goal, 1.75);
            assert_eq!(ankle.y, now.rail_top_m + 0.105);
            assert!(ankle.z < -frame);
            assert!(now.rail_at(ankle.x) < chair.size.z * 0.5);
        }
    }
    assert_eq!(seen, [true; 3]);
}

#[test]
fn two_occupants_can_use_the_floor_and_the_step_on_the_same_seat() {
    for seed in 0..24 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6;
        chair.size = Vec3::new(0.52, if is_backless(&chair) { 0.51 } else { 0.82 }, 0.53);
        let p = parameters(&chair);
        let front = p.support(&chair);
        let goal = Vec3::new(-0.11, 0.105, -0.25);
        let short = front.foot_goal(goal, 1.56);
        assert_eq!(short.y, front.rail_top_m + 0.105);
        let tall = front.foot_goal(goal, 1.91);
        assert_eq!(tall.y, goal.y);
        assert!(tall.z <= -front.rail_at(tall.x) - 0.11);
        let v = fit::RIM_VERSION - 1;
        let earlier = parameters_at(&chair, v).support_at(&chair, v);
        assert_eq!(earlier.foot_goal(goal, 1.91), goal);
    }
}

#[test]
fn installed_height_follows_the_local_surface_and_replays() {
    for seed in 0..96 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6 + (seed % 2) as u32;
        let mut table = audit::fixture(ObjectKind::Table, seed / 4);
        let mut previous = 0.;
        for height in [0.36, 0.75, 0.94, 1.07] {
            table.size.y = height;
            chair.size.y = fitted_envelope(&chair, Some(&table));
            let p = parameters(&chair);
            assert!((0.36..0.835).contains(&p.seat_height_m));
            assert!(
                p.seat_height_m > previous + 0.002,
                "{seed} {height} {previous} {p:?}"
            );
            previous = p.seat_height_m;
            assert_eq!(parameters_at(&chair, 216).seat_height_m, 0.47);
            table.position.y += 1.25;
            chair.position.y += 1.25;
            assert!((fitted_envelope(&chair, Some(&table)) - chair.size.y).abs() < 1e-5);
        }
    }
}

#[test]
fn fitted_stool_backs_vary_inside_their_declared_rim_and_visibility_bounds() {
    let mut cuts = std::collections::HashSet::new();
    let version = fit::RIM_VERSION;
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = 7;
        if is_backless(&o) {
            continue;
        }
        let span = super::super::footprint(o.variant, seed, seed);
        o.size = Vec3::new(span.x, fitted_envelope(&o, None), span.y);
        let p = parameters(&o);
        let panel = p.panel(&o, version);
        assert_eq!(p.panel(&o, version - 1).rake, 0.045);
        assert_eq!(panel.width, parameters(&o).panel(&o, version).width);
        cuts.insert((
            (panel.width * 100.) as u32,
            (panel.rake * 50.) as u32,
            (panel.gauge * 200.) as u32,
        ));
        let mut cover = None;
        p.view_boxes(&o, version, |center, half| {
            if center.y > p.seat_height_m + p.back_gap_m {
                cover = Some((center, half));
            }
        });
        let (center, half) = cover.unwrap();
        assert!(center.z + half.z < 0.5 * o.size.z);
        assert!(center.z - half.z > 0.10);
        let mut model = Assembly::default();
        build(&mut model, &o, version);
        let back = &model.parts[&(p.cover, "chair".into())];
        let mut count = 0;
        for v in back.positions.iter().copied().map(Vec3::from_array) {
            if v.y > p.seat_height_m + 0.03 {
                assert!(((v - center).abs() - half).max_element() < 1e-5);
                count += 1;
            }
        }
        assert!(count >= 2 * 9 * 13);
    }
    assert!(cuts.len() > 48, "only {} different cuts", cuts.len());
}

#[test]
fn camera_proposals_respect_stool_height_and_backless_airspace() {
    for seed in 0..96 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6 + (seed % 2) as u32;
        chair.size = Vec3::new(0.57, if is_backless(&chair) { 0.72 } else { 1.03 }, 0.54);
        let p = parameters(&chair);
        let mut saw_back = false;
        p.view_boxes(&chair, fit::RIM_VERSION, |center, half| {
            assert!(half.is_finite() && half.cmpgt(Vec3::ZERO).all());
            if center.y + half.y > p.seat_height_m + 0.001 {
                saw_back = true;
                assert!(center.z > 0., "proxy in front of occupant");
            }
        });
        assert_eq!(saw_back, !is_backless(&chair));
    }
}

#[test]
fn stools_at_workstations_and_cafe_tables_keep_their_installed_support() {
    use crate::scene::procedural_indoor::{
        humans,
        layout::{IndoorLayout, IndoorManifest},
    };
    let mut found = [false; 3];
    let mut witnessed_seated = false;
    // Exercise the workstation and high-top programs directly. A Mixed
    // sample can legitimately choose a room that contains neither.
    for (seed, layout) in [
        (93468, IndoorLayout::Coworking),
        (93456, IndoorLayout::Cafe),
        // A pulled-over stool can serve a knee-height coffee table.
        (93460, IndoorLayout::Lounge),
    ] {
        let mut scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
        humans::validate(&scene).unwrap();
        for chair in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && matches!(o.variant, 6 | 7))
        {
            let Some(table) = chair.interaction_target.map(|id| &scene.objects[id]) else {
                continue;
            };
            assert!((fitted_envelope(chair, Some(table)) - chair.size.y).abs() < 1e-4);
            assert!(same_floor(chair, table));
            let h = parameters(chair).seat_height_m;
            found[if h < 0.43 {
                0
            } else if h > 0.60 {
                2
            } else {
                1
            }] = true;
        }
        if let Some(p) = scene
            .humans
            .iter_mut()
            .filter(|h| h.foot_support_height() > 0.)
            .find_map(|h| h.pose_program.as_mut()?.stool_support.as_mut())
        {
            witnessed_seated = true;
            p.rail_top_m += 0.08;
            assert!(humans::validate(&scene)
                .unwrap_err()
                .contains("support dimensions"));
        }
    }
    assert_eq!(found, [true; 3]);
    assert!(witnessed_seated);
}

#[test]
fn backed_stool_stays_pass_around_the_seat_and_enter_the_lower_back_rim() {
    use super::super::tests::vertical_intersections;
    let mut old_clipped = 0;
    let mut cases = 0;
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = 7;
        if is_backless(&o) {
            continue;
        }
        let span = super::super::footprint(o.variant, seed, seed);
        o.size = Vec3::new(span.x, fitted_envelope(&o, None), span.y);
        let p = parameters(&o);
        for version in [
            back::FITTED_FRAME_VERSION - 1,
            back::FITTED_FRAME_VERSION,
            fit::RIM_VERSION,
        ] {
            let mut a = Assembly::default();
            build(&mut a, &o, version);
            let skin = a.parts.get(&(p.cover, "chair".to_owned())).unwrap();
            let frame = a.parts.get(&(p.frame, "chair".to_owned())).unwrap();
            let mut pierced = false;
            let mut crossed = [false; 2];
            let level = p.seat_height_m;
            for tri in frame.indices.as_chunks::<3>().0 {
                let v = tri.map(|i| Vec3::from_array(frame.positions[i as usize]));
                for (a, b) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                    if (a.y < level) == (b.y < level) {
                        continue;
                    }
                    let point = a.lerp(b, (level - a.y) / (b.y - a.y));
                    crossed[usize::from(point.x > 0.)] = true;
                    pierced |= vertical_intersections([skin], point.xz())
                        .iter()
                        .any(|h| (*h - level).abs() < 0.010);
                }
            }
            assert_eq!(crossed, [true, true]);
            if version >= back::FITTED_FRAME_VERSION {
                assert!(!pierced, "support emerges through stool {seed}");
                let rim = level + p.back_gap_m;
                for side in [-1., 1.] {
                    let top = frame
                        .positions
                        .iter()
                        .map(|v| Vec3::from_array(*v))
                        .filter(|p| p.x * side > 0.)
                        .max_by(|a, b| a.y.total_cmp(&b.y))
                        .unwrap();
                    let hits = vertical_intersections([skin], top.xz());
                    assert!(
                        (top.y - rim).abs() < 0.010
                            && hits.iter().any(|v| (*v - rim).abs() < 0.005),
                        "back socket {seed} {top} / {hits:?}"
                    );
                }
            } else {
                old_clipped += usize::from(pierced);
            }
        }
        cases += 1;
    }
    assert!(cases > 10 && old_clipped == cases, "{old_clipped}/{cases}");
    println!(
        "Seated surface penetrations in {cases} backed stools: {old_clipped} prior, zero fitted."
    );
}

#[test]
fn splayed_stool_legs_are_socketed_in_the_pad_and_in_the_ferrules() {
    use super::super::tests::vertical_intersections;
    let mut cases = 0;
    for version in [FITTED, bevy_zeroverse_capture::GENERATOR_VERSION] {
        for seed in 0..320 {
            let mut o = audit::fixture(ObjectKind::Chair, seed);
            o.variant = 6;
            let (span, h) = if seed % 2 == 0 {
                (0.48, 0.845)
            } else {
                (0.67, 0.37)
            };
            o.size = Vec3::new(span, h, span);
            let p = parameters_at(&o, version);
            if p.base != 0 {
                continue;
            }
            let mut a = Assembly::default();
            build(&mut a, &o, version);
            let skin = &a.parts[&(p.cover, "chair".into())];
            let frame = &a.parts[&(p.frame, "chair".into())];
            let rubber = &a.parts[&(Surface::Rubber, "chair".into())];
            let r = span * p.radius_fraction;
            for i in 0..p.legs {
                let angle = p.phase + i as f32 * TAU / p.legs as f32;
                let dir = Vec2::new(angle.cos(), angle.sin());
                let toe = dir * r * p.foot_spread;
                let socket = dir * r * 0.60;
                let pad = vertical_intersections([rubber], toe);
                let bottom = vertical_intersections([frame], toe)[0];
                let seat = vertical_intersections([skin], socket);
                let top = *vertical_intersections([frame], socket).last().unwrap();
                assert!(
                    pad[0] < bottom && bottom < pad[1],
                    "{seed} {bottom} {pad:?}"
                );
                assert!(seat[0] < top && top < seat[1], "{seed} {top} {seat:?}");
                cases += 1;
            }
        }
    }
    assert!(cases > 500);
}
