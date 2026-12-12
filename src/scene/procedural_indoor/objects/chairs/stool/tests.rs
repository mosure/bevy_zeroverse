use super::*;
use crate::scene::procedural_indoor::{layout::ObjectKind, objects::audit};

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
fn camera_proposals_respect_stool_height_and_backless_airspace() {
    for seed in 0..96 {
        let mut chair = audit::fixture(ObjectKind::Chair, seed);
        chair.variant = 6 + (seed % 2) as u32;
        chair.size = Vec3::new(0.57, if is_backless(&chair) { 0.72 } else { 1.03 }, 0.54);
        let p = parameters(&chair);
        let mut saw_back = false;
        p.view_boxes(&chair, |center, half| {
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
        for version in [back::FITTED_FRAME_VERSION - 1, back::FITTED_FRAME_VERSION] {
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
            if version == back::FITTED_FRAME_VERSION {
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
    for seed in 0..320 {
        let mut o = audit::fixture(ObjectKind::Chair, seed);
        o.variant = 6;
        let (span, h) = if seed % 2 == 0 {
            (0.48, 0.845)
        } else {
            (0.67, 0.37)
        };
        o.size = Vec3::new(span, h, span);
        let p = parameters(&o);
        if p.base != 0 {
            continue;
        }
        let mut a = Assembly::default();
        build(&mut a, &o, FITTED);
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
    assert!(cases > 250);
}
