//! The wrist can cross a pad, a sleeve or the other hand between
//! animation keys. Inspect the dressed mesh at both keys and midpoints.
use super::*;

/// A positive gap on any common axis separates two sets of vertices. Use
/// both actor-space axes and the direction between the wrists. A low
/// sleeve must also stay outside the thigh or above it as the hand lifts.
fn gaps(body: &HumanAssembly, frame: &Frame, arm: usize) -> [f32; 2] {
    let skin = body.activity_skin.as_ref().unwrap();
    let transforms: Vec<_> = skin.palette.iter().map(|b| b.matrix(frame)).collect();
    let across = (frame.joints[11] - frame.joints[7]).normalize_or_zero();
    let hip = 13 + arm * 4;
    let axis = frame.joints[hip + 1] - frame.joints[hip];
    let side = [-1., 1.][arm];
    let outward = Vec3::new(-axis.z, 0., axis.x).normalize_or(Vec3::X) * side;
    let above = (Vec3::Y + outward).normalize();

    let mut hands = [(Vec4::splat(f32::INFINITY), Vec4::splat(f32::NEG_INFINITY)); 2];
    let mut leg = Vec4::splat(f32::NEG_INFINITY);
    let mut sleeve = Vec4::splat(f32::INFINITY);
    for (&surface, part) in &body.parts {
        if !matches!(
            surface,
            HumanSurface::Skin
                | HumanSurface::Top
                | HumanSurface::Shirt
                | HumanSurface::Trousers
                | HumanSurface::Seam
        ) {
            continue;
        }
        for (&p, &bind) in part.positions.iter().zip(&skin.parts[&surface]) {
            let bone = digits::body_bone(skin.palette[bind as usize].bones[0] as usize);
            let thigh = matches!(bone, 13 | 14 | 17 | 18);
            if !thigh && !matches!(bone,6..=8|10..=12) {
                continue;
            }
            let v = transforms[bind as usize].transform_point3(Vec3::from(p));
            let projections = Vec4::new(side * v.x, outward.dot(v), v.y, above.dot(v));
            if thigh {
                leg = leg.max(projections);
            } else {
                let which = usize::from(bone >= 10);
                let (low, high) = &mut hands[which];
                *low = low.min(v.extend(across.dot(v)));
                *high = high.max(v.extend(across.dot(v)));
                if which == arm {
                    sleeve = sleeve.min(projections);
                }
            }
        }
    }
    let [(lo, hi), (other_lo, other_hi)] = hands;
    let palm_gap = (lo - other_hi).max(other_lo - hi);
    assert!(leg.is_finite() && sleeve.is_finite() && palm_gap.is_finite());
    [palm_gap.max_element(), (sleeve - leg).max_element()]
}

#[test]
#[ignore = "fully dressed reading gestures with padded armrests"]
fn free_reading_hands_pass_the_pad_and_each_other_in_motion() {
    let mut checks = 0;
    let mut minimum = Vec2::splat(f32::INFINITY);
    let mut peak = Vec3::ZERO;
    for (version, seed, reader, arm) in [
        (544, 119, 13_793_107_863_446_062_640, 1),
        (544, 143, 5_057_876_917_731_930_466, 1),
        (544, 200, 14_871_205_415_771_425_292, 0),
        (544, 225, 17_794_712_366_797_901_491, 1),
        (544, 248, 16_772_525_246_089_392_323, 0),
        (544, 269, 8_509_062_008_803_375_136, 0),
        (544, 351, 13_005_644_320_297_332_033, 1),
        (545, 119, 5_395_643_620_157_530_391, 1),
        (545, 119, 13_793_107_863_446_062_640, 1),
        (545, 200, 6_513_779_397_554_102_499, 0),
        (545, 225, 17_794_712_366_797_901_491, 1),
        (545, 269, 8_509_062_008_803_375_136, 0),
    ] {
        let mut scene =
            IndoorManifest::furnished_fixture(version, seed, IndoorLayout::Classroom, 0.65, 0.75)
                .unwrap();
        let i = scene.wearer_index(reader);
        let g = prepare_seated_motion(&mut scene, true);
        let h = &scene.humans[i];
        let body = &g.humans[i];
        let seat = &scene.objects[h.chair.unwrap()];
        let desk = Desktop::new(h, &scene.objects[seat.interaction_target.unwrap()]);
        let pads = Pads::new(&scene, h).unwrap();
        let ribs = contact::RibCage::dressed_arms(body);
        let clip = body.fast_clip.as_ref().unwrap();
        let n = (clip.0.len() - 1) * 2;
        for key in 0..=n {
            let frame = clip.normalized(key as f32 / n as f32);
            let depth = |p: [f32; 2]| p[0].max(p[1]);
            let gap = Vec2::from(gaps(body, &frame, arm));
            let d = Vec3::new(
                ribs.depth(body, &frame)[1],
                depth(pads.measure(body, &frame)),
                depth(desktop_depth(body, &desk, &frame)),
            );
            assert!(
                gap.min_element() > 0. && d.cmple(Vec3::new(0.005, 0.003, 0.003)).all(),
                "v{version} room {seed} wearer {reader} at {key}/{n}: separation {gap:?}, contacts {d:?}"
            );
            minimum = minimum.min(gap);
            peak = peak.max(d);
            checks += 1;
        }
    }
    eprintln!(
        "checked {checks} samples, peak contact {peak:?}, minimum separating gaps {minimum:?} m"
    );
    assert!(checks > 400);
}

#[test]
fn a_quiet_hand_still_follows_a_turn_at_the_waist() {
    use humans::activity::{
        ArmSweep, Clip, SeatedHandMotion, TableAttention, SEATED_DRAPE_VERSION,
    };

    let version = SEATED_DRAPE_VERSION;
    let scene =
        IndoorManifest::furnished_fixture(version, 200, IndoorLayout::Classroom, 0.65, 0.75)
            .unwrap();
    let h = &scene.humans[scene.wearer_index(14_871_205_415_771_425_292)];
    let body = humans::body::build_gesturing(h);
    let rest = Frame {
        joints: body.local_joints.as_slice().try_into().unwrap(),
        bones: [Mat4::IDENTITY; 21],
        fingers: [None, None],
        face: None,
        head: body.local_head_rotation,
    };
    let mut clip = Clip(vec![rest; 17]);
    let turn = TableAttention {
        yaw_rad: -0.82,
        pitch_rad: 0.,
        hold_until: 0.61,
        torso_share: 0.5,
    };
    assert!(turn.valid());
    let quiet = [SeatedHandMotion::Still; 2];
    let fitted = ArmSweep::fit(&body, version);
    assert_eq!(fitted.blocked(&clip, quiet), [false; 2]);
    assert!(!ArmSweep::turns_beside_leg(&body, version, None));
    assert!(!ArmSweep::turns_beside_leg(&body, version - 1, Some(turn)));
    assert!(ArmSweep::turns_beside_leg(&body, version, Some(turn)));
    turn.apply(&mut clip, h, &body);
    assert_eq!(clip.0[8].joints[13..], clip.0[0].joints[13..]);
    assert!(clip.0[8].joints[7].distance(clip.0[0].joints[7]) > 0.10);
    assert!(fitted.blocked(&clip, quiet)[0]);
    assert_eq!(
        ArmSweep::fit(&body, version - 1).blocked(&clip, quiet),
        [false; 2]
    );
}

#[test]
fn a_listener_can_gesture_under_a_desk_without_striking_the_edge() {
    let mut scene =
        IndoorManifest::furnished_fixture(544, 35, IndoorLayout::LectureHall, 0.65, 0.75).unwrap();
    let i = scene.wearer_index(6_954_892_618_437_600_338);
    let geometry = prepare_seated_motion(&mut scene, true);
    let body = &geometry.humans[i];
    let h = &scene.humans[i];
    let seat = &scene.objects[h.chair.unwrap()];
    let desk = Desktop::new(h, &scene.objects[seat.interaction_target.unwrap()]);
    let clip = body.fast_clip.as_ref().unwrap();
    let steps = (clip.0.len() - 1) * 2;
    let mut nearest = f32::INFINITY;
    for k in 0..=steps {
        let frame = clip.normalized(k as f32 / steps as f32);
        forearm_vertices(body, &frame, |arm, p| {
            if arm == 0 && p.y < desk.top.height && desk.top.contains(p, 0.) {
                nearest = nearest.min(desk.underside - p.y);
            }
        });
    }
    // The left hand passes about 18 mm under the edge and comes back out.
    assert!((0.01..0.03).contains(&nearest), "underside gap {nearest} m");
}
