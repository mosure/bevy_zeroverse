//! Sit nearer the front or hinge at the hips for a short seat, pronounced
//! lumbar support or long groom. This is a late pose adjustment. No one
//! loses their seat, and an existing hand contact keeps its exact target.
use super::*;
use crate::scene::procedural_indoor::{
    humans::hair::HairStyle, layout::equipment, objects::chairs::BackSpace,
};

pub(super) fn settle(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    support: Option<&SeatFit>,
    space: BackSpace,
    pad: Option<(Vec3, Vec3)>,
) -> Option<IndoorHuman> {
    let pose = h.pose_program.as_ref()?;
    let pan = pose.pan_posture?;
    let s = h.stature / 1.75;
    let build = h.build - 1.;
    let twist = pose.torso_twist.abs();
    let allowance = stream(h.seed, u64::from_le_bytes(*b"BackFold")).random_range(0.004..0.014);
    let dressed = scene.generator_version
        >= crate::scene::procedural_indoor::objects::chairs::OCCUPIED_LOUNGE
        && h.chair
            .is_some_and(|i| matches!(scene.objects[i].variant, 0..=5 | 9));
    // Include the waistband and the lower shirt. At this height the back
    // of a dressed pelvis can be farther behind the joint than the ribs.
    let rear = if dressed { 0.136 } else { 0.116 };
    let hip_radius = rear * s.sqrt() + 0.048 * build + 0.054 * (build - 0.05).max(0.);
    let hip = (hip_radius + allowance - space.lumbar - pan.forward_m).max(0.);
    let tail = match HairStyle::from_id(h.hairstyle) {
        Some(
            HairStyle::StraightLong
            | HairStyle::WavyLong
            | HairStyle::CurlyLong
            | HairStyle::LayeredLong,
        ) => 0.123,
        Some(HairStyle::Locs | HairStyle::TwinBraids | HairStyle::Braid | HairStyle::Ponytail) => {
            0.061
        }
        // Shorter ends and elevated tails only reach taller shells.
        Some(HairStyle::Bob | HairStyle::AsymmetricBob | HairStyle::HighPonytail) if dressed => {
            0.09 * ((space.rise - 0.395) / 0.115).clamp(0., 1.)
        }
        _ => 0.,
    };
    let height = ((space.rise - 0.255) / 0.12).clamp(0., 1.);
    // On a narrow back the projecting corner meets the wearer's flank
    // well before the centre of the backrest meets their spine.
    let overhang = (0.5 * h.shoulder_width - space.sides.1.x).max(0.);
    let radius = (if dressed { 0.153 } else { 0.142 }) * s
        + 0.055 * build
        + (0.151 + overhang) * twist
        + allowance
        + tail * height;
    // A curved shell has more room in the middle than at the
    // shoulder blades. Estimate the free depth at their lateral reach.
    let corners = if dressed {
        let half_width = (space.sides.1.x - space.sides.0.x) * 0.5;
        let side = 0.32 * h.shoulder_width + pose.weight_shift.abs();
        let cup = (space.lumbar - space.sides.0.z).clamp(0., 0.036);
        cup * (side / half_width).min(1.).powi(2)
    } else {
        0.
    };
    let upper =
        (radius + corners - space.shoulder - pan.forward_m + 0.30 * pose.lean.y).max(0.) * height;
    let need = upper.max(hip);
    // Leave room for the outside of a dressed hip and the armrest post
    // when a broad occupant would otherwise lean into a narrow pad.
    let lateral = pad.map_or(pose.weight_shift, |(lo, _)| {
        let hips = if dressed {
            0.216 * s.sqrt() * h.build.powf(0.70)
        } else {
            0.203 * s * h.build.sqrt()
        };
        let free = (lo.x - hips - 0.010).max(0.);
        pose.weight_shift.clamp(-free, free)
    });
    if need < 0.003 && (pose.weight_shift - lateral).abs() < 0.002 {
        return None;
    }
    let travel = poses::PanPosture::travel(pan.front_m);
    let available = travel - pan.forward_m;
    let advance = need.min(available);
    let mut next = h.clone();
    let mut attempt = |forward: f32, upper: f32, preserve_reach: bool| {
        let mut p = pose.clone();
        p.weight_shift = lateral;
        p.pan_posture.as_mut().unwrap().forward_m = (pan.forward_m + forward).min(travel);
        let hinge = ((upper - forward).max(0.) / (0.30 * s)).min(if dressed && tail > 0. {
            0.24
        } else {
            0.185
        });
        p.lean.y -= hinge.min((p.lean.y + 0.265).max(0.));
        next.joints = p.solve(h.stature, h.build, h.shoulder_width, true);
        if preserve_reach {
            // A free hand that was just above a desk can swing through it
            // when the wearer leans. Bend the elbow to keep the earlier
            // wrist target. Planted palms still use the surface solve below.
            let untwist = p.torso_rotation().inverse();
            for arm in 0..2 {
                if !h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]) {
                    let shoulder = 5 + arm * 4;
                    let reach = h.joints[shoulder + 2] - next.joints[shoulder];
                    p.aim_wrist(arm, untwist * reach, h.stature);
                }
            }
            next.joints = p.solve(h.stature, h.build, h.shoulder_width, true);
        }
        let drawn = p.seated_ankle_setback_m.is_some();
        next.pose_program = Some(p);
        if let Some(mut contact) = h.worktop_contact.clone() {
            for (arm, fixed) in contact.palms.into_iter().enumerate() {
                if fixed && !contact.try_palm(&mut next, arm, h.joints[7 + arm * 4], 0.60 * s) {
                    return false;
                }
            }
            next.worktop_contact = Some(contact);
        }
        update_bounds(&mut next);
        (!drawn
            || drawn_feet_clear_chair(
                &next,
                &scene.objects[h.chair.unwrap()],
                scene.generator_version,
            ))
            && placement_clear_at_seat(scene, &next, columns, support)
    };
    // Where a stretcher leaves little knee room try hinging instead,
    // then partial relief with a smaller change to the original pose.
    if attempt(advance, upper, false) {
        return Some(next);
    }
    // A long lock can brush a high shell even when the sitter can
    // only lean a little. Scale this hinge to the height of the contact,
    // without shifting knees under the desk or releasing either palm.
    let tip = (upper / space.rise.max(0.38)).min(0.12);
    let bend = 0.30 * s * tip;
    // Before moving the seat beneath the occupant, make sure the
    // translation does not retain a sideways lean into an upright.
    if dressed
        && (lateral - pose.weight_shift).abs() > 0.003
        && (attempt(advance, upper, true)
            || attempt(advance * 0.45, upper * 0.45, true)
            || (bend > 0.006 && attempt(0., bend, true))
            || attempt(0., 0., true))
    {
        return Some(next);
    }
    if dressed && tail > 0. && upper > advance + 0.014 && bend > 0.006 && attempt(0., bend, true) {
        return Some(next);
    }
    if advance > 0.008 && support.is_some() {
        if let Some(pulled) = pull_chair(scene, h, columns, support, advance) {
            return Some(pulled);
        }
    }
    if (advance > 0.008 && upper > 0.008 && attempt(0., upper, false))
        || (scene.generator_version
            >= crate::scene::procedural_indoor::objects::chairs::OCCUPIED_LOUNGE
            && support.is_some()
            && (upper > 0.012 || (dressed && hip > 0.007))
            && h.worktop_contact
                .as_ref()
                .is_none_or(|c| c.palms != [true, true])
            && ((dressed && advance > 0.006 && attempt(advance, upper, true))
                || (upper > 0.012 && attempt(0., upper, true))
                || (advance > 0.015 && attempt(advance * 0.55, upper, true))))
        || (dressed && bend > 0.009 && attempt(0., bend * 0.48, true))
        || (need > 0.012 && attempt(advance * 0.45, upper * 0.45, false))
    {
        Some(next)
    } else {
        None
    }
}

pub(super) fn elbow_room(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    support: &SeatFit,
    space: BackSpace,
) -> Option<IndoorHuman> {
    let pan = h.pose_program.as_ref()?.pan_posture?;
    let (lo, hi) = space.sides;
    let clearance = 0.044 * h.build.sqrt() * h.stature / 1.75;
    let shift = [h.joints[6], h.joints[10]]
        .into_iter()
        .filter(|e| e.y >= lo.y - clearance && e.y < hi.y && e.x.abs() < hi.x + 1.65 * clearance)
        .map(|e| e.z + clearance - lo.z)
        .fold(0.0_f32, f32::max)
        .min(poses::PanPosture::MAX_SLIDE - pan.forward_m);
    if shift < 0.01 {
        return None;
    }
    pull_chair(scene, h, columns, Some(support), shift)
}

/// When the knees are already at the desk, ease the chair away under
/// the occupant. Counter-translate the joints and support plane by the
/// same distance. The wearer and any planted palms stay fixed in world
/// space. Only loose chairs without attached props can move this way.
fn pull_chair(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    support: Option<&SeatFit>,
    advance: f32,
) -> Option<IndoorHuman> {
    let id = h.chair?;
    let next_pan = h.pose_program.as_ref()?.pan_posture?.pulled_back(advance)?;
    let mut seat = scene.objects[id].clone();
    if seat.support.is_some() || (seat.neighbor && scene.generator_version < 518) {
        return None;
    }
    let table = &scene.objects[seat.interaction_target?];
    let away = seat.transform().rotation * Vec3::Z;
    if away.dot(seat.position - table.position) <= 0. {
        return None;
    }
    seat.position += away * advance;
    let (lo, hi) = seat.bounds();
    if scene.objects.iter().any(|o| {
        if equipment::services::reserves_access(o)
            && !equipment::services::clears_moved_furniture(scene, o, &seat, (lo, hi))
        {
            return true;
        }
        if o.support == Some(id) {
            return true;
        }
        if o.interaction_target != Some(id) {
            return false;
        }
        // A desktop monitor stays put with its viewer. Check its actual
        // facing constraint instead of treating it as a place setting.
        if o.kind == ObjectKind::Monitor {
            return o.support != seat.interaction_target
                || !o.screen_faces_user(seat.position)
                || !o.screen_faces_user(scene.objects[id].position);
        }
        !scene.chair_item_in_reach(o, &seat) || !scene.chair_item_in_reach(o, &scene.objects[id])
    }) {
        return None;
    }
    let fits = if seat.neighbor {
        scene.adjoining_chair_clear(&seat)
    } else {
        scene.placement_clear_with_structure(&seat, 0.014, false, columns)
    };
    if !fits {
        return None;
    }
    // Unlike the initial seating pass, sleeve and backrest adjustments
    // happen after wiring. Cable bounds deliberately don't block furniture
    // placement, so check the actual segments and plugs at the new pose.
    if !equipment::cables_clear_proposed_prop(scene, &seat) {
        return None;
    }
    if scene.humans.iter().any(|o| {
        if o.id == h.id {
            return false;
        }
        clearance::chair_blocks(scene, o, &seat, (lo, hi))
    }) {
        return None;
    }
    let mut next = h.clone();
    next.position = seat.position;
    let pose = next.pose_program.as_mut()?;
    pose.pan_posture = Some(next_pan);
    let drawn = pose.seated_ankle_setback_m.is_some();
    for v in &mut next.joints {
        v.z -= advance;
    }
    if let Some(contact) = &mut next.worktop_contact {
        for v in &mut contact.outline {
            v.y -= advance;
        }
    }
    update_bounds(&mut next);
    ((!drawn || drawn_feet_clear_chair(&next, &seat, scene.generator_version))
        && placement_clear_at_seat(scene, &next, columns, support))
    .then_some(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_neighboring_workstation_keeps_the_groom_and_hips_inside_the_backrest() {
        use crate::scene::procedural_indoor::{
            humans::{
                body, build_human,
                poses::contact_tests::{lower_contact, upper_contact},
            },
            objects::{self, chairs},
            validation::validate_layout,
        };
        let room =
            IndoorManifest::generate_with_humans(5_024_748, IndoorLayout::Library, 0.65, 0, 0.45)
                .unwrap();
        validate_layout(&room).unwrap();
        let h = room
            .humans
            .iter()
            .find(|h| h.neighbor && h.chair.is_some())
            .unwrap();
        let chair = &room.objects[h.chair.unwrap()];
        assert!(room.adjoining_chair_clear(chair));
        let height = chairs::seat_surface_height(chair, room.generator_version);
        let frame = objects::build_object(chair);
        for mesh in [build_human(h), body::build_gesturing(h)] {
            assert!(!upper_contact(height, &frame, &mesh));
            assert!(!lower_contact(height, &frame, &mesh, None));
        }
        let mut blocked = chair.clone();
        blocked.position = room.objects[chair.interaction_target.unwrap()].position;
        assert!(!room.adjoining_chair_clear(&blocked));
        blocked.position = chair.position.with_z(room.room_size.z * 0.5 + 0.8);
        assert!(!room.adjoining_chair_clear(&blocked));
    }

    #[test]
    fn pulling_a_chair_back_preserves_the_planted_feet_in_clearance_and_replay() {
        use crate::scene::procedural_indoor::humans::build_human;

        let room =
            IndoorManifest::generate_with_humans(233, IndoorLayout::Mixed, 0., 0, 1.).unwrap();
        let person = room.wearer(10_256_967_066_400_131_502);
        let pose = person.pose_program.as_ref().unwrap();
        let pan = pose.pan_posture.unwrap();
        assert!(pan.forward_m > 0.06 && pan.min_ankle_reach_m.is_some());
        let replay = pose.solve(person.stature, person.build, person.shoulder_width, true);
        for i in [15, 16, 19, 20] {
            assert!(replay[i].distance(person.joints[i]) < 1e-5, "joint {i}");
        }
        let (lo, hi) = build_human(person).bounds();
        assert!(lo.cmpge(person.bounds_min - Vec3::splat(0.001)).all());
        assert!(hi.cmple(person.bounds_max + Vec3::splat(0.001)).all());
    }

    #[test]
    fn settling_the_sleeves_cannot_push_a_seat_into_a_power_lead() {
        for (seed, density, people) in [(393, 0.7, 0.25), (412, 0.65, 1.), (962, 1., 1.)] {
            let scene = IndoorManifest::furnished_557(seed, IndoorLayout::Mixed, density, people);
            let mut checked = 0;
            for lead in scene.objects.iter().filter(|o| o.kind == ObjectKind::Cable) {
                assert!(equipment::cable_route_clear(&scene, lead));
                checked += 1;
            }
            assert!(checked > 0);
        }
    }

    #[test]
    fn a_late_seat_adjustment_leaves_wall_equipment_reachable() {
        for seed in [1651890, 1662067, 1662886] {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45)
                    .unwrap();
            crate::scene::procedural_indoor::validation::validate_layout(&room).unwrap();
            assert!(room.humans.iter().any(|h| h.chair.is_some()));
            if seed == 1651890 {
                // A changed set of laptop users can already occupy the
                // service zone when mounting is attempted. Replay the
                // earlier installation separately below.
                continue;
            }
            let device = room
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::FireExtinguisher)
                .unwrap();
            assert!(equipment::services::mounted_clear(&room, device), "{seed}");
        }

        // Keep the recorded backrest. On the newer matching frame the
        // occupant sits 33 mm farther forward, leaving too little slide
        // to isolate the service-zone check with a 69 mm pull.
        let mut scene = crate::scene::procedural_indoor::humans::fixtures::fitted_seat_at(
            1651890,
            14_295_595_024_270_314_739,
            crate::scene::procedural_indoor::objects::chairs::DINING_FRAMES_VERSION - 1,
        );
        let h = &scene.humans[0];
        let id = h.chair.unwrap();
        let mut seat = scene.objects[id].clone();
        let device = scene.objects.last().unwrap();
        assert_eq!(device.kind, ObjectKind::FireExtinguisher);
        assert!(equipment::services::mounted_clear(&scene, device));
        let step = 0.069;
        seat.position += seat.transform().rotation * Vec3::Z * step;
        assert!(!equipment::services::clears_moved_furniture(
            &scene,
            device,
            &seat,
            seat.bounds()
        ));
        let columns = PlacementStructure::new();
        let fit = SeatFit::new(id, seat.interaction_target.unwrap());
        assert!(pull_chair(&scene, h, &columns, Some(&fit), step).is_none());
        scene.objects.pop();
        assert!(pull_chair(&scene, h, &columns, Some(&fit), step).is_some());
    }

    #[test]
    fn a_matched_backrest_and_late_pull_share_one_seat_travel_budget() {
        use crate::scene::procedural_indoor::{
            humans::{fixtures::fitted_seat_at, poses::PanPosture},
            objects::chairs::DINING_FRAMES_VERSION,
        };
        let mut scene = fitted_seat_at(1651890, 14_295_595_024_270_314_739, DINING_FRAMES_VERSION);
        assert_eq!(
            scene.objects.pop().unwrap().kind,
            ObjectKind::FireExtinguisher
        );
        let h = &scene.humans[0];
        let id = h.chair.unwrap();
        let fit = SeatFit::new(id, scene.objects[id].interaction_target.unwrap());
        let columns = PlacementStructure::new();
        let forward = h
            .pose_program
            .as_ref()
            .unwrap()
            .pan_posture
            .unwrap()
            .forward_m;
        assert!(forward + 0.069 > PanPosture::MAX_SLIDE);
        assert!(pull_chair(&scene, h, &columns, Some(&fit), 0.069).is_none());
        let short = pull_chair(&scene, h, &columns, Some(&fit), 0.035).unwrap();
        let after = short.pose_program.as_ref().unwrap().pan_posture.unwrap();
        assert!((after.forward_m - forward - 0.035).abs() < 1e-6);
        assert!(after.forward_m <= PanPosture::MAX_SLIDE);
    }

    #[test]
    fn easing_the_chair_back_keeps_the_installed_outlet_accessible() {
        let room = IndoorManifest::generate(122, IndoorLayout::Conference, 1., 0).unwrap();
        crate::scene::procedural_indoor::validation::validate_layout(&room).unwrap();
        assert!(room.humans.iter().any(|h| h.chair.is_some()));
        assert!(room
            .objects
            .iter()
            .any(|o| o.kind == ObjectKind::FloorOutlet));
    }

    #[test]
    fn a_loose_chair_can_slide_back_under_an_already_planted_palm() {
        let mut checked = 0;
        for seed in 93009..93020 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.65, 0, 0.85)
                    .unwrap();
            let columns = PlacementStructure::new();
            for h in &scene.humans {
                let Some(w) = &h.worktop_contact else {
                    continue;
                };
                let Some(pan) = h.pose_program.as_ref().and_then(|p| p.pan_posture) else {
                    continue;
                };
                let chair = h.chair.unwrap();
                let advance = 0.018;
                if pan.forward_m + advance > poses::PanPosture::MAX_SLIDE {
                    continue;
                }
                let fit = SeatFit::new(chair, w.table);
                let Some(next) = pull_chair(&scene, h, &columns, Some(&fit), advance) else {
                    continue;
                };
                let table = next.worktop_contact.as_ref().unwrap();
                table.validate(&next, &scene).unwrap();
                assert_eq!(table.palms, w.palms);
                let prior = h.transform();
                let present = next.transform();
                for (a, b) in h.joints.iter().zip(&next.joints) {
                    assert!(
                        prior
                            .transform_point(*a)
                            .distance(present.transform_point(*b))
                            < 1e-5
                    );
                }
                assert!((advance - h.position.distance(next.position)).abs() < 1e-5);
                let mut prop = scene.objects[chair].clone();
                prop.id = scene.objects.len();
                prop.support = Some(chair);
                // A supported prop cannot be silently left in midair.
                prop.solid = false;
                scene.objects.push(prop);
                assert!(pull_chair(&scene, h, &columns, Some(&fit), advance).is_none());
                scene.objects.pop();
                checked += 1;
                if checked == 3 {
                    return;
                }
            }
        }
        panic!("only {checked} chairs provided a free second step");
    }
}
