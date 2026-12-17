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
    let hip_radius = 0.116 * s.sqrt() + 0.048 * build + 0.054 * (build - 0.05).max(0.);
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
        _ => 0.,
    };
    let height = ((space.rise - 0.255) / 0.12).clamp(0., 1.);
    // On a narrow back the projecting corner meets the wearer's flank
    // well before the centre of the backrest meets their spine.
    let overhang = (0.5 * h.shoulder_width - space.sides.1.x).max(0.);
    let radius = 0.142 * s + 0.055 * build + (0.151 + overhang) * twist + allowance + tail * height;
    let upper = (radius - space.shoulder - pan.forward_m + 0.30 * pose.lean.y).max(0.) * height;
    let need = upper.max(hip);
    // Leave room for the outside of a dressed hip and the armrest post
    // when a broad occupant would otherwise lean into a narrow pad.
    let lateral = pad.map_or(pose.weight_shift, |(lo, _)| {
        let free = (lo.x - 0.203 * s * h.build.sqrt() - 0.010).max(0.);
        pose.weight_shift.clamp(-free, free)
    });
    if need < 0.003 && (pose.weight_shift - lateral).abs() < 0.002 {
        return None;
    }
    let available = poses::PanPosture::MAX_SLIDE - pan.forward_m;
    let advance = need.min(available);
    let mut next = h.clone();
    let mut attempt = |forward: f32, upper: f32| {
        let mut p = pose.clone();
        p.weight_shift = lateral;
        p.pan_posture.as_mut().unwrap().forward_m =
            (pan.forward_m + forward).min(poses::PanPosture::MAX_SLIDE);
        let hinge = ((upper - forward).max(0.) / (0.30 * s)).min(0.185);
        p.lean.y -= hinge.min((p.lean.y + 0.265).max(0.));
        next.joints = p.solve(h.stature, h.build, h.shoulder_width, true);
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
    if attempt(advance, upper) {
        return Some(next);
    }
    if advance > 0.008 && support.is_some() {
        if let Some(pulled) = pull_chair(scene, h, columns, support, advance) {
            return Some(pulled);
        }
    }
    if (advance > 0.008 && upper > 0.008 && attempt(0., upper))
        || (need > 0.012 && attempt(advance * 0.45, upper * 0.45))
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
    let remaining = poses::PanPosture::MAX_SLIDE - h.pose_program.as_ref()?.pan_posture?.forward_m;
    if !(advance > 0. && advance <= remaining) {
        return None;
    }
    let mut seat = scene.objects[id].clone();
    if seat.neighbor || seat.support.is_some() {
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
        if equipment::services::is_wall_service(o)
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
    }) || !scene.placement_clear_with_structure(&seat, 0.014, false, columns)
    {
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
        let (a, b) = o.bounds();
        a.cmplt(hi).all() && b.cmpgt(lo).all()
    }) {
        return None;
    }
    let mut next = h.clone();
    next.position = seat.position;
    let pose = next.pose_program.as_mut()?;
    let pan = pose.pan_posture.as_mut()?;
    pan.forward_m = (pan.forward_m + advance).min(poses::PanPosture::MAX_SLIDE);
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
    fn settling_the_sleeves_cannot_push_a_seat_into_a_power_lead() {
        for (seed, density, people) in [(393, 0.7, 0.25), (412, 0.65, 1.), (962, 1., 1.)] {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, density, 0, people)
                    .unwrap();
            crate::scene::procedural_indoor::validation::validate_layout(&scene).unwrap();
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
            let device = room
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::FireExtinguisher)
                .unwrap();
            assert!(room.humans.iter().any(|h| h.chair.is_some()));
            assert!(equipment::services::mounted_clear(&room, device), "{seed}");
            crate::scene::procedural_indoor::validation::validate_layout(&room).unwrap();
        }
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
