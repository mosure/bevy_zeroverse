//! An occupied table edge can rule out both low gestures during insertion.
//! Fit each arm against the settled layout so that a book, plate or armrest
//! need only rule out one reach.
use super::*;
use crate::scene::procedural_indoor::humans::{
    contact::WorktopContact, population::desk::desk_target,
};

pub(super) mod corner;
mod intent;
mod padded;
mod sleeves;
#[cfg(test)]
mod tests;

#[derive(PartialEq, Eq, Clone, Copy)]
pub(super) enum Round {
    Seating,
    Settled,
}

pub(super) fn finish(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    Support { pad, back }: Support,
) -> Option<IndoorHuman> {
    if h.worktop_contact
        .as_ref()
        .is_some_and(|w| w.palms == [true; 2])
    {
        return None;
    }
    let chair = h.chair?;
    let seat = scene.objects.get(chair)?;
    let waiting = h.waiting_seat().is_some();
    if !waiting && seat.kind != ObjectKind::Chair {
        return None;
    }
    let station = seat.interaction_target.filter(|&i| {
        !waiting && matches!(scene.objects[i].kind, ObjectKind::Table | ObjectKind::Desk)
    });
    let chest = Clearance::for_seat(h, pad, back.map(|b| b.sides))?;
    let table = station.map(|t| SeatFit::new(chair, t));
    let resting = table
        .as_ref()
        .and_then(|fit| relax(scene, h, columns, fit, &chest, Round::Settled));
    let wearer = resting.as_ref().unwrap_or(h);
    let Some(limits) = sleeves::limits(wearer, chest, station.is_some(), waiting) else {
        return resting;
    };
    relieve(scene, wearer, columns, table.as_ref(), chest, Some(limits)).or(resting)
}

pub(super) fn relax(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    fit: &SeatFit,
    chest: &Clearance,
    round: Round,
) -> Option<IndoorHuman> {
    let seat = scene.objects.get(h.chair?)?;
    let table = scene.objects.get(seat.interaction_target?)?;
    h.pose_program.as_ref()?.free_hands?;
    let height = table.position.y + table.size.y - h.position.y;
    let raised = [0, 1].map(|arm| {
        !h.worktop_contact.as_ref().is_some_and(|w| w.palms[arm])
            && !poses::lap::palm_down(h, &h.joints, arm)
            && h.joints[7 + 4 * arm].y > height + 0.08 * chest.scale
    });
    if !raised.contains(&true) {
        return None;
    }
    let intent::Plan {
        lead,
        both,
        reach,
        edge,
        fold,
        mut rng,
    } = intent::plan(scene, h, seat, table, raised, chest.pad.is_some(), round)?;
    let mut next: Option<IndoorHuman> = None;
    let mut trial = h.clone();
    let worktop = std::cell::OnceCell::new();
    // Only try the tighter poses after outright failure of the natural
    // reaches. A near-edge palm fits beside some laptops. A folded
    // forearm can relax in front of the worktop without touching it.
    let pad_end = if chest.pad.is_some() { 9 } else { 6 };
    let edge_end = pad_end + if edge { 4 } else { 0 };
    let trials = edge_end + if fold { padded::FOLDED_POSES } else { 0 };
    for arm in [lead, 1 - lead] {
        if !raised[arm] {
            continue;
        }
        let desk_first = rng.random_bool(reach);
        // The first four trials alternate between the lap and the
        // desk. Then try a deep knee bay and a tight one. A chair
        // with arms offers one more place to lower the forearm.
        for pass in 0..trials {
            if pass != 0 || arm != lead && next.is_none() {
                // Only the joints, pose and contact can be changed below.
                // Keep the settled arm and reuse the joint allocation.
                let base = next.as_ref().unwrap_or(h);
                trial.joints.clone_from(&base.joints);
                trial.pose_program.clone_from(&base.pose_program);
                trial.worktop_contact.clone_from(&base.worktop_contact);
            }
            let ok = if pass < 4 && (pass % 2 == 0) == desk_first {
                let contact = worktop.get_or_init(|| WorktopContact::new(h, table));
                plant(&mut trial, arm, chest, contact, pass >= 2, &mut rng)
            } else if pass < 6 {
                over_thigh(&mut trial, arm, chest, pass, &mut rng)
            } else if pass < pad_end {
                padded::over_pad(&mut trial, arm, chest, pass - 6)
            } else if pass < edge_end {
                let contact = worktop.get_or_init(|| WorktopContact::new(h, table));
                near_edge(&mut trial, arm, chest, contact, pass - pad_end)
            } else {
                padded::fold_in(&mut trial, arm, chest, height, pass - edge_end)
            };
            if ok {
                update_bounds(&mut trial);
                if placement_clear_at_seat(scene, &trial, columns, Some(fit)) {
                    if !both || arm != lead || !raised[1 - lead] {
                        return Some(trial);
                    }
                    next = Some(trial.clone());
                    break;
                }
            }
        }
    }
    next
}

fn plant(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    worktop: &WorktopContact,
    wide: bool,
    rng: &mut ChaCha8Rng,
) -> bool {
    let s = chest.scale;
    let side = [-1., 1.][arm];
    const WIDE_REACH_M: f32 = 318. / 1000.;
    let lateral = if wide {
        0.25..WIDE_REACH_M
    } else {
        0.18..0.245
    };
    let aim = Vec3::new(
        side * rng.random_range(lateral) * s,
        worktop.height + 0.045 * s,
        -rng.random_range(0.30..0.415) * s,
    );
    place_palm(h, arm, chest, worktop, aim, false)
}

fn near_edge(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    worktop: &WorktopContact,
    pass: usize,
) -> bool {
    let mut rng = stream(
        h.seed,
        u64::from_le_bytes(*b"DeskEdge") ^ (arm * 8 + pass) as u64,
    );
    let lateral = match pass {
        0 => 0.095..0.171,
        1 => 0.30..0.363,
        2 => 0.18..0.239,
        _ => 0.251..0.30,
    };
    let s = chest.scale;
    let aim = Vec3::new(
        [-1., 1.][arm] * rng.random_range(lateral) * s,
        worktop.height + 0.045 * s,
        -rng.random_range(0.174..0.27) * s,
    );
    place_palm(h, arm, chest, worktop, aim, true)
}

fn place_palm(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    worktop: &WorktopContact,
    aim: Vec3,
    short: bool,
) -> bool {
    let k = 5 + 4 * arm;
    let [upper, forearm] = h.arm_lengths();
    let reach = 0.95 * (upper + forearm);
    let origin = h.joints[k];
    let Some(wrist) = desk_target(worktop, origin, aim, reach, chest.scale) else {
        return false;
    };
    // A planted elbow is solved again during skinning. Require a fit
    // without swivelling it away from the support solution.
    let mut contact = h.worktop_contact.take().unwrap_or_else(|| worktop.clone());
    if !contact.try_palm(h, arm, wrist, reach)
        || chest.crowded(&h.joints, arm, Allowance::loose(1.115))
    {
        return false;
    }
    if short {
        // A very close wrist can turn sharply back on the forearm
        // or put both hands across the centre of the keyboard.
        let hand = h.joints[k + 3] - wrist;
        let forward = (wrist - h.joints[k + 1]).normalize_or_zero();
        if [-1., 1.][arm] * (wrist + 2. * hand).x < 0.034 * chest.scale
            || forward.dot(hand) < 0.39 * hand.length()
        {
            return false;
        }
    }
    h.worktop_contact = Some(contact);
    h.pose_program.as_mut().unwrap().aim_wrist(
        arm,
        chest.from_person * (wrist - origin),
        h.stature,
    );
    true
}

fn over_thigh(
    h: &mut IndoorHuman,
    arm: usize,
    chest: &Clearance,
    pass: usize,
    rng: &mut ChaCha8Rng,
) -> bool {
    let hip = 13 + arm * 4;
    let side = [-1., 1.][arm];
    let (along, across) = match pass {
        0 | 1 => (0.51..0.72, -0.015..0.057),
        2 | 3 => (0.27..0.49, -0.015..0.057),
        4 => (0.74..1.0, 0.037..0.079),
        _ => (0.297..0.397, 0.041..0.084),
    };
    let t = rng.random_range(along);
    let offset = rng.random_range(across);
    let above = rng.random_range(0.103..0.141) * h.build.sqrt();
    let margin = if pass < 4 {
        Allowance::loose(1.115)
    } else {
        // A low elbow passes alongside the pad. Reducing the gap to
        // the shirt is fine, but a thick sleeve cannot fit through the pad.
        Allowance::loose(1.09)
    };
    let goal = h.joints[hip].lerp(h.joints[hip + 1], t)
        + chest.scale * Vec3::new(side * offset, above, 0.);
    let k = 5 + arm * 4;
    let pose = h.pose_program.as_mut().unwrap();
    pose.aim_wrist(arm, chest.from_person * (goal - h.joints[k]), h.stature);
    let points = pose.solve(h.stature, h.build, h.shoulder_width, true);
    h.joints[k + 1..k + 4].copy_from_slice(&points[k + 1..k + 4]);
    if !poses::lap::palm_down(h, &h.joints, arm) {
        return false;
    }
    let elbow = h.joints[k + 1];
    if chest.clear_elbow(&mut h.joints, arm, margin) {
        return true;
    }
    // Turning the hand in over the knee lets a forearm pass the pad
    // without kinking the wrist. Keep the shoulder, wrist and palm
    // height. Stop well short of crossing the other hand.
    let wrist = h.joints[k + 2];
    let hand = h.joints[k + 3] - wrist;
    let Some(axis) = (wrist - h.joints[k]).try_normalize() else {
        return false;
    };
    if chest.pad.is_none() {
        return false;
    }
    for bend in [0.66, 0.88, 1.06, 1.23, 1.38] {
        let turn = Quat::from_axis_angle(axis, -side * bend);
        let joint = h.joints[k] + turn * (elbow - h.joints[k]);
        let forward = (wrist - joint).normalize_or_zero();
        let lateral = (-side * forward.x).atan2(-forward.z).clamp(0., 0.88);
        let (sin, cos) = lateral.sin_cos();
        let flat = hand.xz().length();
        let next = Vec3::new(-side * sin * flat, hand.y, -cos * flat);
        if forward.dot(next) < 0.86 * hand.length()
            || side * (wrist + 1.8 * next).x < 0.012 * chest.scale
        {
            continue;
        }
        h.joints[k + 1] = joint;
        h.joints[k + 3] = wrist + next;
        if !chest.crowded(&h.joints, arm, margin) {
            return true;
        }
    }
    false
}
