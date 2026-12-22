//! Give an unoccupied hand somewhere to rest while waiting. Use the people
//! around the chair rather than its room label to vary the amount of gesture.
use super::*;
use crate::scene::procedural_indoor::{
    humans::{expression::Expression, population::waiting},
    layout::IndoorObject,
    objects::equipment::wires::segment_distance_squared,
};

pub(super) const VERSION: u32 = 550;

// A nearby person ahead or alongside is a more likely conversational partner
// than someone at the far end of a row. This is a pose prior, not a sight test.
fn company(scene: &IndoorManifest, h: &IndoorHuman) -> f32 {
    let forward = (Quat::from_rotation_y(h.yaw) * Vec3::NEG_Z).xz();
    let mut interest = 0_f32;
    for peer in &scene.humans {
        if peer.id == h.id
            || peer.neighbor != h.neighbor
            || (peer.position.y - h.position.y).abs() > 0.45
        {
            continue;
        }
        let d = peer.position.xz() - h.position.xz();
        let r = d.length();
        let near = ((3.25 - r) / 1.9).clamp(0., 1.);
        let ahead = (0.73 + forward.dot(d) / r.max(0.01)).clamp(0., 1.);
        interest = interest.max(near * ahead);
    }
    interest
}

enum Rest {
    Lap(usize),
    Pad(usize),
    Beside(usize),
}

/// A fixed booth cannot slide away from the table. Clearing a tucked
/// sleeve can leave a free hand suspended. Keep good contacts, then try
/// each remaining hand separately once both neighbours have settled.
pub(super) fn booth(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    seat: &IndoorObject,
    chest: &Clearance,
) -> Option<IndoorHuman> {
    let place = h.waiting_seat()?;
    let table = seat.interaction_target?;
    if h.worktop_contact.is_some() || scene.objects[table].kind != ObjectKind::Table {
        return None;
    }
    // A palm can face down while hovering to the side of a thigh.
    // Keep contacts within the pose solver's lap height plus the actual
    // travel available when the trousers and skin are fitted.
    let reach =
        poses::lap::height(0., chest.scale * h.build.sqrt(), chest.scale) + poses::LAP_FIT_TRAVEL_M;
    let supported = |person: &IndoorHuman, arm: usize| {
        let k = 4 * arm;
        let [wrist, palm, hip, knee] = [7, 8, 13, 14].map(|idx| person.joints[k + idx]);
        poses::lap::palm_down(person, &person.joints, arm)
            && segment_distance_squared(wrist, palm, hip, knee) <= f64::from(reach * reach)
    };
    let wrists = [h.joints[7].y, h.joints[11].y];
    let keep = [0, 1].map(|arm| {
        supported(h, arm)
            || (h.pose == HumanPoseKind::SeatedTalking
                && wrists[arm] >= wrists[1 - arm]
                && wrists[arm] - chest.pelvis.y > 0.19 * chest.scale)
    });
    if keep == [true; 2] {
        return None;
    }
    let support = SeatFit::new(seat.id, table);
    let mut fitted: Option<IndoorHuman> = None;
    let mut trial = h.clone();
    for (arm, keep) in keep.into_iter().enumerate() {
        if keep {
            continue;
        }
        let base = fitted.as_ref().unwrap_or(h);
        let mut r = stream(h.seed, u64::from_le_bytes(*b"BoothLap") ^ arm as u64);
        for pass in [2, 5, 0, 3] {
            trial.clone_from(base);
            if !over_thigh(&mut trial, arm, chest, pass, &mut r)
                || !supported(&trial, arm)
                || relaxed::strained(&trial, arm, *chest, scene.generator_version)
                || chest.crowded(&trial.joints, arm, Allowance::loose(1.13))
                || !arm_gap(&trial, chest.scale)
            {
                continue;
            }
            update_bounds(&mut trial);
            if waiting::valid(scene, seat, &trial, place)
                && placement_clear_at_seat(scene, &trial, columns, Some(&support))
            {
                fitted = Some(trial.clone());
                break;
            }
        }
    }
    fitted
}

pub(super) fn rest(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    seat: &IndoorObject,
    chest: &Clearance,
) -> Option<IndoorHuman> {
    let p = h.pose_program.as_ref()?;
    if !matches!(
        h.pose,
        HumanPoseKind::SeatedTalking | HumanPoseKind::SeatedListening
    ) || seat.kind != ObjectKind::Chair
        || !matches!(seat.variant, 0..=5 | 8 | 9)
        || h.worktop_contact.is_some()
        || p.study_target_m.is_some()
        || p.free_hands.is_none()
    {
        return None;
    }
    let raised = [0, 1].map(|arm| {
        let wrist = h.joints[7 + 4 * arm];
        wrist.y - chest.pelvis.y > 0.21 * chest.scale && !poses::lap::palm_down(h, &h.joints, arm)
    });
    if !raised.contains(&true) {
        return None;
    }
    let speaking = h.pose == HumanPoseKind::SeatedTalking;
    let peer = company(scene, h);
    let mut r = stream(h.seed, u64::from_le_bytes(*b"WaitSide"));
    let both = raised == [true; 2];
    let chance = if both { 0.87 } else { 0.48 };
    if r.random::<f32>() >= chance * (1. - peer * if speaking { 0.85 } else { 0.35 }) {
        return None;
    }
    let lead: usize = if both {
        r.random_range(0..2)
    } else {
        usize::from(raised[1])
    };
    let pair = both && r.random::<f32>() < 0.68 - 0.41 * peer;
    let mut trial = h.clone();
    let mut fitted: Option<IndoorHuman> = None;
    for arm in [lead, 1 - lead] {
        if !raised[arm] || (!pair && fitted.is_some()) {
            break;
        }
        let base = fitted.as_ref().unwrap_or(h);
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"WaitHand") ^ arm as u64);
        // A wrist can lie across either thigh, balance on the upholstery,
        // or fall alongside the chair. Give both sides their own preference.
        let padded = chest.pad.is_some();
        let outside = rng.random_bool(if padded { 0.35 } else { 0.24 });
        let prefer_pad = padded && rng.random_bool(0.6);
        let phase = rng.random_range(0..4);
        // Alternate between the armrest and lap. A hanging arm should not
        // always be the last resort, especially on an open chair.
        let options = (0..4)
            .flat_map(|pass| {
                let k = (phase + pass) % 4;
                let pad = padded.then_some(Rest::Pad(k));
                let lap = Some(Rest::Lap(k));
                let side = Some(Rest::Beside(k + 3));
                let [a, b] = if prefer_pad { [pad, lap] } else { [lap, pad] };
                if outside {
                    [side, a, b]
                } else {
                    [a, b, side]
                }
            })
            .flatten();
        for reach in options {
            trial.joints.clone_from(&base.joints);
            trial.pose_program.clone_from(&base.pose_program);
            trial.pose_program.as_mut()?.index_extension[arm] = 0.;
            let ok = match reach {
                Rest::Beside(k) => {
                    let edge = chest.pad.map_or(seat.size.x * 0.5, |(_, hi)| hi.x);
                    relaxed::outside(&mut trial, arm, chest, k, edge)
                }
                Rest::Pad(k) => padded::over_pad(&mut trial, arm, chest, k),
                Rest::Lap(k) => {
                    over_thigh(&mut trial, arm, chest, k, &mut rng)
                        && fold_back(&mut trial, arm, chest)
                }
            };
            // An unusually high armrest under a short visitor can hold
            // the hand at chest height, barely lower than a gesture.
            if !ok
                || trial.joints[7 + 4 * arm].y - chest.pelvis.y > 0.24 * chest.scale
                || relaxed::strained(&trial, arm, *chest, scene.generator_version)
                || !arm_gap(&trial, chest.scale)
            {
                continue;
            }
            if matches!(reach, Rest::Beside(_)) {
                relaxed::resting_hand(&mut trial, arm);
            }
            update_bounds(&mut trial);
            if placement_clear_at_seat(scene, &trial, columns, None) {
                fitted = Some(trial.clone());
                break;
            }
        }
    }
    let mut fitted = fitted?;
    if speaking
        && [7, 11]
            .into_iter()
            .all(|w| fitted.joints[w].y - chest.pelvis.y < 0.25 * chest.scale)
        && r.random::<f32>() < 0.82 * (1. - peer)
    {
        fitted.pose = HumanPoseKind::SeatedListening;
        fitted.pose_program.as_mut()?.expression = Some(Expression::sample(h.seed, fitted.pose));
    }
    Some(fitted)
}

// A hand planted towards the kneecap puts the heel of a loose sleeve on
// the thicker end of the thigh, especially as the torso turns. Leave room
// for the fingers by bringing the wrist back along the leg roughly one
// palm length. Check the new elbow against the chair and shirt again.
fn fold_back(h: &mut IndoorHuman, arm: usize, chest: &Clearance) -> bool {
    let k = 5 + 4 * arm;
    let hip = k + 8;
    let [root, elbow, wrist, palm] = [k, k + 1, k + 2, k + 3].map(|j| h.joints[j]);
    // An elbow well above the wrist already gives the sleeve room.
    // Keep that longer reach, especially on a seat with high armrests.
    if elbow.y - wrist.y >= 0.20 * elbow.distance(wrist) {
        return true;
    }
    let target = wrist - 0.18 * (h.joints[hip + 1] - h.joints[hip]);
    let (e, w) = poses::two_bone(
        root,
        target,
        elbow - root,
        root.distance(elbow),
        elbow.distance(wrist),
    );
    h.joints[k + 1] = e;
    h.joints[k + 2] = w;
    h.joints[k + 3] = w + (palm - wrist);
    poses::lap::palm_down(h, &h.joints, arm)
        && chest.clear_elbow(&mut h.joints, arm, Allowance::loose(1.115))
}

// Include fingers beyond the last palm joint. The two hands can choose
// inward reaches independently, especially on a narrow chair.
fn arm_gap(h: &IndoorHuman, scale: f32) -> bool {
    let sides = [6, 10].map(|i| {
        let [elbow, wrist, palm] = [i, i + 1, i + 2].map(|k| h.joints[k]);
        [(elbow, wrist, 0.053), (wrist, 2. * palm - wrist, 0.042)]
    });
    sides[0].iter().all(|&(a, b, r)| {
        sides[1].iter().all(|&(c, d, s)| {
            segment_distance_squared(a, b, c, d) > f64::from((r + s) * scale).powi(2)
        })
    })
}
