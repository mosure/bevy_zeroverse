//! Oblique desks. A near corner can lie straight under the elbow while
//! the opposite hand is already at rest. Try the worktop, then let the
//! elbow lead a short gesture over it. Leave the shoulder and seat fixed.
use super::*;

pub(in super::super) fn clear(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    fit: &SeatFit,
    chest: &Clearance,
    arm: usize,
    margin: Allowance,
) -> Option<IndoorHuman> {
    let seat = scene.objects.get(h.chair?)?;
    let table = scene.objects.get(seat.interaction_target?)?;
    let top = WorktopContact::new(h, table);
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"DeskTurn") ^ arm as u64);
    let mut trial = h.clone();
    let s = chest.scale;
    let side = [-1., 1.][arm];
    if chest.pad.is_some() {
        // When a lower sleeve touches the pad, try folding it over
        // the free part of the lap before reaching across the desk.
        for pass in 0..padded::FOLDED_POSES {
            trial.clone_from(h);
            if padded::fold_in(&mut trial, arm, chest, top.height, pass)
                && !chest.crowded(&trial.joints, arm, margin)
            {
                update_bounds(&mut trial);
                if placement_clear_at_seat(scene, &trial, columns, Some(fit)) {
                    return Some(trial);
                }
            }
        }
    }
    // Lead toward the middle, then outward along the diagonal edge.
    // desk_target clips the reach to this exact desktop and the arm span.
    for (offset, reach) in [
        (0.20, 0.38),
        (0.35, 0.16),
        (0.29, 0.34),
        (0.09, 0.46),
        (0.103, 0.42),
        (0.079, 0.495),
    ] {
        trial.clone_from(h);
        let aim = Vec3::new(
            side * (offset + rng.random_range(-0.003..0.003)) * s,
            top.height + 0.045 * s,
            -(reach + rng.random_range(-0.018..0.018)) * s,
        );
        if place_palm(&mut trial, arm, chest, &top, aim, true)
            && !chest.crowded(&trial.joints, arm, margin)
        {
            update_bounds(&mut trial);
            if placement_clear_at_seat(scene, &trial, columns, Some(fit)) {
                return Some(trial);
            }
        }
    }

    // A laptop, plant or another seat can rule out every palm contact.
    // Place the elbow just clear of the edge even as the hips settle,
    // then bring the hand inward. Avoid pointing across the other arm.
    let k = 5 + 4 * arm;
    let shoulder = h.joints[k];
    let [upper, lower] = h.arm_lengths();
    let hand = h.joints[k + 3].distance(h.joints[k + 2]);
    let travel = poses::SEAT_FIT_TRAVEL_M;
    let room = travel + 0.025 * s + (0.095 * h.build + 0.025 * s + 0.008).hypot(travel);
    // In the last arc the forearm turns upright. Keep the raised
    // hand forward of the head rather than folding back into the chest.
    for pass in 0..16 {
        let upright = pass >= 12;
        let lift = if upright {
            upper * rng.random_range(0.21..0.26)
        } else {
            top.height + room + rng.random_range(0.009..0.043) * s - shoulder.y
        };
        if lift > 0.26 * upper {
            continue;
        }
        let outward: f32 = if upright {
            rng.random_range(-0.085..0.2)
        } else {
            match pass % 4 {
                0 => rng.random_range(0.262..0.31),
                3 => rng.random_range(0.18..0.38),
                1 => rng.random_range(0.41..0.62),
                _ => rng.random_range(0.03..0.18),
            }
        };
        let reach = (upper * upper - lift * lift).max(0.).sqrt();
        if reach < 0.65 * upper {
            continue;
        }
        let elbow =
            shoulder + Vec3::new(side * outward.sin() * reach, lift, -outward.cos() * reach);
        let turn: f32 = rng.random_range(0.73..0.97);
        let rise: f32 = if upright {
            rng.random_range(0.936..0.989)
        } else if pass < 6 {
            rng.random_range(0.12..0.41)
        } else {
            rng.random_range(0.43..0.70)
        };
        let direction = Vec3::new(-side * turn.sin(), 0., -turn.cos()) * (1. - rise * rise).sqrt()
            + Vec3::Y * rise;
        let wrist = elbow + direction * lower;
        let palm = wrist + direction * hand;
        if side * palm.x < 0.02 * s || (elbow - shoulder).dot(direction).abs() > 0.76 * upper {
            continue;
        }
        trial.clone_from(h);
        if padded::aim(&mut trial, arm, chest, [elbow, wrist, palm])
            && !chest.crowded(&trial.joints, arm, margin)
        {
            update_bounds(&mut trial);
            if placement_clear_at_seat(scene, &trial, columns, Some(fit)) {
                return Some(trial);
            }
        }
    }
    None
}
