//! Select an available arm, then try the other independently. Each seat
//! consumes its own stream even when several people use the same table.
use super::*;
use crate::scene::procedural_indoor::layout::IndoorObject;

pub(super) struct Plan {
    pub lead: usize,
    pub both: bool,
    pub reach: f64,
    pub edge: bool,
    pub reading: bool,
    pub rng: ChaCha8Rng,
}

// Fit the pose before directing the gaze. A page target has not yet
// been written to the wearer when the final sleeves are checked.
pub(super) fn follows_page(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    seat: &IndoorObject,
    table: &IndoorObject,
) -> bool {
    matches!(
        h.pose,
        HumanPoseKind::SeatedWorking | HumanPoseKind::SeatedListening
    ) && scene.objects.iter().any(|o| {
        o.interaction_target == Some(seat.id)
            && o.support == Some(table.id)
            && matches!(o.kind, ObjectKind::Notebook | ObjectKind::Notepad)
    })
}

pub(super) fn plan(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    seat: &IndoorObject,
    table: &IndoorObject,
    raised: [bool; 2],
    padded: bool,
    round: Round,
) -> Option<Plan> {
    let pair = raised == [true; 2];
    let study = scene.has_study_places(table);
    let meal = !study && scene.generator_version >= 499 && scene.dining_venue(table).is_some();
    // Only a book at this seat motivates a two-handed reading pose.
    // Other students, including speakers, keep independent gestures.
    let reading = round == Round::Settled && study && padded && follows_page(scene, h, seat, table);
    // Ordinary study and dining poses are fitted once while seating.
    // Only a remaining high hand beside a book merits another attempt.
    if round == Round::Settled && (meal || (study && !reading)) {
        return None;
    }
    let key = if study {
        *b"SeatRest"
    } else if meal {
        // At a place setting keep at least one hand free for the meal.
        if !pair
            || scene.objects.iter().any(|o| {
                o.kind == ObjectKind::Laptop
                    && o.support == Some(table.id)
                    && o.interaction_target == Some(seat.id)
            })
        {
            return None;
        }
        *b"MealRest"
    } else if round == Round::Settled
        && (!table.neighbor
            || (table.kind == ObjectKind::Desk && scene.generator_version >= desk::VERSION))
        && h.waiting_seat().is_none()
        && matches!(table.kind, ObjectKind::Table | ObjectKind::Desk)
    {
        *b"WorkRest"
    } else {
        return None;
    };
    let mut rng = stream(h.seed, u64::from_le_bytes(key));
    let lead = if pair {
        rng.random_range(0..2)
    } else {
        usize::from(raised[1])
    };
    let (both, reach) = if study {
        let both = match h.pose {
            HumanPoseKind::SeatedTalking if pair => rng.random_bool(0.21),
            HumanPoseKind::SeatedListening => rng.random_bool(0.87),
            HumanPoseKind::SeatedWorking => rng.random_bool(0.81),
            _ => return None,
        };
        (
            both,
            if h.pose == HumanPoseKind::SeatedWorking {
                0.83
            } else {
                0.53
            },
        )
    } else if meal {
        let chance = match h.pose {
            HumanPoseKind::SeatedTalking => 0.68,
            HumanPoseKind::SeatedListening => 0.91,
            HumanPoseKind::SeatedWorking => 0.81,
            _ => return None,
        };
        if !rng.random_bool(chance) {
            return None;
        }
        (false, 0.44)
    } else {
        // Clearing a crowded desk on entry often requires lifting both
        // hands. Once seated, a speaker can keep the remaining gesture,
        // a listener may sit back and a worker tends toward the desktop.
        // A single high hand alongside a low one is already a useful pose.
        let (two_up, one_up, second, surface) = match h.pose {
            HumanPoseKind::SeatedTalking => (0.76, 0., 0.12, 0.50),
            HumanPoseKind::SeatedListening => (0.94, 0.18, 0.62, 0.39),
            HumanPoseKind::SeatedWorking => (0.96, 0.36, 0.78, 0.87),
            _ => return None,
        };
        if !rng.random_bool(if pair { two_up } else { one_up }) {
            return None;
        }
        (pair && rng.random_bool(second), surface)
    };
    let edge = !study
        && !meal
        && pair
        && matches!(
            h.pose,
            HumanPoseKind::SeatedWorking | HumanPoseKind::SeatedListening
        );
    Some(Plan {
        lead,
        both: both || reading,
        reach,
        edge,
        reading,
        rng,
    })
}
