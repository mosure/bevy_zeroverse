//! A final check for a sleeve trapped by a narrow armrest, a shared bay
//! or a nearby table edge. Let every neighbour finish adjusting their
//! seat first. Only the offending arm may change in this pass.
use super::*;

pub(super) fn limits(
    h: &IndoorHuman,
    mut chest: Clearance,
    station: bool,
    waiting: bool,
) -> Option<[Option<Allowance>; 2]> {
    // Clothing has a physical thickness. On a small person it can lose
    // a few millimetres of space at either side of a pad even when the
    // scaled arm cleared it. Use the chair profile retained during fitting.
    let size = chest.scale * chest.girth;
    let narrow = size * Allowance::loose(1.).sleeve_m < 0.053;
    if !station && !waiting && !narrow && chest.scale >= 1. {
        return None;
    }
    if !narrow {
        chest.pad = None;
    }
    chest.back = None;
    let check = [0, 1].map(|arm| {
        if h.worktop_contact.as_ref().is_some_and(|w| w.palms[arm]) {
            return None;
        }
        let k = 5 + 4 * arm;
        let local = |j: usize| chest.from_person * (h.joints[j] - chest.pelvis) / chest.scale;
        let elbow: Vec3 = local(k + 1);
        let wrist: Vec3 = local(k + 2);
        let inward = (1. - wrist.x.abs() / 0.124).max(0.);
        let over_lap = inward > 0.
            && wrist.y < 0.19 + 0.05 * inward
            && elbow.y < 0.22 + 0.28 * (1. - chest.scale).max(0.)
            && elbow.z > -0.21;
        // Keep the initial margin through the entire search. Moving the
        // elbow a little higher must not shrink the allowed sleeve width.
        let mut margin = Allowance::loose(1.115);
        if over_lap {
            margin.ribs = margin.ribs.max((1.11 / chest.scale).min(1.26));
        }
        if chest.pad.is_some() {
            // At the front corner a cuff can touch after the skin
            // settles into the cushion. Use the full vertical travel
            // both here and while testing every possible elbow swivel.
            margin.sleeve_m = margin.sleeve_m.max((0.053 / size).min(0.076));
            margin.full_pan_travel = true;
        }
        let near = (station || waiting || over_lap)
            && chest.distance_squared(&h.joints, arm) < margin.ribs.powi(2);
        let pinched = chest.hits_pad(&h.joints, arm, margin);
        if pinched {
            // A swivel away from the pad turns the forearm towards
            // the chest. Reserve the jacket's actual depth even if
            // the elbow rises or the hand leaves the lap.
            let cloth = crate::scene::procedural_indoor::humans::clearance::chest_ease_m(h);
            margin.ribs = margin
                .ribs
                .max(1. + cloth / (Clearance::RIB_RADIUS_M * size));
        }
        (near || pinched).then_some(margin)
    });
    check.iter().any(Option::is_some).then_some(check)
}
