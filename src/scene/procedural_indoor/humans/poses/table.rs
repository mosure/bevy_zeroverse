//! Resting hands at a shared table. Targets are relative to the sitter's
//! actual thigh, so a deep seat or a short participant keeps a plausible reach.
use super::*;

pub(in super::super) const VERSION: u32 = 435;

pub(in super::super) fn rest_hands(h: &mut IndoorHuman, proposal: u64, version: u32) -> bool {
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"TableLap"));
    let lead: usize = rng.random_range(0..2);
    let draw: f32 = rng.random();
    let mut hands = [false; 2];
    match proposal {
        0 => {
            let (both, any) = match h.pose {
                HumanPoseKind::SeatedTalking
                    if version >= super::super::activity::facial::VERSION =>
                {
                    (0.15, 0.95)
                }
                HumanPoseKind::SeatedTalking => (0.12, 0.86),
                HumanPoseKind::SeatedListening => (0.53, 0.91),
                HumanPoseKind::SeatedWorking => (0., 0.54),
                _ => return false,
            };
            hands[lead] = draw < both;
            hands[1 - lead] = draw < any;
        }
        // Keep an expressive or working hand available. Try the other side
        // if the first conflicts with an armrest, neighbour or table edge.
        1 | 2 => hands[if proposal == 1 { 1 - lead } else { lead }] = true,
        3 if h.pose != HumanPoseKind::SeatedWorking => hands = [true; 2],
        _ => return false,
    }
    let Some(pose) = h.pose_program.as_mut().filter(|_| hands != [false; 2]) else {
        return false;
    };
    let s = h.stature / 1.75;
    let torso = pose.torso_rotation().inverse();
    for (i, &rest) in hands.iter().enumerate() {
        if rest {
            let hip = 13 + 4 * i;
            let along = rng.random_range(0.32..0.77);
            let thigh = h.joints[hip].lerp(h.joints[hip + 1], along);
            let side = [-1., 1.][i];
            // Between the lap and a raised speaking gesture, a participant
            // can hold a forearm loosely beside the waist, clear of the table.
            let relaxed = if h.pose == HumanPoseKind::SeatedTalking
                && proposal == 0
                && draw >= 0.86
                && version >= super::super::activity::facial::VERSION
            {
                0.165..0.225
            } else {
                0.105..0.163
            };
            let goal = thigh
                + s * Vec3::new(
                    side * rng.random_range(-0.01..0.065),
                    rng.random_range(relaxed) * h.build.sqrt(),
                    0.,
                );
            pose.aim_wrist(i, torso * (goal - h.joints[5 + 4 * i]), h.stature);
        }
    }
    true
}
