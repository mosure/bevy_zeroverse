// At a close worktop the edge can cross a sitter's usual forearm path.
// Try resting a hand, drawing both elbows to the sides, or leaning on
// both palms before pulling the chair away. All dimensions are local to
// the seated body, except for the final fit to the actual tabletop.
use super::*;

#[derive(Default)]
pub(in crate::scene::procedural_indoor) struct EdgeReaches(Vec<Reach>);

struct Reach {
    person: IndoorHuman,
    goals: [Option<Vec3>; 2],
}

impl EdgeReaches {
    pub(in crate::scene::procedural_indoor) fn find(
        &mut self,
        seated: &IndoorHuman,
        chair: &IndoorObject,
        table: &IndoorObject,
        clear: impl Fn(&IndoorHuman) -> bool,
    ) -> Option<IndoorHuman> {
        if !matches!(chair.variant, 0..=5 | 9)
            || seated.pose_program.as_ref()?.chair_seat_height_m.is_none()
            || !matches!(
                seated.pose,
                HumanPoseKind::SeatedListening
                    | HumanPoseKind::SeatedTalking
                    | HumanPoseKind::SeatedWorking
            )
        {
            return None;
        }
        for trial in 0..3 {
            if self.0.len() == trial {
                self.0.push(Reach::new(seated, table, trial));
            }
            let reach = &mut self.0[trial];
            if reach.place(chair, table) && clear(&reach.person) {
                return Some(reach.person.clone());
            }
        }
        None
    }
}

impl Reach {
    // At a given table the seat and top heights don't change as the
    // sitter moves sideways or turns. Reuse the shoulder and leg solves.
    fn new(seated: &IndoorHuman, table: &IndoorObject, trial: usize) -> Self {
        let mut h = seated.clone();
        let s = h.stature / 1.75;
        let height = table.position.y + table.size.y - h.position.y;
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"RestEdge") + trial as u64);
        let pose = h.pose_program.as_mut().unwrap();
        pose.stance = pose.stance.min(rng.random_range(0.18..0.25));
        pose.stride = pose.stride.min(rng.random_range(0.0..0.025));
        pose.lean.y = rng.random_range(-0.018..0.097);
        pose.torso_twist *= rng.random_range(0.32..0.84);
        // The wrist supported by the desk is solved again in place().
        // Its opposite hand still needs the seated thigh fit, including
        // on trials where the edge precludes both planted hands.
        if pose.resting_spread.is_none() {
            pose.free_hands = None;
        }
        h.worktop_contact = None;
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        let lead = rng.random_range(0..2);
        let mut goals = [None; 2];
        for (arm, target) in goals.iter_mut().enumerate() {
            let sign = [-1., 1.][arm];
            let wrist = if trial == 2 || (trial == 0 && arm == lead) {
                let p = Vec3::new(
                    sign * rng.random_range(0.125..0.24) * s,
                    height + 0.045 * s,
                    -rng.random_range(0.28..0.415) * s,
                );
                *target = Some(p);
                p
            } else if h.pose == HumanPoseKind::SeatedTalking && rng.random_bool(0.67) {
                Vec3::new(
                    sign * rng.random_range(0.20..0.30) * s,
                    height + rng.random_range(0.20..0.32) * s,
                    -rng.random_range(0.16..0.27) * s,
                )
            } else {
                Vec3::new(
                    sign * rng.random_range(0.19..0.27) * s,
                    h.joints[0].y + rng.random_range(0.045..0.23) * s,
                    -rng.random_range(0.06..0.14) * s,
                )
            };
            aim(&mut h, arm, wrist);
        }
        h.joints =
            h.pose_program
                .as_ref()
                .unwrap()
                .solve(h.stature, h.build, h.shoulder_width, true);
        Self { person: h, goals }
    }

    fn place(&mut self, chair: &IndoorObject, table: &IndoorObject) -> bool {
        let h = &mut self.person;
        h.position = chair.position;
        h.yaw = chair.yaw;
        if self.goals != [None; 2] {
            // Only a supported arm changes. Always solve it from the same
            // shoulder to the new target, including after a failed trial.
            let mut contact = WorktopContact::new(h, table);
            let [upper, lower] = h.arm_lengths();
            let reach = 0.95 * (upper + lower);
            for (arm, goal) in self.goals.into_iter().enumerate() {
                let Some(goal) = goal else {
                    continue;
                };
                let root = h.joints[5 + 4 * arm];
                let Some(wrist) = desk_target(&contact, root, goal, reach, h.stature / 1.75) else {
                    return false;
                };
                if !contact.try_palm(h, arm, wrist, reach) {
                    return false;
                }
            }
            h.worktop_contact = Some(contact);
        }
        update_bounds(h);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sideways_and_failed_reaches_do_not_leave_a_stale_contact() {
        let room =
            IndoorManifest::generate_with_humans(254, IndoorLayout::Mixed, 0.7, 0, 0.7).unwrap();
        let h = room
            .humans
            .iter()
            .find(|h| h.worktop_contact.is_some())
            .unwrap();
        let chair = &room.objects[h.chair.unwrap()];
        let table = &room.objects[chair.interaction_target.unwrap()];
        let mut slide = chair.clone();
        slide.position += slide.transform().rotation * Vec3::X * 0.075;
        slide.yaw += 0.09;
        let mut out = chair.clone();
        out.position += chair.transform().rotation * Vec3::Z * 1.2;
        let mut count = 0;
        for trial in [0, 2] {
            let mut reach = Reach::new(h, table, trial);
            assert!(!reach.place(&out, table));
            if !reach.place(&slide, table) {
                continue;
            }
            let moved = reach.person.worktop_contact.clone().unwrap();
            assert_eq!(
                moved.outline,
                WorktopContact::new(&reach.person, table).outline
            );
            assert!(!reach.place(&out, table));
            assert!(reach.place(chair, table));
            let mut direct = Reach::new(h, table, trial);
            assert!(direct.place(chair, table));
            assert_eq!(reach.person, direct.person);
            assert_ne!(
                reach.person.worktop_contact.as_ref().unwrap().outline,
                moved.outline
            );
            count += 1;
        }
        assert!(count > 0);
    }
}
