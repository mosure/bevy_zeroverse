//! The table, seat height and person stay fixed during chair insertion.
//! An unassisted local pose therefore has the same skin and clothing bounds
//! at every trial. Refit contact against the real table at each transform.
use super::*;
use crate::scene::procedural_indoor::layout::{IndoorObject, SeatFit};
use std::cell::OnceCell;

type Part = (Vec3, Vec3, f32);

pub(super) struct Shape {
    pub body: Vec<Part>,
    at_table: OnceCell<Vec<Part>>,
}

impl Shape {
    pub fn at_table(&self, h: &IndoorHuman) -> &[Part] {
        self.at_table
            .get_or_init(|| collision_capsules_inner(h, true))
    }
}

struct Trial {
    free: IndoorHuman,
    shape: Shape,
    palms: bool,
}

/// Owned by one occupied seat search. There is no cross-person or scene cache.
#[derive(Default)]
pub(in super::super) struct SeatPoses(Vec<Trial>);

impl Trial {
    fn new(original: &IndoorHuman, table: &IndoorObject, index: u64, version: u32) -> Self {
        let mut free = original.clone();
        let palms = worktop_pose(&mut free, table, index, version);
        let body = collision_capsules(&free);
        bounds_from_capsules(&mut free, &body);
        Self {
            free,
            shape: Shape {
                body,
                at_table: OnceCell::new(),
            },
            palms,
        }
    }

    fn place(
        &mut self,
        chair: &IndoorObject,
        table: &IndoorObject,
        index: u64,
        fit: &SeatFit,
        version: u32,
    ) -> Option<IndoorHuman> {
        debug_assert_eq!(chair.position.y, self.free.position.y);
        self.free.position = chair.position;
        self.free.yaw = chair.yaw;
        if self.palms {
            let mut planted = self.free.clone();
            contact::plan(&mut planted, table, index, fit.worktop(table, version));
            if planted.worktop_contact.is_some() {
                update_bounds(&mut planted);
                return Some(planted);
            }
        }
        None
    }
}

impl SeatPoses {
    pub(in super::super) fn first_clear(
        &mut self,
        scene: &IndoorManifest,
        original: &IndoorHuman,
        chair: &IndoorObject,
        table: &IndoorObject,
        columns: &PlacementStructure,
        fit: &SeatFit,
    ) -> Option<IndoorHuman> {
        let count = match original.pose {
            HumanPoseKind::SeatedWorking => WORKTOP_POSE_ATTEMPTS,
            HumanPoseKind::SeatedTalking => 3,
            _ if original.fitted_pan_height().is_some() => FITTED_LISTENER_POSES,
            _ => 1,
        };
        (0..count).find_map(|index| {
            if self.0.len() == index as usize {
                self.0
                    .push(Trial::new(original, table, index, scene.generator_version));
            }
            let t = &mut self.0[index as usize];
            if let Some(h) = t.place(chair, table, index, fit, scene.generator_version) {
                placement_clear_at_seat(scene, &h, columns, Some(fit)).then_some(h)
            } else {
                placement_clear_for_pose(scene, &t.free, columns, Some(fit), Some(&t.shape))
                    .then(|| t.free.clone())
            }
        })
    }
}

#[cfg(test)]
#[test]
fn seated_pose_reuse_recomputes_palm_support_and_world_clearance_on_return() {
    use super::super::layout::IndoorLayout;
    let mut samples = [0; 3];
    let mut supported = [0; 2];
    let mut changed = 0;
    let mut outcomes = [0; 2];
    for seed in 0..48 {
        let layout = if seed % 2 == 0 {
            IndoorLayout::Cafeteria
        } else {
            IndoorLayout::Coworking
        };
        let scene = IndoorManifest::generate_with_humans(seed, layout, 0.72, 0, 1.).unwrap();
        let columns = PlacementStructure::new();
        for h in &scene.humans {
            let Some(seat) = h
                .chair
                .map(|id| &scene.objects[id])
                .filter(|o| o.kind == ObjectKind::Chair)
            else {
                continue;
            };
            let Some(table) = seat
                .interaction_target
                .map(|id| &scene.objects[id])
                .filter(|o| matches!(o.kind, ObjectKind::Desk | ObjectKind::Table))
            else {
                continue;
            };
            let class = match h.pose {
                HumanPoseKind::SeatedListening => 0,
                HumanPoseKind::SeatedTalking => 1,
                HumanPoseKind::SeatedWorking => 2,
                _ => continue,
            };
            if samples[class] >= 10 {
                continue;
            }
            samples[class] += 1;
            let fit = SeatFit::new(seat.id, table.id);
            let toward = (table.position - seat.position)
                .with_y(0.)
                .normalize_or_zero();
            for index in 0..WORKTOP_POSE_ATTEMPTS {
                let mut trial = Trial::new(h, table, index, scene.generator_version);
                let mut last = None;
                for (slide, turn) in [(0., 0.), (0.23, 0.13), (-0.78, -0.18), (0., 0.)] {
                    let mut chair = seat.clone();
                    chair.yaw += turn;
                    chair.position += toward * slide;
                    let mut caller = h.clone();
                    caller.yaw = chair.yaw;
                    caller.position = chair.position;
                    fit_worktop(&mut caller, table, index, scene.generator_version);
                    let planted = trial.place(&chair, table, index, &fit, scene.generator_version);
                    let actual = planted.as_ref().unwrap_or(&trial.free);
                    assert_eq!(actual, &caller);
                    let palm = actual.worktop_contact.is_some();
                    if last.replace(palm).is_some_and(|old| old != palm) {
                        changed += 1;
                    }
                    supported[usize::from(palm)] += 1;
                    let clear = placement_clear_for_pose(
                        &scene,
                        actual,
                        &columns,
                        Some(&fit),
                        (!palm).then_some(&trial.shape),
                    );
                    outcomes[usize::from(clear)] += 1;
                    assert_eq!(
                        clear,
                        placement_clear_with_columns(&scene, &caller, &columns)
                    );
                }
            }
        }
        if samples.iter().all(|&n| n >= 10) {
            break;
        }
    }
    eprintln!("occupied trials {samples:?}, palms {supported:?}, support changes {changed}, clearance {outcomes:?}");
    assert!(samples.into_iter().all(|n| n > 1));
    assert!(changed > 0 && outcomes.iter().all(|&v| v > 0));
}
