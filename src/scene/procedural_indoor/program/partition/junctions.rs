//! The layout stores wall axes and room boundaries. Finish the returns at
//! the installed face and reserve the same bearing on the receiving wall.
use super::Partition;
use crate::scene::procedural_indoor::layout::stream;
use bevy::prelude::*;
use rand::Rng;

pub(super) const INTRODUCED: u32 = 533;

/// Keep the corridor planner’s tolerance in room coordinates so the door
/// and furniture anchors are unaffected by the physical junction.
pub(in super::super) const HALL_CLEARANCE: f32 = 0.002;

struct Return {
    span: Vec2,
    side: f32,
}

pub(crate) struct Junctions {
    pub(super) version: u32,
    returns: Vec<Return>,
    butts: [bool; 2],
}

impl Junctions {
    pub(in super::super) fn standalone(version: u32) -> Self {
        Self {
            version,
            returns: Vec::new(),
            butts: [false; 2],
        }
    }

    /// Keep demountable partitions as well as flush, taped plaster. Use one
    /// installation choice across a suite, independent of the wall count.
    pub(super) fn taped(&self, lot: u64) -> bool {
        self.version >= INTRODUCED
            && stream(lot, u64::from_le_bytes(*b"WallTape")).random_bool(0.74)
    }

    /// Rounding a panel beside the end seal cuts a groove across a return's
    /// bearing, particularly where two narrow panels meet behind the wall.
    pub(super) fn supports_return(&self, lo: f32, hi: f32) -> bool {
        self.returns.iter().any(|r| r.span.x < hi && lo < r.span.y)
    }

    /// Reserve a full-depth post with a small visible shoulder. Coalesce
    /// opposing returns and avoid tiny strips of glass between bearings.
    pub(super) fn bearings(&self, opening: Vec2, frame: f32) -> Vec<Vec2> {
        let mut spans: Vec<Vec2> = Vec::new();
        let lip = (frame * 0.38).clamp(0.008, 0.022);
        for branch in &self.returns {
            let mut span = branch.span + Vec2::new(-lip, lip);
            if span.y <= opening.x || span.x >= opening.y {
                continue;
            }
            span.x = span.x.max(opening.x);
            span.y = span.y.min(opening.y);
            if let Some(last) = spans.last_mut().filter(|s| span.x - s.y < MIN_PANE) {
                last.y = last.y.max(span.y);
            } else {
                spans.push(span);
            }
        }
        spans
    }

    /// The straight skirting butts into the returning wall. The return's
    /// skirting then stops on the face of that straight board, on both sides.
    pub(super) fn base_runs(
        &self,
        wall: &Partition,
        side: f32,
        panel: Vec2,
        depth: f32,
        mut emit: impl FnMut(f32, f32),
    ) {
        let mut lo = panel.x;
        let mut hi = panel.y;
        if self.butts[0] {
            lo = lo.max(wall.start + depth);
        }
        if self.butts[1] {
            hi = hi.min(wall.end - depth);
        }
        for branch in &self.returns {
            if branch.side != side || branch.span.y <= lo || branch.span.x >= hi {
                continue;
            }
            if branch.span.x > lo {
                emit(lo, branch.span.x);
            }
            lo = branch.span.y;
        }
        if lo < hi {
            emit(lo, hi);
        }
    }
}

pub(super) const MIN_PANE: f32 = 0.15;

/// Some plans extend the branch to the receiver axis. The hall planner
/// instead stops it 2 mm short of the face, at two collinear wall ends.
fn lands_on(distance: f32, half: f32) -> bool {
    distance.abs() < 0.001 || (distance - half - HALL_CLEARANCE).abs() < 0.00001
}

impl Partition {
    pub(crate) fn fitted_to_junctions(
        &self,
        partitions: &[Self],
        version: u32,
    ) -> (Self, Junctions) {
        let mut fitted = self.clone();
        let mut joints = Junctions::standalone(version);
        for other in partitions {
            if other.axis == self.axis {
                continue;
            }
            if (other.start..=other.end).contains(&self.coordinate) {
                let half = other.thickness * 0.5;
                if version < INTRODUCED {
                    if (self.start - other.coordinate).abs() < 0.001 {
                        fitted.start += half;
                    }
                    if (self.end - other.coordinate).abs() < 0.001 {
                        fitted.end -= half;
                    }
                } else {
                    // Compute from the receiving face, not by adding the
                    // same thickness twice where two frontages meet.
                    if lands_on(self.start - other.coordinate, half) {
                        fitted.start = other.coordinate + half;
                        joints.butts[0] = true;
                    }
                    if lands_on(other.coordinate - self.end, half) {
                        fitted.end = other.coordinate - half;
                        joints.butts[1] = true;
                    }
                }
            }
            if version < INTRODUCED || !(self.start..=self.end).contains(&other.coordinate) {
                continue;
            }
            let side = if lands_on(other.start - self.coordinate, self.thickness * 0.5) {
                1.
            } else if lands_on(self.coordinate - other.end, self.thickness * 0.5) {
                -1.
            } else {
                continue;
            };
            let span = Vec2::splat(other.coordinate) + Vec2::new(-0.5, 0.5) * other.thickness;
            joints.returns.push(Return { span, side });
        }
        joints
            .returns
            .sort_unstable_by(|a, b| a.span.x.total_cmp(&b.span.x));
        (fitted, joints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::details::FinishParameters, envelope::ray_triangle, materials::Surface,
        objects::Assembly,
    };

    #[test]
    fn suite_end_closes_once_on_either_face_and_the_skirting_turns_the_corner() {
        let mut finishes = [0; 2];
        for seed in 0..48 {
            let a = seed as usize % 2;
            let t = [0.105, 0.148, 0.197][seed as usize % 3];
            let side = if seed % 4 < 2 { -1. } else { 1. };
            let normal = if a == 0 { Vec3::X } else { Vec3::Z };
            let along = if a == 0 { Vec3::Z } else { Vec3::X };
            let left = Partition::solid(a, 0., (-4., 0.), t);
            let right = Partition::solid(a, 0., (0., 4.), t);
            let plan_end = side * (t * 0.5 + HALL_CLEARANCE);
            let span = if side < 0. {
                (-3., plan_end)
            } else {
                (plan_end, 3.)
            };
            let branch = Partition::solid(1 - a, 0., span, t);
            let parts = [left, right, branch.clone()];
            let (before, _) = branch.fitted_to_junctions(&parts, INTRODUCED - 1);
            let (after, joints) = branch.fitted_to_junctions(&parts, INTRODUCED);
            let end = |w: &Partition| if side < 0. { w.end } else { w.start };
            assert_eq!(end(&before), plan_end);
            assert_eq!(end(&after), side * t * 0.5);
            let finish = FinishParameters::sample(seed);
            let mut a = Assembly::default();
            after.build_with_finishes(3.2, &mut a, Some(&finish), &joints, None);
            let taped = joints.taped(finish.interior_glazing.as_ref().unwrap().joinery.identity);
            finishes[usize::from(taped)] += 1;
            assert_eq!(
                a.parts.contains_key(&(Surface::Rubber, "wall".into())),
                !taped
            );
            for inset in [0.0003, 0.001, 0.0017] {
                let eye = normal * side * (t * 0.5 + inset) + Vec3::Y * 1.25;
                for dir in [-along, along] {
                    let hit = a.parts.values().any(|g| {
                        g.indices.as_chunks::<3>().0.iter().any(|indices| {
                            ray_triangle(
                                eye - dir,
                                dir,
                                indices.map(|j| g.positions[j as usize].into()),
                            )
                            .is_some_and(|d| (1. - d - t * 0.5).abs() < 1e-5)
                        })
                    });
                    assert!(hit, "seed {seed} at {inset}");
                }
            }
            // A return must land on the receiving panel, even just beside
            // its 6 mm vertical gasket. Test both receiving faces separately
            // from the branch so the branch itself cannot hide a bevel.
            for (panel, half) in parts[..2].iter().zip([-1., 1.]) {
                let (wall, stock) = panel.fitted_to_junctions(&parts, INTRODUCED);
                let mut receiving = Assembly::default();
                wall.build_with_finishes(3.2, &mut receiving, Some(&finish), &stock, None);
                let ray = -normal * side;
                for edge in [0.0008, 0.0057, 0.0063, 0.0075, 0.0088, t * 0.48] {
                    let eye = along * (edge * half) + Vec3::Y * 1.33 - ray;
                    assert!(
                        receiving
                            .parts
                            .values()
                            .any(
                                |g| g.indices.as_chunks::<3>().0.iter().any(|tri| ray_triangle(
                                    eye,
                                    ray,
                                    tri.map(|j| g.positions[j as usize].into())
                                )
                                .is_some_and(|d| (d - (1. - t * 0.5)).abs() < 1e-5))
                            ),
                        "unseated return at {edge} in {seed}"
                    );
                }
            }
            // Cut the baseboard on the side that faces the branch only.
            let (_, receiver) = parts[0].fitted_to_junctions(&parts, INTRODUCED);
            for face in [side, -side] {
                let mut runs = Vec::new();
                receiver.base_runs(&parts[0], face, Vec2::new(-4., 0.), 0.018, |l, r| {
                    runs.push((l, r))
                });
                let stop = if face == side { -t * 0.5 } else { 0. };
                assert_eq!(runs, [(-4., stop)]);
            }
            let mut spans = Vec::new();
            joints.base_runs(
                &after,
                1.,
                Vec2::new(after.start, after.end),
                0.018,
                |a, b| spans.push((a, b)),
            );
            assert_eq!(spans.len(), 1);
            let (lo, hi) = spans[0];
            assert_eq!(if side > 0. { lo } else { -hi }, t * 0.5 + 0.018);
        }
        assert!(finishes.into_iter().all(|n| n >= 5));
    }
}
