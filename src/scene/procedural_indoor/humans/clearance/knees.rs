//! Tighten a failed slab test for a seated person with a planted ankle.
//! All other furniture, including the actual frame under the slab, still
//! sees the full leg sweep.
use super::{poses, Worktop};
use crate::scene::procedural_indoor::objects::tables::Clearance;
use bevy::prelude::Vec3;

impl Worktop {
    /// The hip can settle in either direction by the full seat-fit travel.
    /// The knee cannot rise above the length of the shin over the ankle.
    /// Carry that limit along the thigh, preserving the radius of the
    /// trousers and the full placement margin. Keep this on the failure
    /// path so distant desks and unoccupied seats pay nothing.
    pub(in super::super) fn fits_under_top(
        &self,
        index: usize,
        a: Vec3,
        b: Vec3,
        radius: f32,
        table: &Clearance,
    ) -> bool {
        let Some(start) = self.first_seated_leg else {
            return false;
        };
        let leg = match index.wrapping_sub(start) {
            0 | 1 => start,
            3 | 4 => start + 3,
            _ => return false,
        };
        let (hip, knee, _) = self.parts[leg];
        let (_, ankle, _) = self.parts[leg + 1];
        // The orientation of a worktop is yaw-only. Both joint lengths
        // and height differences are invariant under the change of frame.
        let thigh = index == leg;
        let knee_y = if thigh { b.y } else { a.y };
        let Some(rise) = knee_rise(hip, knee, ankle) else {
            return false;
        };
        let travel = poses::SEAT_FIT_TRAVEL_M;
        let ceiling = table.underside() - (radius - travel);
        let high = knee_y + rise;
        if high >= ceiling || table.hits_structure_capsule(a, b, radius) {
            return false;
        }
        if !thigh || a.y + travel < ceiling {
            return true;
        }
        // Every point along the segment is a convex combination of its
        // endpoints. Only the proximal fraction could touch the underside.
        let reach = (a.y + travel - ceiling) / (a.y + travel - high);
        !table.hits_capsule(a, a.lerp(b, reach), radius)
    }
}

/// seat_fit::fit solves the same two links with a translated hip. The
/// ankle is fixed only while the target remains strictly reachable across
/// the entire adjustment. Retain the old envelope near full extension.
fn knee_rise(hip: Vec3, knee: Vec3, ankle: Vec3) -> Option<f32> {
    let thigh = hip.distance(knee);
    let shin = knee.distance(ankle);
    let travel = poses::SEAT_FIT_TRAVEL_M;
    let distance = hip.distance(ankle);
    if ankle.y >= knee.y
        || distance + travel >= thigh + shin - 0.001
        || distance - travel <= (thigh - shin).abs() + 0.001
    {
        return None;
    }
    let rise = ankle.y + shin - knee.y + 0.001;
    (rise < travel).then_some(rise)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ankle_bounds_the_entire_reachable_knee_sweep() {
        let mut refined = 0;
        let mut full = 0;
        let travel = poses::SEAT_FIT_TRAVEL_M;
        for pan in [0.39, 0.44, 0.50, 0.54] {
            for thigh in [0.34, 0.405, 0.49] {
                for shin in [0.34, 0.43, 0.505] {
                    for reach in [0.24, 0.34, 0.41, 0.46, 0.59, 0.72] {
                        for side in [-1., 1.] {
                            let hip = Vec3::new(side * 0.085, pan + 0.1, -0.03);
                            let goal = Vec3::new(side * 0.14, 0.105, -reach);
                            let pole = Vec3::new(side * 0.12, 0., -1.);
                            let (knee, ankle) = poses::two_bone(hip, goal, pole, thigh, shin);
                            let Some(rise) = knee_rise(hip, knee, ankle) else {
                                full += 1;
                                continue;
                            };
                            refined += 1;
                            for dy in -20..=20 {
                                let moved = hip + Vec3::Y * (travel * dy as f32 / 20.);
                                let (bent, planted) = poses::two_bone(
                                    moved,
                                    ankle,
                                    pole,
                                    knee.distance(hip),
                                    knee.distance(ankle),
                                );
                                assert!(planted.distance(ankle) < 1e-5);
                                for u in [0., 0.1, 0.25, 0.5, 0.9, 1.] {
                                    let high =
                                        (hip + Vec3::Y * travel).lerp(knee + Vec3::Y * rise, u);
                                    assert!(moved.lerp(bent, u).y <= high.y + 1e-6);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(refined > 60 && full > 60);
    }
}
