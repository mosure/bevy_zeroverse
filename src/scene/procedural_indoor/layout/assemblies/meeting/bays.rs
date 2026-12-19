//! Short meeting tables for the level space beside the main floor feature.
use super::*;
use crate::scene::procedural_indoor::program::Zone;
use rand::seq::SliceRandom;

impl IndoorManifest {
    pub(in super::super::super) fn meeting_bay(
        &mut self,
        zone: &Zone,
        index: usize,
        prior: usize,
    ) -> bool {
        // Work along the edges of the zone. The long dimension of a
        // two-person group is the line joining the chairs. It can run
        // along a strip of level floor too narrow for the original board.
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"MeetEdge") ^ index as u64);
        let mut sides = [0, 1, 2, 3];
        sides.shuffle(&mut rng);
        let bay = self.beyond_landing(zone);
        let family = [0, 1, 2, 3, 4, 5, 9][rng.random_range(0..7)];
        let extent = zone.max - zone.min;
        let center = (zone.min + zone.max) * 0.5;
        let base = self.objects.len();
        for pass in prior..12 {
            // The first few proposals try opposite sides of a small table
            // behind the landing. Never put a chair on the exposed edge of
            // a raised dais. Keep the entire installation on one level.
            let recess = bay.filter(|_| pass < prior + 4);
            let yaw = if let Some((_, axis, _)) = recess {
                (1 - axis) as f32 * std::f32::consts::FRAC_PI_2
            } else {
                sides[pass % 4] as f32 * std::f32::consts::FRAC_PI_2
            };
            let double = recess.is_none()
                && extent.min_element() > 3.6
                && rng.random_bool(0.34 + 0.35 * f64::from(zone.occupancy));
            let (p, size, yaw, setback) = if let Some((mid, _, free)) = recess {
                let width = rng
                    .random_range(0.73..1.07_f32)
                    .min((free.x - 1.80).max(0.73));
                let length = rng
                    .random_range(0.74..1.11_f32)
                    .min((free.y - 0.26).max(0.74));
                let size = Vec3::new(width, rng.random_range(0.71..0.78), length);
                let p = Vec3::new(mid.x, 0., mid.y)
                    + Vec3::new(
                        rng.random_range(-0.047..0.047),
                        0.,
                        rng.random_range(-0.047..0.047),
                    );
                (
                    p,
                    size,
                    yaw + rng.random_range(-0.045..0.045),
                    rng.random_range(0.405..0.485),
                )
            } else {
                let (run, across) = if sides[pass % 4] % 2 == 0 {
                    (extent.x, extent.y)
                } else {
                    (extent.y, extent.x)
                };
                let length = if double {
                    rng.random_range(1.62..2.08)
                } else {
                    rng.random_range(0.76..1.20)
                };
                let size = Vec3::new(
                    rng.random_range(0.75..1.07),
                    rng.random_range(0.71..0.78),
                    length,
                );
                let lateral = run * rng.random_range(-0.265..0.265);
                let inset = length * 0.5 + rng.random_range(0.36..0.86);
                let offset =
                    Quat::from_rotation_y(yaw) * Vec3::new(lateral, 0., across * 0.5 - inset);
                (
                    Vec3::new(center.x, 0., center.y) + offset,
                    size,
                    yaw + rng.random_range(-0.12..0.12),
                    rng.random_range(0.40..0.55),
                )
            };
            let Some(surface) = self.add(ObjectKind::Table, p, size, yaw, &mut rng) else {
                self.assembly_diagnostics.rejected_surfaces += 1;
                continue;
            };
            let tf = self.objects[surface].transform();
            let path = SeatPath::new(&self.objects[surface], setback);
            let places = if double { 4 } else { 2 };
            let corner = recess.is_none() && !double && rng.random_bool(0.32);
            for i in 0..places {
                let along = if double {
                    (if i < 2 { -0.25 } else { 0.25 }) + rng.random_range(-0.044..0.044)
                } else {
                    rng.random_range(-0.098..0.098)
                };
                let axis = usize::from(corner && i == 1);
                let sign = if i % 2 == 0 { 1. } else { -1. };
                if let Some((seat, turn)) = path.on_side(axis, sign, along * size[2 - axis]) {
                    self.chair_in_family_at_surface(
                        tf.transform_point(Vec3::new(seat.x, 0., seat.y)),
                        yaw + turn,
                        Some(family),
                        Some(surface),
                        &mut rng,
                    );
                }
            }
            let installed = self.objects.len() - surface - 1;
            if installed >= if double { 3 } else { 2 }
                && self.objects[base..].iter().all(|o| {
                    let (lo, hi) = o.bounds();
                    o.position.y <= 0.
                        && (self.objects[surface].position.y - o.position.y).abs() < 0.002
                        && lo.xz().cmpge(zone.min).all()
                        && hi.xz().cmple(zone.max).all()
                })
            {
                self.assembly_diagnostics.accepted.push(FunctionalAssembly {
                    role: AssemblyRole::Meeting,
                    surface,
                    seats: (surface + 1..self.objects.len()).collect(),
                    requested_capacity: places,
                    attempts: pass + 1,
                });
                return true;
            }
            self.assembly_diagnostics.rejected_seating += 1;
            self.objects.truncate(base);
        }
        false
    }

    fn beyond_landing(&self, zone: &Zone) -> Option<(Vec2, usize, Vec2)> {
        let env = self.envelope.as_ref()?;
        let step = env.step_installation.as_ref()?;
        let approach = step.passage?;
        let bay = env.floor_patches.first()?;
        if bay.height >= 0. {
            return None;
        }
        let axis = step.run_axis.index();
        let mut lo = bay.min.max(zone.min);
        let mut hi = bay.max.min(zone.max);
        if approach.min[axis] < lo[axis] {
            lo[axis] = lo[axis].max(approach.max[axis]);
        } else if approach.max[axis] > hi[axis] {
            hi[axis] = hi[axis].min(approach.min[axis]);
        } else {
            return None;
        }
        let free = hi - lo;
        let free = Vec2::new(free[1 - axis], free[axis]);
        (free.x >= 2.45 && free.y >= 0.95).then_some(((lo + hi) * 0.5, axis, free))
    }
}
