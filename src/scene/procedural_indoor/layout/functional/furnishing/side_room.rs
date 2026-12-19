//! Stock and break rooms share the same fitted floor and clearance checks as the sales floor.
use super::*;

impl IndoorManifest {
    pub(super) fn furnish_public_side(&mut self, index: usize, zone: &Zone, rng: &mut ChaCha8Rng) {
        let program = &self.assembly_diagnostics.programs[index];
        let (lo, hi) = (program.min, program.max);
        let stock = zone.activity == IndoorLayout::Workshop;
        let bench = stock && self.fit_workbenches(zone, lo, hi, rng, 1);
        let count = rng.random_range(2..=5);
        // Leave space to unpack a delivery near its entrance, beside the
        // working aisle. Other cartons can remain deep in storage.
        let mut receiving_rng = stream(self.seed, u64::from_le_bytes(*b"Delivery") ^ index as u64);
        let mut receiving =
            stock && self.generator_version >= 433 && (!bench || receiving_rng.random_bool(0.50));
        self.assembly_diagnostics.programs[index].requested_capacity =
            if stock { count + 1 } else { count - 1 };
        for i in 0..count {
            let (kind, size) = if stock && rng.random_bool(0.30) {
                (
                    ObjectKind::Locker,
                    geometry::dimensions(ObjectKind::Locker, rng.random()),
                )
            } else if stock {
                (
                    ObjectKind::StorageBox,
                    Vec3::new(
                        rng.random_range(0.32..0.73),
                        rng.random_range(0.25..0.54),
                        rng.random_range(0.32..0.62),
                    ),
                )
            } else if i == 1 {
                (
                    ObjectKind::CoffeeTable,
                    Vec3::new(
                        rng.random_range(0.65..1.15),
                        rng.random_range(0.37..0.49),
                        rng.random_range(0.43..0.69),
                    ),
                )
            } else {
                (
                    ObjectKind::Chair,
                    Vec3::new(
                        rng.random_range(0.46..0.60),
                        rng.random_range(0.82..1.02),
                        rng.random_range(0.47..0.65),
                    ),
                )
            };
            let first_edge = rng.random_range(0..4);
            let stage = receiving && kind == ObjectKind::StorageBox;
            receiving &= !stage;
            for attempt in 0..12 {
                let receiving_position = if stage && attempt < 3 {
                    self.delivery_position(index, size, attempt, &mut receiving_rng)
                } else {
                    None
                };
                let (pos, inward) = receiving_position.unwrap_or_else(|| {
                    super::super::super::programs::zone_edge(
                        lo,
                        hi,
                        (first_edge + attempt) % 4,
                        rng.random_range(0.12..0.88),
                        size.z * 0.5 + rng.random_range(0.08..0.34),
                    )
                });
                let yaw = inward + rng.random_range(-0.18..0.18);
                let proposal = FloorProposal {
                    kind,
                    position: Vec3::new(pos.x, 0., pos.y),
                    size,
                    yaw,
                };
                let fitted = self.generator_version
                    >= crate::scene::procedural_indoor::objects::chairs::OCCUPIED_LOUNGE;
                if self
                    .public_fit_with(index, proposal, rng, |o| {
                        // This bay reserves a compact side chair. A lounge
                        // shell with both arms leaves as little as 30 cm
                        // across the cushion when squeezed into that space.
                        if fitted && kind == ObjectKind::Chair && o.variant == 8 {
                            o.variant = [0, 1, 5][(o.seed % 3) as usize];
                        }
                        true
                    })
                    .is_some()
                {
                    break;
                }
            }
        }
    }
    fn delivery_position(
        &self,
        index: usize,
        size: Vec3,
        attempt: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<(Vec2, f32)> {
        use rand::prelude::IndexedRandom;
        let wall = self.program.as_ref()?.partitions.choose(rng)?;
        if !wall.has_portal() {
            return None;
        }
        let axis = wall.axis;
        let along = 1 - axis;
        let plan = &self.assembly_diagnostics.programs[index];
        let (lo, hi) = (plan.min, plan.max);
        let aisle = &plan.reservations[0];
        let mut pos = (lo + hi) * 0.5;
        let sign = (pos[axis] - wall.coordinate).signum();
        let pad = size.xz().length() * 0.5 + 0.12;
        let start = lo[axis] + pad;
        let end = hi[axis] - pad;
        let aisle_size = aisle.max - aisle.min;
        let parallel = aisle_size[along] > aisle_size[axis];
        let far_bank = if sign < 0. {
            (start, aisle.min[axis] - pad)
        } else {
            (aisle.max[axis] + pad, end)
        };
        // Beyond the working aisle a carton can stand opposite the entrance.
        // On the near side keep the entire door-to-aisle crossing unobstructed.
        let across = parallel && attempt < 2 && far_bank.1 > far_bank.0;
        let (start, end) = if across {
            far_bank
        } else if !parallel {
            (start, end)
        } else if sign < 0. {
            (aisle.max[axis] + pad, end.min(wall.coordinate - pad - 0.48))
        } else {
            (
                start.max(wall.coordinate + pad + 0.48),
                aisle.min[axis] - pad,
            )
        };
        if end <= start {
            return None;
        }
        pos[axis] = rng.random_range(start..end);
        let offset = if across {
            wall.door_width * rng.random_range(0.05..0.60)
        } else {
            wall.door_width * 0.5 + pad + rng.random_range(0.02..0.35)
        };
        pos[along] = wall.door_center
            + if rng.random_bool(0.5) {
                offset
            } else {
                -offset
            };
        let direction = if axis == 0 {
            Vec2::new(-sign, 0.)
        } else {
            Vec2::new(0., -sign)
        };
        Some((pos, direction.x.atan2(direction.y)))
    }
}
