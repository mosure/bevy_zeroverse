use super::*;

/// Leave a 910 mm working lane behind the shallow glass doors, and a full
/// metre behind a staffed counter. Both start 50 mm beyond the cabinet.
pub(super) fn staff_depth(kind: ObjectKind) -> f32 {
    if kind == ObjectKind::DisplayCase {
        0.96
    } else {
        1.05
    }
}

/// Pastry cases have rear doors and pulls. Tray returns are loaded from the
/// front and can have a closed back. Gallery vitrines use a separate program.
pub(in super::super) fn needs_staff_access(
    kind: ObjectKind,
    activity: IndoorLayout,
    version: u32,
) -> bool {
    kind == ObjectKind::ServiceCounter
        || (version >= 486 && activity == IndoorLayout::Cafe && kind == ObjectKind::DisplayCase)
}

/// Service fronts face the room, with staff access behind the installed counter.
/// All installations are parallel to an edge of their usable zone.
pub(in super::super) fn staff_access(o: &IndoorObject) -> Reservation {
    let (lo, hi) = o.bounds();
    let (mut min, mut max) = (lo.xz(), hi.xz());
    let front = Front::of(o);
    let d = front.depth;
    if front.sign > 0. {
        max[d] = min[d] - 0.05;
        min[d] -= staff_depth(o.kind);
    } else {
        min[d] = max[d] + 0.05;
        max[d] += staff_depth(o.kind);
    }
    Reservation {
        role: ReservationRole::StaffAccess,
        min,
        max,
    }
}

impl IndoorManifest {
    /// Fit the complete station inside one dining bank, with its back to an
    /// available wall. Try the ordered alternatives only until one is admitted.
    pub(in super::super) fn install_staffed_counter(
        &mut self,
        index: usize,
        kind: ObjectKind,
        stock: Vec3,
        rng: &mut ChaCha8Rng,
    ) {
        let p = &self.functional_programs()[index];
        let activity = p.activity;
        let aisle = &p.reservations[0];
        let mut banks = [
            (p.min.x, aisle.min.x, FRAC_PI_2),
            (aisle.max.x, p.max.x, -FRAC_PI_2),
        ];
        banks.shuffle(rng);
        let near = if p.activity == IndoorLayout::Restaurant {
            p.reservations[1].max.y
        } else {
            p.min.y
        };
        let far = p.max.y;
        let service_inset =
            if kind == ObjectKind::ServiceCounter && self.generator_version >= SERVICE_VERSION {
                stream(self.seed, u64::from_le_bytes(*b"WaitPrep") ^ p.zone as u64)
                    .random_range(0.055..0.55)
            } else {
                0.09
            };
        for (left, right, side_yaw) in banks {
            let mut edges = [side_yaw, 0., PI];
            edges.shuffle(rng);
            for yaw in edges {
                let side_wall = yaw == side_yaw;
                let (begin, end, depth) = if side_wall {
                    (near, far, right - left)
                } else {
                    (left, right, far - near)
                };
                let width = stock.x.min(end - begin - 0.14);
                if width < 1.10 || depth < stock.z + staff_depth(kind) + 0.18 {
                    continue;
                }
                let size = Vec3::new(width, stock.y, stock.z);
                let first = rng.random_range(0.12..0.88);
                for t in [first, 1. - first, 0.08, 0.92] {
                    let along = begin + 0.07 + width * 0.5 + (end - begin - width - 0.14) * t;
                    let inset = staff_depth(kind) + stock.z * 0.5 + service_inset;
                    let (x, z) = if side_wall {
                        (
                            if yaw > 0. {
                                left + inset
                            } else {
                                right - inset
                            },
                            along,
                        )
                    } else {
                        (along, if yaw == 0. { near + inset } else { far - inset })
                    };
                    if let Some(id) =
                        self.public_fit(index, kind, Vec3::new(x, 0., z), size, yaw, rng)
                    {
                        if kind == ObjectKind::CheckoutCounter
                            && self.generator_version >= geometry::retail::checkout::VERSION
                        {
                            let o = &mut self.objects[id];
                            o.variant =
                                geometry::CheckoutForm::staffed(activity, o.size.x, o.seed).tag();
                        }
                        return;
                    }
                }
            }
        }
    }
}
