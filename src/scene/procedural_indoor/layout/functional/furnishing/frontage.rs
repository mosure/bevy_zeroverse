//! Clear working fronts connect floor equipment and shop fixtures to a common cross-aisle.
use super::*;

pub(super) const APPAREL_BROWSING_DEPTH: f32 = 0.88;
pub(super) const GROCERY_BROWSING_DEPTH: f32 = 0.96;

pub(super) fn access_depth(kind: ObjectKind) -> Option<f32> {
    match kind {
        ObjectKind::WashingMachine | ObjectKind::TumbleDryer => Some(1.05),
        ObjectKind::LaundryFoldingTable => Some(0.76),
        ObjectKind::GroceryDisplay => Some(GROCERY_BROWSING_DEPTH),
        ObjectKind::ApparelDisplay => Some(APPAREL_BROWSING_DEPTH),
        ObjectKind::CheckoutCounter => Some(1.04),
        ObjectKind::FittingRoom => Some(super::fitting::APPROACH_DEPTH),
        _ => None,
    }
}

impl IndoorManifest {
    pub(super) fn front_supported(
        &self,
        p: &ProgramAssembly,
        route: &Reservation,
        floor: f32,
        structure: &[(Vec3, Vec3)],
    ) -> bool {
        let (min, max) = (route.min, route.max);
        let lower = Vec3::new(min.x, floor, min.y);
        let upper = Vec3::new(max.x, floor + 1.9, max.y);
        let blocks = |(l, h): (Vec3, Vec3)| h.y > floor && l.y < upper.y && route.overlaps(l, h);
        min.cmpge(p.min).all()
            && max.cmple(p.max).all()
            && self.floor_support_clear(lower, upper)
            && self.minimum_ceiling_height(min, max) >= upper.y
            && !structure.iter().copied().any(blocks)
    }

    pub(super) fn clear_front(
        &self,
        p: &ProgramAssembly,
        route: &Reservation,
        floor: f32,
        structure: &[(Vec3, Vec3)],
    ) -> bool {
        self.front_supported(p, route, floor, structure)
            && !self
                .objects
                .iter()
                .filter(|o| o.solid && !o.neighbor)
                .map(crate::scene::procedural_indoor::layout::programs::access::bounds)
                .any(|(l, h)| h.y > floor && l.y < floor + 1.9 && route.overlaps(l, h))
    }

    pub(super) fn front_access(
        &self,
        index: usize,
        o: &IndoorObject,
        depth: f32,
        structure: &[(Vec3, Vec3)],
    ) -> Option<Vec<Reservation>> {
        let p = &self.functional_programs()[index];
        let (lo, hi) = o.bounds();
        let (a, b) = (lo.xz(), hi.xz());
        let (sin, cos) = o.yaw.sin_cos();
        let side = usize::from(cos.abs() >= sin.abs());
        let along = 1 - side;
        let direction = if side == 1 { cos } else { sin };
        let staffed = o.kind == ObjectKind::CheckoutCounter
            && geometry::CheckoutForm::for_object(o) != Some(geometry::CheckoutForm::SelfCheckout);
        let mut routes = Vec::with_capacity(1 + usize::from(staffed));
        for staff in [false, true] {
            if staff && !staffed {
                break;
            }
            let mut min = a;
            let mut max = b;
            let positive = (direction > 0.) != staff;
            if positive {
                min[side] = b[side];
                max[side] += depth;
            } else {
                max[side] = a[side];
                min[side] -= depth;
            }
            // Carry the full browsing width to the common spine. Staff only
            // need sideways access to the till and can share a clear cross-aisle.
            if !staff {
                let spine = &p.reservations[along];
                min[along] = min[along].min(spine.max[along]);
                max[along] = max[along].max(spine.min[along]);
            }
            let route = Reservation {
                min,
                max,
                role: if staff {
                    ReservationRole::StaffAccess
                } else if matches!(
                    o.kind,
                    ObjectKind::WashingMachine
                        | ObjectKind::TumbleDryer
                        | ObjectKind::LaundryFoldingTable
                ) {
                    ReservationRole::EquipmentAccess
                } else if o.kind == ObjectKind::FittingRoom {
                    ReservationRole::FittingAccess
                } else {
                    ReservationRole::Browsing
                },
            };
            if !self.clear_front(p, &route, lo.y, structure) {
                return None;
            }
            routes.push(route);
        }
        Some(routes)
    }
}
