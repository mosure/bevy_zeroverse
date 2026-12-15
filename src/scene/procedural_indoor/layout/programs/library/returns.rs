//! Park a returns truck at the short end of a collection, leaving both shelf faces accessible.
use super::*;
use crate::scene::procedural_indoor::{
    objects::services::cart::{library, stock::CartJob},
    placement::rotated_half,
};
use rand::seq::SliceRandom;

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_library_returns(&mut self) {
        if self.layout != IndoorLayout::Library || self.generator_version < library::INTRODUCED {
            return;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"LibTruck"));
        if !r.random_bool(0.42 + 0.28 * f64::from(self.density)) {
            return;
        }
        let mut stacks: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::LibraryStack && !o.neighbor)
            .map(|o| o.id)
            .collect();
        if stacks.is_empty() {
            return;
        }
        stacks.shuffle(&mut r);
        let size = library::dimensions(r.random());
        let mut truck = self.floor_candidate(ObjectKind::MobileCart, Vec3::ZERO, size, 0., &mut r);
        CartJob::LibraryReturns.write(&mut truck);
        let structure = PlacementStructure::new();
        for index in stacks.into_iter().take(3) {
            let stack = &self.objects[index];
            let Some(zone) = self.program.as_ref().and_then(|p| {
                p.zones.iter().find(|z| {
                    stack.position.xz().cmpge(z.min).all() && stack.position.xz().cmple(z.max).all()
                })
            }) else {
                continue;
            };
            let first = if r.random_bool(0.5) { 1. } else { -1. };
            // Try both ends and two parking orientations per end. The ordinary
            // placement check includes browsing space, stairs, door approaches and furniture.
            let crosswise = r.random_bool(0.55);
            for quarter_turn in [crosswise, !crosswise] {
                for end in [first, -first] {
                    let heading = if quarter_turn {
                        std::f32::consts::FRAC_PI_2
                    } else {
                        0.
                    } + r.random_range(-0.37..0.37);
                    let offset = stack.size.x * 0.5
                        + rotated_half(size.xz(), heading).x
                        + r.random_range(0.14..0.48);
                    let point = stack.transform().transform_point(Vec3::new(
                        end * offset,
                        0.,
                        stack.size.z * r.random_range(-0.75..0.75),
                    ));
                    truck.position = point.with_y(self.floor_height(point.xz()));
                    truck.yaw = stack.yaw
                        + heading
                        + if r.random_bool(0.5) {
                            std::f32::consts::PI
                        } else {
                            0.
                        };
                    let (lo, hi) = truck.bounds();
                    if lo.xz().cmpge(zone.min).all()
                        && hi.xz().cmple(zone.max).all()
                        && (truck.position.y - stack.position.y).abs() < 0.035
                        && self.placement_clear_with_structure(&truck, 0.075, false, &structure)
                    {
                        self.objects.push(truck);
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit;

    #[test]
    fn returns_cart_reserves_its_staff_side_through_rotation() {
        for seed in 0..32 {
            let mut cart = audit::fixture(ObjectKind::MobileCart, seed);
            cart.size = library::dimensions(seed);
            cart.yaw = seed as f32 * 0.37;
            CartJob::LibraryReturns.write(&mut cart);
            let mut obstacle = audit::fixture(ObjectKind::Desk, seed + 1);
            obstacle.size = Vec3::splat(0.16);
            let staff = if library::staff_faces_positive_z(&cart) {
                1.
            } else {
                -1.
            };
            for side in [-1., 1.] {
                obstacle.position = cart
                    .transform()
                    .transform_point(Vec3::Z * (cart.size.z * 0.5 + 0.32) * side);
                assert_eq!(
                    super::super::super::access::blocks(&cart, &obstacle),
                    side == staff
                );
            }
            CartJob::Utility.write(&mut cart);
            assert!(super::super::super::access::envelope(&cart).is_none());
        }
    }
}
