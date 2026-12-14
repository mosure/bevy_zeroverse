//! Fit the canopy to the work surface and the narrower flue to its own roof contact.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::polygon,
    layout::equipment::ceiling_light_reservations,
    objects::{
        kitchen,
        public::service::{hood, hood_parameters, HoodProgram},
    },
};

fn flue_corners(hood: &IndoorObject, product: &HoodProgram) -> [Vec2; 4] {
    let (center, width) = product.chimney(hood);
    let half = width * 0.5;
    let tf = hood.transform();
    [
        (-half.x, -half.y),
        (half.x, -half.y),
        (half.x, half.y),
        (-half.x, half.y),
    ]
    .map(|(x, z)| tf.transform_point(center + Vec3::new(x, 0., z)).xz())
}

fn footprint_bounds(corners: [Vec2; 4]) -> (Vec2, Vec2) {
    corners.into_iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

impl IndoorManifest {
    pub(super) fn mount_height(&self, unit: &IndoorObject) -> f32 {
        if unit.kind == ObjectKind::ExtractionHood && self.generator_version >= 123 {
            let (a, b) = footprint_bounds(flue_corners(unit, &hood_parameters(unit)));
            self.minimum_ceiling_height(a, b)
        } else if unit.kind == ObjectKind::CeilingPendant && self.generator_version >= 184 {
            let canopy = super::super::super::objects::equipment::pendant::Canopy::sample(unit);
            super::super::equipment::canopy_support_height(self, unit.position.xz(), canopy)
                .unwrap_or(f32::NAN)
        } else {
            self.ceiling_height(unit.position.xz())
        }
    }

    pub(super) fn hood_over(&self, host: &IndoorObject) -> Option<IndoorObject> {
        let stove = kitchen::parameters(host);
        let (center, stove_size) = kitchen::appliances::cooking_surface(host, &stove);
        let mut rng = stream(host.seed, 8270);
        let clearance = if stove.gas {
            rng.random_range(0.73..0.89)
        } else {
            rng.random_range(0.62..0.83)
        };
        let bottom = center.y + clearance;
        let size = Vec3::new(
            stove_size.x * rng.random_range(1.0..1.22),
            1.,
            stove_size.y * rng.random_range(0.86..1.12),
        );
        let mut hood = self.candidate(
            ObjectKind::ExtractionHood,
            center.with_y(bottom),
            size,
            host.yaw,
            &mut rng,
        );
        hood.solid = false;
        // Resolve the occupied volumes once. A narrower canopy can clear a
        // cupboard without changing its outlet, and a different outlet can
        // clear a pipe without narrowing the canopy.
        let obstacles: Vec<_> = self
            .objects
            .iter()
            .flat_map(IndoorObject::obstacle_bounds)
            .chain(self.columns())
            .map(|(a, b)| (a - Vec3::splat(0.012), b + Vec3::splat(0.012)))
            .chain(ceiling_light_reservations(self))
            .collect();
        if self.generator_version < hood::FITTED_OUTLET {
            return self.fit_hood(&mut hood, &obstacles).then_some(hood);
        }

        let compact = Vec3::new(stove_size.x, 1., stove_size.y * 0.86);
        let intermediate = size.lerp(compact, rng.random_range(0.40..0.83));
        let ports = hood::outlet_choices(&hood);
        for envelope in [size, intermediate, compact] {
            hood.size = envelope;
            for port in ports {
                hood.variant = port;
                if self.fit_hood(&mut hood, &obstacles) {
                    return Some(hood);
                }
            }
        }
        None
    }

    fn fit_hood(&self, hood: &mut IndoorObject, obstacles: &[(Vec3, Vec3)]) -> bool {
        let bottom = hood.position.y;
        let product = hood_parameters(hood);
        let chimney = flue_corners(hood, &product);
        let (a, b) = footprint_bounds(chimney);
        let contact = self.minimum_ceiling_height(a, b);
        hood.size.y = contact - bottom - 0.004;
        // The conservative axis-aligned roof query may include a soffit outside
        // the rotated flue. A real corner must come within the collar allowance.
        if hood.size.y < 0.30
            || chimney
                .into_iter()
                .all(|p| self.ceiling_height(p) > contact + 0.015)
        {
            return false;
        }
        let (lo, hi) = hood.bounds();
        let canopy_top = bottom + product.canopy_top(hood.size.y, self.generator_version);
        if self.minimum_ceiling_height(lo.xz(), hi.xz()) < canopy_top + 0.012
            || self
                .envelope
                .as_ref()
                .is_some_and(|e| !polygon::box_inside(&e.footprint, lo.xz(), hi.xz(), 0.001))
        {
            return false;
        }
        let occupied = [
            (lo, hi.with_y(canopy_top)),
            (Vec3::new(a.x, bottom, a.y), Vec3::new(b.x, hi.y, b.y)),
        ];
        occupied.into_iter().all(|(lo, hi)| {
            !obstacles
                .iter()
                .any(|&(a, b)| lo.cmplt(b).all() && hi.cmpgt(a).all())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::equipment::intersects_installed_ceiling_light;

    #[test]
    fn recovered_outlets_fit_the_final_ceiling_and_clear_joinery() {
        let mut recovered = 0;
        let mut unserved = 0;
        for seed in 5200..5264 {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Kitchen, 0.65, 0, 0.25)
                    .unwrap();
            let structure = room.columns();
            for host in room.objects.iter().filter(|o| {
                !o.neighbor && matches!(o.kind, ObjectKind::Range | ObjectKind::Cooktop)
            }) {
                let Some(mount) = room
                    .assembly_diagnostics
                    .mounts
                    .iter()
                    .find(|m| m.host == host.id)
                else {
                    unserved += 1;
                    continue;
                };
                let unit = &room.objects[mount.object];
                let product = hood_parameters(unit);
                assert_eq!(unit.kind, ObjectKind::ExtractionHood);
                let (lo, hi) = unit.bounds();
                let top = lo.y + product.canopy_top(unit.size.y, room.generator_version);
                let (a, b) = footprint_bounds(flue_corners(unit, &product));
                let (center, stove) =
                    kitchen::appliances::cooking_surface(host, &kitchen::parameters(host));
                assert!(unit.size.x >= stove.x && unit.size.z >= stove.y * 0.86);
                assert!(unit.position.xz().distance(center.xz()) < 0.001);
                if unit.variant >= 3 {
                    recovered += 1;
                    assert!(product.chimney(unit).1.min_element() >= 0.099);
                }
                for (min, max) in [
                    (lo, hi.with_y(top)),
                    (a.extend(lo.y).xzy(), b.extend(hi.y).xzy()),
                ] {
                    assert!(
                        !intersects_installed_ceiling_light(&room, min, max),
                        "light in {seed}"
                    );
                    for (start, end) in structure.iter().copied().chain(
                        room.objects[..unit.id]
                            .iter()
                            .flat_map(IndoorObject::obstacle_bounds),
                    ) {
                        assert!(
                            !min.cmplt(end + Vec3::splat(0.011)).all()
                                || !max.cmpgt(start - Vec3::splat(0.011)).all(),
                            "blocked exhaust at {seed}"
                        );
                    }
                }
            }
        }
        assert!(
            recovered >= 5 && unserved > 0,
            "{recovered} recovered, {unserved} unserved"
        );
    }
}
