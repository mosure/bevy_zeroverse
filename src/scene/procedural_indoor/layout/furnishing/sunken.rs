use super::*;

impl IndoorManifest {
    /// Seat an otherwise empty conversation bay along its retaining wall,
    /// facing the entry. The ordinary placement path checks both landings,
    /// support, door sweeps, structure and previously accepted furnishings.
    pub(super) fn furnish_sunken_seating(&mut self) {
        let Some(envelope) = &self.envelope else {
            return;
        };
        let Some(bay) = envelope.floor_patches.first().filter(|p| p.height < 0.) else {
            return;
        };
        let activity = self
            .program
            .as_ref()
            .and_then(|p| p.zone_containing(bay.min, bay.max))
            .map_or(self.layout, |z| z.activity);
        if !activity.prefers_soft_seating() {
            return;
        }
        let Some(steps) = &envelope.step_installation else {
            return;
        };
        let Some(entry) = steps.walk_edges.last() else {
            return;
        };
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"BaySeats"));
        if !rng.random_bool(0.44 + f64::from(self.density) * 0.46)
            || self.objects.iter().any(|o| {
                o.solid
                    && !o.neighbor
                    && bay.contains(o.position.xz())
                    && (o.position.y - bay.height).abs() < 0.04
            })
        {
            return;
        }
        let k = steps.run_axis.index();
        let cross = 1 - k;
        let mut position = (bay.min + bay.max) * 0.5;
        let width = bay.max[cross] - bay.min[cross] - 0.24;
        let mut forward = Vec2::ZERO;
        forward[k] = (entry.coordinate_m - position[k]).signum();
        let heading = forward.x.atan2(forward.y);
        let (kind, size, yaw) = if rng.random_bool(0.57) {
            // Sofa fronts face local -Z. Backed benches face local +Z.
            let size = crate::scene::procedural_indoor::objects::seating::dimensions_for_bay(
                &mut rng, width, 0.,
            );
            (ObjectKind::Sofa, size, heading + std::f32::consts::PI)
        } else {
            let size = Vec3::new(
                rng.random_range(1.08..width.min(2.4)),
                rng.random_range(0.69..0.96),
                rng.random_range(0.46..0.66),
            );
            (ObjectKind::Bench, size, heading)
        };
        let setback = rng.random_range(0.08..0.19);
        position[k] -= forward[k] * ((bay.max[k] - bay.min[k] - size.z) * 0.5 - setback);
        position[cross] += (width - size.x) * rng.random_range(-0.47..0.47);
        self.add(kind, position.extend(bay.height).xzy(), size, yaw, &mut rng);
    }
}
