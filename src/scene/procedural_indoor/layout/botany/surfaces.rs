//! Greenery on real furniture tops, after shelves and functional equipment exist.
//! The entire canopy is admitted, not only the pot's smaller contact patch.
use super::*;
use crate::scene::procedural_indoor::layout::dining_places::{public_dining, VISITS_VERSION};
use crate::scene::procedural_indoor::{layout::surfaces::accents::top_bounds, objects, plants};
use std::f32::consts::TAU;

/// Eligible, genuinely flat tops. Cooking/washing surfaces, appliance lids and
/// display-case glazing are deliberately not used as decorative plant supports.
fn support_weight(kind: ObjectKind) -> Option<f32> {
    use ObjectKind::*;
    Some(match kind {
        Desk | Table | KitchenCounter => 1.,
        CoffeeTable | SideTable | DrawerUnit => 1.25,
        Cabinet | Bookcase | WallShelf => 1.65,
        _ => return None,
    })
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_supported_botany(&mut self) {
        let program = BotanyProgram::sample(self.seed);
        // A bounded pass over existing supports; no navigation or mesh build is
        // needed. Per-support streams prevent a failed fit shifting every plant.
        let supports: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && support_weight(o.kind).is_some()
                    && !self.is_lecture_desk(o)
                    && !objects::tables::is_classroom_table(o)
            })
            .cloned()
            .collect();
        for support in supports {
            let mut rng = stream(self.seed ^ support.seed, 6262);
            let working = self.working_shelf(&support);
            let mut probability = program.tabletop_fraction
                * (0.40 + program.abundance * 0.60)
                * support_weight(support.kind).unwrap();
            // A broad working ledge can still take one pot. Keep most of
            // the deck available for its supplies.
            if working {
                probability *= ((support.size.x - 0.58) * 0.76).clamp(0., 0.52);
            }
            if !self.permits_table_item(&support, ObjectKind::Plant)
                || self.reserved_landing(&support)
                || !rng.random_bool(probability.min(0.95) as f64)
                // Let the meal and its usable seats go first. The service
                // pass chooses one arrangement, including a possible plant.
                || (self.generator_version >= VISITS_VERSION
                    && self.dining_venue(&support).is_some_and(|(activity, _)| public_dining(activity)))
            {
                continue;
            }
            let cluster = !working
                && matches!(
                    support.kind,
                    ObjectKind::Cabinet | ObjectKind::Bookcase | ObjectKind::WallShelf
                )
                && support.size.x > 1.0
                && rng.random_bool((program.clustering * 0.55) as f64);
            for _ in 0..if cluster { 2 } else { 1 } {
                self.plant_on_surface(&support, &program, &mut rng);
            }
        }
    }

    fn plant_on_surface(
        &mut self,
        support: &IndoorObject,
        program: &BotanyProgram,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let (min, max) = top_bounds(support, self.generator_version);
        for _ in 0..12 {
            let variant = program.species(rng);
            let mut size = plants::sample_size(variant, true, rng);
            // A shallow shelf gets a naturally small cultivar; retain the whole
            // plant's proportions and sample spare space instead of a tight fit.
            let available = (max - min).min_element() - 0.05;
            let scale = (available * rng.random_range(0.46..0.86) / size.x.max(size.z)).min(1.);
            size *= scale;
            if size.x.min(size.z) < 0.10 || size.y < 0.08 {
                continue;
            }
            let yaw = rng.random_range(0.0..TAU);
            let (s, c) = yaw.sin_cos();
            let half = Vec2::new(
                c.abs() * size.x + s.abs() * size.z,
                s.abs() * size.x + c.abs() * size.z,
            ) * 0.5;
            let lo = min + half + Vec2::splat(0.025);
            let hi = max - half - Vec2::splat(0.025);
            if lo.cmpge(hi).any() {
                continue;
            }
            let mut uv = Vec2::new(rng.random(), rng.random());
            // Most work-desk plants leave a usable central work area, but no
            // compulsory back edge, corner, axis or equally spaced grid exists.
            if support.kind == ObjectKind::Desk && rng.random_bool(0.70) {
                uv.x = if uv.x < 0.5 {
                    uv.x * 0.40
                } else {
                    0.80 + (uv.x - 0.5) * 0.40
                };
            }
            let xy = lo + (hi - lo) * uv;
            let position =
                support
                    .transform()
                    .transform_point(Vec3::new(xy.x, support.size.y, xy.y));
            let mut plant =
                self.candidate(ObjectKind::Plant, position, size, support.yaw + yaw, rng);
            plant.variant = variant;
            plant.solid = false;
            plant.support = Some(support.id);
            if !self.ornament_clear(&plant, support) {
                self.rejected_placements += 1;
                continue;
            }
            self.objects.push(plant);
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests;
