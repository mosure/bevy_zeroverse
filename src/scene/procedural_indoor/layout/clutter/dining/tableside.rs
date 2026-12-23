//! A house style is a preference, not one kit repeated at every table.
//! Reuse the admitted place edges for beverages even between meal courses.
use super::*;
use crate::scene::procedural_indoor::layout::dining_places::DiningPlace;

pub(in super::super) struct Tableside {
    centerpiece: Option<ObjectKind>,
    dispenser: bool,
    places: Vec<DiningPlace>,
    attention: f64,
}

impl Tableside {
    pub(super) fn for_venue(service: &TableService, table: &IndoorObject) -> Self {
        let mut house = stream(service.venue, u64::from_le_bytes(*b"HouseKit"));
        let mut r = stream(table.seed, u64::from_le_bytes(*b"MealEdge"));
        let (florist, paper) = match service.activity {
            IndoorLayout::Cafe => (0.59, 0.46),
            IndoorLayout::Cafeteria => (0.29, 0.61),
            IndoorLayout::Restaurant => (0.76, 0.19),
            _ => (0.47, 0.48),
        };
        // Keep a few rooms with little tabletop decoration. It is a ceiling
        // on scatter, never a requirement to place a prop or relax clearance.
        let flowers = house.random_bool(florist);
        let amount = if flowers { 0.64..0.98 } else { 0.09..0.47 };
        let arrangement = if house.random_bool(florist * 0.74) {
            0.74
        } else {
            0.17
        };
        let centerpiece = r.random_bool(house.random_range(amount)).then(|| {
            if r.random_bool(arrangement) {
                ObjectKind::Vase
            } else {
                ObjectKind::Plant
            }
        });
        let dispenser = r.random_bool(if house.random_bool(paper) {
            house.random_range(0.46..0.91)
        } else {
            house.random_range(0.04..0.19)
        });
        Self {
            centerpiece,
            dispenser,
            places: Vec::new(),
            attention: r.random_range(0.57..0.92),
        }
    }

    pub(in super::super) fn permits(&self, kind: ObjectKind, budget: &SurfaceBudget) -> bool {
        match kind {
            ObjectKind::Vase | ObjectKind::Plant => {
                Some(kind) == self.centerpiece
                    && budget.count(ObjectKind::Vase) + budget.count(ObjectKind::Plant) == 0
            }
            ObjectKind::TissueBox => self.dispenser,
            _ => true,
        }
    }

    pub(super) fn offer(&mut self, seats: &[DiningPlace], seed: u64) {
        self.places.extend_from_slice(seats);
        self.places
            .shuffle(&mut stream(seed, u64::from_le_bytes(*b"DrinkBay")));
    }

    /// Use a regular loose-item attempt. Variations are proportional so a
    /// pot retains a compatible crown, and diners can see across the table.
    pub(in super::super) fn flowers(
        &self,
        table: &IndoorObject,
        budget: &SurfaceBudget,
        r: &mut ChaCha8Rng,
    ) -> Option<(ObjectKind, Vec3)> {
        let kind = self.centerpiece?;
        if !self.permits(kind, budget) || (budget.count_limit == 1 && r.random_bool(0.6)) {
            return None;
        }
        let size = items::sizing::loose(kind, r)?;
        let width = (table.size.x.min(table.size.z) * 0.31).clamp(0.16, 0.32);
        let height = r.random_range(0.21_f32..0.39);
        let scale = 1.0_f32.min(width / size.x.max(size.z)).min(height / size.y);
        Some((kind, size * scale))
    }

    /// The dish builder can already provide a drink with a meal. For other
    /// rounds prefer a diner-facing edge to a random desktop cluster. Each
    /// place is tried at most once, within the ordinary table attempt budget.
    pub(in super::super) fn drink(
        &mut self,
        table: &IndoorObject,
        outline: &OnceCell<Vec<Vec2>>,
        composition: &composition::ClutterProgram,
        size: Vec3,
        r: &mut ChaCha8Rng,
    ) -> Option<(Vec3, f32)> {
        if self.places.is_empty() || !r.random_bool(self.attention) {
            return None;
        }
        let seat = self.places.pop()?;
        let (edge, tangent) = seat.booth_edge.or_else(|| {
            nearest_edge(
                outline.get_or_init(|| tables::outline(table)),
                seat.position,
            )
        })?;
        let inward = tangent.perp();
        let yaw = r.random_range(-PI..PI);
        let gap = inward.abs().dot(rotated_half(size.xz(), yaw));
        let hand = if r.random_bool(0.52) { 1. } else { -1. };
        let p = edge
            + tangent * (hand * r.random_range(0.065..0.25))
            + inward * (gap + r.random_range(0.055..0.19));
        let pos = Vec3::new(p.x, 0., p.y);
        (p.distance_squared(seat.position) <= MAX_DINING_REACH_M.powi(2)
            && composition.fits_at(table, pos, size, yaw))
        .then_some((pos, yaw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::dining_places::VISITS_VERSION;

    #[test]
    fn an_edge_offer_is_reachable_and_tried_only_once() {
        let mut served = 0;
        for seed in 8_330_005..8_330_017 {
            let room = IndoorManifest::furnished_fixture(
                VISITS_VERSION,
                seed,
                IndoorLayout::Restaurant,
                0.65,
                0.,
            )
            .unwrap();
            let mut rng = stream(seed, 1);
            for table in room.objects.iter().filter(|o| room.is_dining_table(o)) {
                let outline = OnceCell::new();
                let places = room.dining_places(table, &outline);
                let plan = composition::parameters(&room, table);
                let mut round = room.table_service(table).unwrap().tableside.unwrap();
                round.offer(&places, table.seed);
                round.attention = 1.;
                let size = Vec3::new(0.078, 0.135, 0.078);
                for n in (0..places.len()).rev() {
                    let seat = round.places[n];
                    if let Some((pos, yaw)) = round.drink(table, &outline, &plan, size, &mut rng) {
                        assert!(pos.xz().distance(seat.position) <= MAX_DINING_REACH_M + 1e-5);
                        assert!(plan.fits_at(table, pos, size, yaw));
                        served += 1;
                    }
                    assert_eq!(round.places.len(), n);
                }
                assert!(round
                    .drink(table, &outline, &plan, size, &mut rng)
                    .is_none());
            }
        }
        assert!(served > 10, "only {served} drinks");
    }
}
