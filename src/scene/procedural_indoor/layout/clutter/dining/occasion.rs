//! Table use and venue service are different decisions. A catered party,
//! an empty top between courses and a customer using a laptop can coexist.
use super::*;

pub(super) const VERSION: u32 = 499;

pub(super) struct Meal {
    pub fraction: f64,
    common: f32,
}

/// Leave common space for condiments or a shared dish. A meal needs the
/// perimeter of the table, unlike a randomly located writing surface.
/// Keep this decision replayable through the public clutter parameters.
impl Meal {
    pub(super) fn sample(activity: IndoorLayout, venue: u64, table: u64) -> Option<Self> {
        let busy = stream(venue, u64::from_le_bytes(*b"MealTime")).random::<f64>();
        let mut r = stream(table, u64::from_le_bytes(*b"MealTurn"));
        let (start, swing) = match activity {
            IndoorLayout::Restaurant => (0.79, 0.20),
            IndoorLayout::Cafeteria => (0.59, 0.35),
            IndoorLayout::Cafe => (0.32, 0.45),
            _ => (0.27, 0.54),
        };
        if !r.random_bool(start + swing * busy) {
            return None;
        }
        Some(Self {
            fraction: if r.random_bool(0.24 + 0.28 * busy) {
                r.random_range(0.84..1.)
            } else {
                r.random_range(0.28..0.86)
            },
            common: r.random_range(0.34..0.72),
        })
    }
}

impl IndoorManifest {
    pub(crate) fn reserve_dining_space(
        &self,
        table: &IndoorObject,
        plan: &mut composition::ClutterProgram,
    ) {
        if self.generator_version < VERSION || plan.target_items == 0 {
            return;
        }
        let Some((activity, venue)) = self.dining_venue(table) else {
            return;
        };
        let Some(meal) = Meal::sample(activity, venue, table.seed) else {
            return;
        };
        plan.clear_center *= meal.common;
        plan.clear_half *= meal.common;
        // A main course needs more area than the same number of personal
        // effects. A low loose-clutter prior should not leave a whole shared
        // table with just one plate. Respect the table's activation and amount
        // and keep the original cap on placement work.
        if self.generator_version >= VISITS_VERSION && public_dining(activity) {
            let amount = self.clutter.sample(table.seed) * self.density;
            let covers = table.size.x * table.size.z * (2.6 + 6.4 * meal.fraction as f32);
            let minimum = (covers * amount).round() as usize;
            plan.target_items = plan.target_items.max(minimum.min(56));
        }
        plan.target_coverage =
            (plan.target_coverage * (1. + 0.65 * meal.fraction as f32)).min(0.55);
    }

    /// A service counter can supply power. Extension strips across a dining
    /// place are uncommon, with a longer tail for mixed café/workspace use.
    pub(in crate::scene::procedural_indoor::layout) fn permits_table_power(
        &self,
        table: &IndoorObject,
    ) -> bool {
        if self.generator_version < VERSION {
            return true;
        }
        let Some((activity, venue)) = self.dining_venue(table) else {
            return true;
        };
        if self.objects.iter().any(|o| {
            o.support == Some(table.id)
                && matches!(
                    o.kind,
                    ObjectKind::Projector | ObjectKind::Monitor | ObjectKind::Laptop
                )
        }) {
            return true;
        }
        let mut house = stream(venue, u64::from_le_bytes(*b"PlugLots"));
        let chance = match activity {
            IndoorLayout::Cafe if cafe_workplace(table.seed).is_some() => {
                house.random_range(0.37..0.83)
            }
            IndoorLayout::Cafe | IndoorLayout::Breakroom => house.random_range(0.08..0.34),
            IndoorLayout::Restaurant => house.random_range(0.015..0.09),
            _ => house.random_range(0.035..0.16),
        };
        stream(table.seed, u64::from_le_bytes(*b"ClubPlug")).random_bool(chance)
    }
}
