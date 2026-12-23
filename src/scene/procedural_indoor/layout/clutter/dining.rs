//! Service follows the chairs and booth places actually admitted, including curved
//! tabletops. Clear, drinks-only and work tables remain part of the same room.
use super::*;
use crate::scene::procedural_indoor::{
    clutter::beverages::glassware::{Form, Stock},
    clutter::napkin::Fold,
    layout::dining_places::{nearest_edge, public_dining, MAX_DINING_REACH_M, VISITS_VERSION},
    objects::{
        kitchen::{self, dishware, flatware},
        tables,
    },
    placement::rotated_half,
};
use rand::seq::SliceRandom;
use std::cell::OnceCell;

mod occasion;
mod setting;
mod tableside;

/// Venue stock is shared across tables. Glassware and linen use independent draws.
pub(super) struct TableService {
    lots: [Stock; 2],
    offers: ChaCha8Rng,
    probability: f64,
    activity: IndoorLayout,
    venue: u64,
    pub(super) tableside: Option<tableside::Tableside>,
}
impl TableService {
    fn new(activity: IndoorLayout, venue: u64, table: u64) -> Self {
        let mut offers = stream(table, u64::from_le_bytes(*b"ServeH2O"));
        let mut stock = stream(
            if offers.random_bool(0.19) {
                table
            } else {
                venue
            },
            u64::from_le_bytes(*b"GlassLot"),
        );
        let (chance, stemware) = match activity {
            IndoorLayout::Restaurant => (0.54..0.94, 0.34),
            IndoorLayout::Cafe => (0.25..0.74, 0.07),
            IndoorLayout::Cafeteria => (0.18..0.64, 0.01),
            _ => (0.22..0.71, 0.12),
        };
        let lots = std::array::from_fn(|_| {
            let form = if stock.random_bool(stemware) {
                Form::Goblet
            } else {
                Form::ALL[stock.random_range(0..4)]
            };
            Stock::new(form, stock.random())
        });
        let probability = offers.random_range(chance);
        Self {
            lots,
            offers,
            probability,
            activity,
            venue,
            tableside: None,
        }
    }
    pub(super) fn offer_glass(&mut self) -> Option<Stock> {
        self.offers
            .random_bool(self.probability)
            .then(|| self.lots[usize::from(self.offers.random_bool(0.25))])
    }
}

struct NapkinStock {
    fold: Fold,
    weave: tables::LinenWeave,
    cut_m: f32,
    place_fraction: f64,
}

impl NapkinStock {
    fn for_table(service: &TableService, table: &IndoorObject) -> Option<Self> {
        let prevalence = match service.activity {
            IndoorLayout::Restaurant => 0.84,
            IndoorLayout::Cafe => 0.43,
            IndoorLayout::Cafeteria => 0.15,
            _ => 0.26,
        };
        let mut stock = stream(service.venue, u64::from_le_bytes(*b"napkinCo"));
        if !stock.random_bool(prevalence) {
            return None;
        }
        let mut table_rng = stream(table.seed, u64::from_le_bytes(*b"napkinTb"));
        let house = tables::LinenWeave::ALL[stock.random_range(0..4)];
        let weave = if table_rng.random_bool(0.28) {
            tables::dining_linen(table).map_or(house, |linen| linen.weave)
        } else {
            house
        };
        let upright = if service.activity == IndoorLayout::Restaurant {
            0.24
        } else {
            0.07
        };
        let house_fold = Fold::sample(&mut stock, upright);
        Some(Self {
            fold: if table_rng.random_bool(0.17) {
                Fold::sample(&mut table_rng, upright)
            } else {
                house_fold
            },
            weave,
            cut_m: stock.random_range(0.32..0.48),
            place_fraction: table_rng.random_range(0.42..0.98),
        })
    }
}

fn venue_seed(room: u64, zone: u64) -> u64 {
    room.wrapping_add(zone.wrapping_mul(0x9e3779b97f4a7c15))
}

fn cafe_workplace(table_seed: u64) -> Option<ChaCha8Rng> {
    let mut work = stream(table_seed, u64::from_le_bytes(*b"CafeWork"));
    work.random_bool(0.32).then_some(work)
}

impl IndoorManifest {
    /// The station carries the house lots. Individual dining tables can
    /// still mix in a replacement lot from a different supplier.
    pub(in crate::scene::procedural_indoor::layout) fn house_glassware(
        &self,
        index: usize,
    ) -> [Stock; 2] {
        let venue = venue_seed(self.seed, index as u64 + 1);
        TableService::new(self.functional_programs()[index].activity, venue, venue).lots
    }

    pub(in crate::scene::procedural_indoor) fn dining_venue(
        &self,
        table: &IndoorObject,
    ) -> Option<(IndoorLayout, u64)> {
        if table.kind != ObjectKind::Table || table.neighbor {
            return None;
        }
        let (activity, zone) = self
            .functional_programs()
            .iter()
            .enumerate()
            .find(|(_, program)| program.members.contains(&table.id))
            .map(|(index, program)| (program.activity, index as u64 + 1))
            .or_else(|| {
                // Workplace leaves can be staff dining areas. Conversely a
                // meeting table across a partition should not inherit a meal
                // from the breakroom on the other side of the door.
                if self.generator_version
                    < crate::scene::procedural_indoor::program::SOCIAL_SPACE_VERSION
                {
                    return None;
                }
                let program = self.program.as_ref()?;
                let id = program.containing_zone(table.position.xz())?;
                let local = program.zones[id].activity;
                (local == IndoorLayout::Breakroom || self.layout == IndoorLayout::Breakroom)
                    .then_some((local, id as u64 + 1))
            })
            .unwrap_or((self.layout, 0));
        matches!(
            activity,
            IndoorLayout::Cafe
                | IndoorLayout::Cafeteria
                | IndoorLayout::Restaurant
                | IndoorLayout::Kitchen
                | IndoorLayout::Kitchenette
                | IndoorLayout::Breakroom
        )
        .then_some((activity, venue_seed(self.seed, zone)))
    }
    pub(in crate::scene::procedural_indoor::layout) fn is_dining_table(
        &self,
        table: &IndoorObject,
    ) -> bool {
        self.dining_venue(table).is_some()
    }
    pub(super) fn table_service(&self, table: &IndoorObject) -> Option<TableService> {
        let (activity, venue) = self.dining_venue(table)?;
        let mut service = TableService::new(activity, venue, table.seed);
        if self.generator_version >= VISITS_VERSION && public_dining(activity) {
            service.tableside = Some(tableside::Tableside::for_venue(&service, table));
        }
        Some(service)
    }

    /// Choose a working place before loose decorations occupy its writing surface.
    pub(in crate::scene::procedural_indoor::layout) fn fit_cafe_workplace(
        &mut self,
        table: &IndoorObject,
    ) {
        if self.generator_version < crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION
            || !self.clutter.active(table.seed)
            || self
                .dining_venue(table)
                .is_none_or(|(layout, _)| layout != IndoorLayout::Cafe)
        {
            return;
        }
        let Some(mut work) = cafe_workplace(table.seed) else {
            return;
        };
        let plan = composition::parameters(self, table);
        let budget = SurfaceBudget::on_table(self, table, &plan);
        if budget.full() {
            return;
        }
        let mut seats: Vec<_> = self
            .objects
            .iter()
            .filter(|s| s.kind == ObjectKind::Chair && s.interaction_target == Some(table.id))
            .map(|s| s.id)
            .collect();
        seats.shuffle(&mut work);
        for id in seats.into_iter().take(2) {
            if self.place_study_laptop(table, id, budget.limit - budget.area, &mut work) {
                break;
            }
        }
    }

    pub(super) fn dress_meal(
        &mut self,
        table: &IndoorObject,
        plan: &composition::ClutterProgram,
        budget: &mut SurfaceBudget,
        service: &mut TableService,
        outline: &OnceCell<Vec<Vec2>>,
        inventory: &mut inventory::Inventory,
    ) {
        let mut r = stream(table.seed, 0x44494e494e47);
        if budget.full() {
            return;
        }
        let mut seats = self.dining_places(table, outline);
        if seats.is_empty() {
            return;
        }
        if self.generator_version >= occasion::VERSION {
            inventory.at_meal(
                table.seed,
                seats.len(),
                budget.count(ObjectKind::Laptop) > 0,
            );
        }
        // Drinks belong to diners. A second vessel often accompanies coffee or
        // a meal, and an occasional shared bottle can stay on the table.
        // An unseated serving table keeps its ordinary stock and clutter budget.
        let mut beverages = stream(table.seed, 0x4452494e4b53);
        let first = beverages.random_range(0.30..0.95);
        let second = beverages.random_range(0.08..0.45);
        budget.drink_limit = usize::from(beverages.random_bool(0.20));
        for _ in &seats {
            if beverages.random_bool(first) {
                budget.drink_limit += 1 + usize::from(beverages.random_bool(second));
            }
        }
        // A working diner keeps their place while the remaining seats can be served.
        if service.activity == IndoorLayout::Cafe && budget.count(ObjectKind::Laptop) > 0 {
            for laptop in self
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Laptop && o.support == Some(table.id))
            {
                seats.retain(|s| Some(s.seat_id) != laptop.interaction_target);
            }
        }
        if let Some(tableside) = &mut service.tableside {
            tableside.offer(&seats, table.seed);
        }
        let meal = if self.generator_version >= occasion::VERSION {
            let Some(m) = occasion::Meal::sample(service.activity, service.venue, table.seed)
            else {
                return;
            };
            Some(m)
        } else if !r.random_bool(if self.layout == IndoorLayout::Restaurant {
            0.88
        } else {
            0.65
        }) {
            return;
        } else {
            None
        };
        // A cafe set may share its glaze, service style and some place settings,
        // while a shared lunch table can contain several different collections.
        seats.shuffle(&mut r);
        let outline = outline.get_or_init(|| tables::outline(table));
        let served_fraction = meal
            .as_ref()
            .map_or_else(|| r.random_range(0.32..0.98), |m| m.fraction);
        let bowl_fraction = r.random_range(0.08..0.74);
        let utensil_fraction = r.random_range(0.28..0.92);
        let shared_stock = r.random_bool(0.76);
        let stock = r.random();
        let linen = NapkinStock::for_table(service, table);
        let mut linen_rng = stream(table.seed, u64::from_le_bytes(*b"napkinAt"));
        let mut retries = meal
            .as_ref()
            .map(|_| stream(table.seed, u64::from_le_bytes(*b"FitPlate")));
        for seat in seats {
            if budget.full() {
                break;
            }
            if !r.random_bool(served_fraction) {
                continue;
            }
            let Some((edge, tangent)) = seat
                .booth_edge
                .or_else(|| nearest_edge(outline, seat.position))
            else {
                continue;
            };
            let inward = tangent.perp();
            let yaw = inward.x.atan2(inward.y);
            let bowl = r.random_bool(bowl_fraction);
            let dish = if !bowl && meal.is_some() {
                items::sizing::dinner_plate(&mut r)
            } else {
                items::sizing::dish(u8::from(bowl), &mut r)
            };
            if meal.is_some() && budget.area + dish.x * dish.z > budget.limit {
                continue;
            }
            let mut with_soup = false;
            let mut place = |kind,
                             size: Vec3,
                             pos: Vec2,
                             yaw,
                             variant,
                             glass: Option<Stock>,
                             r: &mut ChaCha8Rng| {
                let area = size.x * size.z;
                if budget.full()
                    || !budget.permits(kind)
                    || seat.position.distance_squared(pos) > MAX_DINING_REACH_M.powi(2)
                    || budget.area + area > budget.limit
                    || (pos - plan.clear_center)
                        .abs()
                        .cmplt(plan.clear_half + rotated_half(size.xz(), yaw))
                        .all()
                {
                    return false;
                }
                let world =
                    table
                        .transform()
                        .transform_point(Vec3::new(pos.x, table.size.y, pos.y));
                let mut object = self.candidate(kind, world, size, table.yaw + yaw, r);
                if let Some(v) = variant {
                    object.variant = v;
                }
                if let Some(stock) = glass {
                    stock.apply(&mut object);
                }
                if matches!(kind, ObjectKind::Dishware | ObjectKind::TableNapkin) {
                    object.interaction_target = Some(seat.seat_id);
                }
                if shared_stock && matches!(kind, ObjectKind::Dishware | ObjectKind::Flatware) {
                    object.finish_seed = Some(stock);
                }
                if with_soup && kind == ObjectKind::Flatware {
                    object.variant |= flatware::SOUP_SPOON;
                }
                if self.admit_supported_prop_with_outline(table, object, Some(outline)) {
                    let admitted = self.objects.last().unwrap();
                    // Remember only this place setting, across optional linen
                    // and either side of the dish. No extra placement draws.
                    if meal.is_some() && bowl && kind == ObjectKind::Dishware {
                        with_soup = kitchen::serving_for_object(admitted, self.generator_version)
                            == Some(kitchen::Serving::Soup);
                    }
                    budget.record(admitted);
                    true
                } else {
                    false
                }
            };
            let variant = if bowl {
                dishware::SERVED_BOWL
            } else {
                dishware::SERVED_PLATE
            };
            let Some(setting::Setting {
                center,
                half,
                across: dish_across,
            }) = setting::Setting::fit(
                dish.xz(),
                edge,
                tangent,
                &mut r,
                retries.as_mut(),
                |pos, angle, rng| {
                    place(
                        ObjectKind::Dishware,
                        dish,
                        pos,
                        angle,
                        Some(variant),
                        None,
                        rng,
                    )
                },
            )
            else {
                continue;
            };
            if let Some(linen) = linen
                .as_ref()
                .filter(|s| linen_rng.random_bool(s.place_fraction))
            {
                let size = linen.fold.folded_size(linen.cut_m, &mut linen_rng);
                let favored_side = if linen_rng.random_bool(0.5) { -1. } else { 1. };
                for side in [favored_side, -favored_side] {
                    let angle = yaw + linen_rng.random_range(-0.47..0.47);
                    let margin = linen_rng.random_range(0.019..0.057);
                    let reach = dish_across + rotated_half(size.xz(), angle - yaw).x;
                    let pos = center
                        + tangent * side * (reach + margin)
                        + inward * linen_rng.random_range(-0.022..0.078);
                    if place(
                        ObjectKind::TableNapkin,
                        size,
                        pos,
                        angle,
                        Some(linen.fold.variant(linen.weave)),
                        None,
                        &mut linen_rng,
                    ) {
                        break;
                    }
                }
            }
            let handed = if r.random_bool(0.50) { 1. } else { -1. };
            if r.random_bool(utensil_fraction) {
                let size = items::sizing::loose(ObjectKind::Flatware, &mut r).unwrap();
                let pos = center
                    + tangent
                        * handed
                        * (tangent.abs().dot(half) + size.x * 0.5 + r.random_range(0.025..0.075))
                    + inward * r.random_range(-0.032..0.046);
                let angle = yaw + r.random_range(-0.32..0.32);
                if !place(ObjectKind::Flatware, size, pos, angle, None, None, &mut r) {
                    if let Some(fit) = &mut retries {
                        let angle = yaw + fit.random_range(-0.12..0.12);
                        let reach = dish_across + rotated_half(size.xz(), angle - yaw).x;
                        let pos = center
                            - tangent * handed * (reach + fit.random_range(0.019..0.040))
                            + inward * fit.random_range(-0.016..0.049);
                        place(ObjectKind::Flatware, size, pos, angle, None, None, &mut r);
                    }
                }
            }
            if r.random_bool(0.57) {
                let packaged = decor::drink(&mut r);
                let glass = service.offer_glass();
                let (kind, size) =
                    glass.map_or(packaged, |sku| (ObjectKind::DrinkingGlass, sku.size));
                let pos = center
                    - tangent
                        * handed
                        * (dish.x * 0.5 + size.x * 0.5 + r.random_range(0.035..0.095))
                    + inward * r.random_range(0.04..0.16);
                let angle = r.random_range(-PI..PI);
                place(kind, size, pos, angle, None, glass, &mut r);
            }
        }
    }
}
