use super::super::super::assemblies::SeatPath;
use super::*;
use crate::scene::procedural_indoor::{
    layout::{dining_places::booth_places, refreshments::CounterService},
    objects::{chairs, tables},
};
use rand::seq::SliceRandom;

mod access;
use access::STAFF_TURN_M;
mod bays;
pub(super) use bays::{service_bays, subtract};
mod espresso;
mod hot_service;
mod line;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
mod pair;
mod side_tables;
pub(super) use side_tables::MIXED_SEATING_VERSION;
mod station;
mod waiter;
pub(super) use line::{guest_access, Front, COUNTER_APRON_M};
pub(in super::super) use line::{validate, SERVICE_VERSION};
pub(super) use station::{needs_staff_access, staff_access};
#[cfg(test)]
mod tests;
impl IndoorManifest {
    pub(super) fn dining_program(&mut self, index: usize, r: &mut ChaCha8Rng) {
        let p = &self.assembly_diagnostics.programs[index];
        let (activity, min, max) = (p.activity, p.min, p.max);
        let communal = activity == IndoorLayout::Cafeteria;
        let rows = communal && p.parameters.table_rows.cafeteria_rows;
        let counters: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                o.kind == ObjectKind::ServiceCounter
                    && o.position.x >= min.x
                    && o.position.x <= max.x
                    && o.position.z >= min.y
                    && o.position.z <= max.y
            })
            .cloned()
            .collect();
        // Service circulation is a first-class relationship. Reserve it before
        // seating; adding it afterward almost always loses to occupied furniture.
        if activity != IndoorLayout::Restaurant {
            self.serving_queue(index, r);
        }
        if self.generator_version >= SERVICE_VERSION {
            for counter in &counters {
                self.connect_station(index, counter);
            }
        }
        let table_rows = rows && self.table_row_program(index, true, r) > 0;
        if !table_rows {
            self.dining_clusters(index, communal, r);
        }
        for counter in counters {
            if activity == IndoorLayout::Restaurant {
                if self.generator_version >= SERVICE_VERSION {
                    self.furnish_side_station(index, &counter);
                } else {
                    self.stock_waiter_station(&counter, r);
                }
                continue;
            }
            if activity == IndoorLayout::Cafe && self.fit_espresso_bar(&counter) {
                continue;
            }
            let service = if communal {
                CounterService::Cafeteria
            } else {
                CounterService::Drinks(Some(ObjectKind::CoffeeMaker))
            };
            self.dress_refreshment_counter(&counter, service);
        }
    }

    /// Reserve the public-facing edge for handing off dishes. Loose service
    /// stock is independently admitted on the back half of the actual counter.
    fn stock_waiter_station(&mut self, counter: &IndoorObject, r: &mut ChaCha8Rng) {
        let bins = r.random_range(2..=5);
        for i in 0..bins {
            let x = counter.size.x * ((i as f32 + r.random_range(0.37..0.63)) / bins as f32 - 0.5);
            let span = r.random_range(0.16..0.27);
            let pos = Vec3::new(x, 0., counter.size.z * r.random_range(-0.24..0.04));
            let yaw = r.random_range(-0.5..0.5);
            self.program_prop(
                counter,
                ObjectKind::Dishware,
                pos,
                Vec3::new(span, r.random_range(0.065..0.16), span),
                yaw,
                r,
            );
        }
    }

    fn dining_clusters(&mut self, index: usize, communal: bool, r: &mut ChaCha8Rng) {
        let p = &self.assembly_diagnostics.programs[index];
        let plan = bays::DiningPlan::sample(p, &self.objects, self.seed, communal);
        let linens = self.dining_linens(index);
        for site in plan.tables {
            self.fit_dining_group(index, site, linens.as_ref(), None, r);
        }
        if let Some(bench) = plan.perimeter_bench {
            let x = bench.position.x;
            self.public_fit_with(index, bench, r, |o| (o.position.x - x).abs() < 0.16);
        }
    }

    pub(super) fn dining_linens(&self, index: usize) -> Option<tables::DiningService> {
        if self.generator_version < tables::LINEN_VERSION {
            return None;
        }
        match self.assembly_diagnostics.programs[index].activity {
            IndoorLayout::Restaurant => Some(tables::DiningService::sample(self.seed, index)),
            IndoorLayout::Cafe => Some(tables::DiningService::for_cafe(self.seed, index)),
            _ => None,
        }
    }

    pub(super) fn recover_dining_table(
        &mut self,
        index: usize,
        pos: Vec3,
        linens: Option<&tables::DiningService>,
        r: &mut ChaCha8Rng,
    ) {
        self.fit_dining_group(
            index,
            bays::TableSite {
                position: pos,
                width: 0.90,
                yaw: 0.,
            },
            linens,
            None,
            r,
        );
    }

    fn fit_dining_group(
        &mut self,
        index: usize,
        site: bays::TableSite,
        linens: Option<&tables::DiningService>,
        paired: Option<side_tables::Opposed>,
        r: &mut ChaCha8Rng,
    ) {
        let bays::TableSite {
            position: pos,
            width,
            yaw,
        } = site;
        let collection = variation::Collection::sample(self.seed, index);
        let mut table_size = collection.table(width, r);
        let activity = self.assembly_diagnostics.programs[index].activity;
        let high_top = high_top(self.seed, index, pos, activity);
        if let Some((height, _)) = high_top {
            table_size.y = height;
        }
        let start = self.objects.len();
        let structure = PlacementStructure::new();
        let Some(id) = self.public_fit_with_structure(
            index,
            FloorProposal {
                kind: ObjectKind::Table,
                position: pos,
                size: table_size,
                yaw,
            },
            r,
            &structure,
            |o| paired.is_none_or(|pair| pair.contains(o)),
        ) else {
            self.assembly_diagnostics.programs[index].requested_capacity += 2;
            return;
        };
        if let Some(service) = linens {
            service.lay(&mut self.objects[id]);
        }
        let table = self.objects[id].clone();
        // Capacity follows usable tabletop perimeter, not the longer offset
        // chair path. This keeps small cafe tops from becoming six-seat tables.
        let outline = tables::outline(&table);
        let occupancy = self.assembly_diagnostics.programs[index]
            .parameters
            .occupancy;
        let capacity = paired.map_or_else(
            || {
                (tables::perimeter(&outline) / r.random_range(0.70..0.92)
                    * occupancy
                    * r.random_range(0.65..1.0))
                .round()
                .clamp(2., 8.) as usize
            },
            |pair| pair.seats,
        );
        self.assembly_diagnostics.programs[index].requested_capacity += capacity;
        let bench_side = if high_top.is_none()
            && matches!(activity, IndoorLayout::Cafe | IndoorLayout::Restaurant)
            && r.random_bool(0.48)
        {
            self.assembly_diagnostics.programs[index].requested_capacity += 1;
            let side = if r.random_bool(0.5) { -1. } else { 1. };
            let depth = r.random_range(0.63..0.76);
            let offset = Vec3::new(
                r.random_range(-0.10..0.10),
                0.,
                side * (table.size.z * 0.5 + depth * 0.5 + r.random_range(0.14..0.26)),
            );
            self.public_fit_with_structure(
                index,
                FloorProposal {
                    kind: ObjectKind::Banquette,
                    position: table.transform().transform_point(offset),
                    size: Vec3::new(table.size.x.max(1.15), r.random_range(0.96..1.17), depth),
                    yaw: yaw + if side > 0. { PI } else { 0. },
                },
                r,
                &structure,
                |o| {
                    o.interaction_target = Some(id);
                    station_clear(&table, o, offset.xz())
                        && booth_places(&table, o, &outline).next().is_some()
                },
            )
            .map(|_| side)
        } else {
            None
        };
        let path = SeatPath::from_outline(&outline, r.random_range(0.46..0.57));
        let phase = r.random_range(0.0..1.0);
        let mut order = (self.generator_version >= chair_stock::VERSION && high_top.is_none())
            .then(|| chair_stock::Order::sample(self.program_finish_lot(index), &table));
        let mut stations: Vec<_> = (0..capacity).collect();
        // Neither a world axis nor the outline's first edge gets first refusal
        // when a doorway, neighboring table or bench blocks some of the seats.
        stations.shuffle(r);
        for station in stations {
            let (point, facing) = if let Some(pair) = paired {
                let Some(seat) = pair.station(&path, table.size.x, station, r) else {
                    continue;
                };
                seat
            } else {
                let fraction =
                    phase + (station as f32 + r.random_range(-0.14..0.14)) / capacity as f32;
                path.sample(fraction)
            };
            if bench_side.is_some_and(|side| point.y * side > table.size.z * 0.25) {
                continue;
            }
            let size = collection.chair(r);
            let variant = high_top.map_or_else(
                || if r.random_bool(0.5) { 3 } else { 4 },
                |(_, stool)| stool,
            );
            let select = chair_stock::station(order, variant);
            let placed = self.public_fit_with_structure(
                index,
                FloorProposal {
                    kind: ObjectKind::Chair,
                    position: table
                        .transform()
                        .transform_point(Vec3::new(point.x, 0., point.y)),
                    size,
                    yaw: table.yaw + facing + r.random_range(-0.22..0.22),
                },
                r,
                &structure,
                |o| {
                    // Admit the final chair geometry and pairing, so leg/top
                    // clearance is checked before this station is accepted.
                    o.interaction_target = Some(id);
                    select(o);
                    if high_top.is_some() {
                        let footprint = chairs::footprint(variant, table.seed, o.seed);
                        o.size = Vec3::new(
                            footprint.x,
                            chairs::stool::fitted_envelope(o, Some(&table)),
                            footprint.y,
                        );
                    }
                    station_clear(&table, o, point) && paired.is_none_or(|pair| pair.contains(o))
                },
            );
            if let (Some(order), Some(chair)) = (&mut order, placed) {
                order.installed(&self.objects[chair]);
            }
        }
        if self.objects.len() == start + 1
            || paired.is_some_and(|_| !side_tables::both_edges(&table, &self.objects[start + 1..]))
        {
            self.objects.truncate(start);
        }
    }
}

/// Local recovery may move a seat slightly, but not across the tabletop or onto
/// another floor level. The shared placement gate checks all physical clearance.
fn station_clear(table: &IndoorObject, seat: &IndoorObject, station: Vec2) -> bool {
    let local = table
        .transform()
        .compute_affine()
        .inverse()
        .transform_point3(seat.position);
    local.xz().distance_squared(station) < 0.40_f32.powi(2)
        && local.xz().dot(station) > 0.
        && (table.position.y - seat.position.y).abs() < 0.015
}

/// One venue can mix dining and high-top stations. Its product line controls
/// height and back style. Each table independently draws from that venue's mix.
fn high_top(seed: u64, zone: usize, pos: Vec3, activity: IndoorLayout) -> Option<(f32, u32)> {
    let prevalence = match activity {
        IndoorLayout::Cafe => 0.55,
        IndoorLayout::Cafeteria => 0.29,
        IndoorLayout::Restaurant => 0.17,
        _ => return None,
    };
    let mut venue = stream(seed, 0x4849_544f_5053 + zone as u64);
    let key = u64::from(pos.x.to_bits()) << 32 | u64::from(pos.z.to_bits());
    let mut table = stream(seed ^ key, 0x4341_4645_5345_4154);
    if !table.random_bool(venue.random_range(0.03..prevalence)) {
        return None;
    }
    Some((
        venue.random_range(0.905..1.085) + table.random_range(-0.014..0.014),
        if venue.random_bool(0.48) { 6 } else { 7 },
    ))
}
