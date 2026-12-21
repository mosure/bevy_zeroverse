use super::*;
use crate::scene::procedural_indoor::layout::PlacementStructure;
use crate::scene::procedural_indoor::objects::kitchen::supplies::towels;
pub(super) mod changing;
mod classroom;
pub(super) mod courtyard;
mod cycling;
pub(super) mod dining;
mod exhibition;
pub(super) mod fitness;
pub(super) mod fitting;
mod fountain;
mod frontage;
pub(super) mod gymnasium;
pub(super) mod hallway;
mod hydration;
pub(super) mod laundry;
pub(super) mod laundry_carts;
mod lecture;
mod lockers;
mod menus;
pub(super) mod presenter;
mod queue;
mod recovery;
pub(super) mod rehearsal;
pub(super) mod retail;
mod side_room;
pub(super) mod stair_hall;
mod study;
mod table_rows;
mod teaching;
pub(super) mod transit;
mod variation;
pub(super) mod waiting;
mod yoga;
use super::super::super::objects::public as geometry;
use std::f32::consts::{FRAC_PI_2, PI};

struct FloorProposal {
    kind: ObjectKind,
    position: Vec3,
    size: Vec3,
    yaw: f32,
}

impl IndoorManifest {
    fn program_finish_lot(&self, index: usize) -> u64 {
        self.functional_programs()[index]
            .parameters
            .finish_lot
            .unwrap_or_else(|| self.seed.wrapping_add(index as u64))
    }

    /// Admit functional contents through the ordinary exact support/overlap gate.
    /// Loose table belongings also honor the shared per-table selection policy.
    pub(super) fn program_prop(
        &mut self,
        support: &IndoorObject,
        kind: ObjectKind,
        offset: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let mut o = self.candidate(
            kind,
            support
                .transform()
                .transform_point(offset + Vec3::Y * support.size.y),
            size,
            support.yaw + yaw,
            rng,
        );
        if kind == ObjectKind::KitchenTowel
            && support.kind == ObjectKind::Bench
            && self.layout == IndoorLayout::LockerRoom
            && self.generator_version >= towels::VERSION
        {
            towels::dress_changing_towel(&mut o);
        }
        if !self.permits_table_item(support, kind) {
            return false;
        }
        o.solid = false;
        o.support = Some(support.id);
        let garden = support.kind == ObjectKind::Table
            && self.layout == IndoorLayout::Courtyard
            && !support.neighbor;
        let personal = matches!(
            kind,
            ObjectKind::Phone
                | ObjectKind::Laptop
                | ObjectKind::WaterBottle
                | ObjectKind::Notebook
                | ObjectKind::Notepad
                | ObjectKind::Pencil
                | ObjectKind::Bag
        );
        let visitor_item = personal
            && matches!(
                support.kind,
                ObjectKind::Desk
                    | ObjectKind::Table
                    | ObjectKind::CoffeeTable
                    | ObjectKind::SideTable
            )
            && self.generator_version
                >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION;
        if !garden && !visitor_item {
            o.finish_seed = support.finish_seed;
        }
        if !self.orient_and_check_prop(&mut o, support, None) {
            return false;
        }
        if let Some(p) = self
            .assembly_diagnostics
            .programs
            .iter_mut()
            .find(|p| p.members.contains(&support.id))
        {
            p.members.push(o.id);
        }
        self.objects.push(o);
        true
    }
    pub(in crate::scene::procedural_indoor::layout) fn furnish_public_programs(&mut self) {
        self.furnish_public_anchors();
        self.furnish_drinking_fountain();
        self.furnish_water_coolers();
        self.furnish_basket_stacks();
        self.furnish_laundry_carts();
        self.furnish_practice_props();
        self.furnish_service_menus();
    }

    fn furnish_public_anchors(&mut self) {
        if self.layout == IndoorLayout::Courtyard {
            self.furnish_courtyard();
            return;
        }
        if self.layout == IndoorLayout::Hallway {
            self.furnish_hallway();
            return;
        }
        if self.layout == IndoorLayout::Gymnasium {
            self.furnish_gymnasium();
            return;
        }
        if self.layout == IndoorLayout::StairHall {
            self.furnish_stair_hall();
            return;
        }
        let zones = self.program.as_ref().unwrap().zones.clone();
        for (zone_index, zone) in zones.into_iter().enumerate() {
            let (min, max) = usable_region(self, &zone);
            let center = (min + max) * 0.5;
            let parameters = ProgramParameters::sample(self.seed, zone_index, self.density);
            let (role, required) = match zone.activity {
                IndoorLayout::ElevatorLanding => (SpaceRole::Transit, vec![ObjectKind::Elevator]),
                IndoorLayout::Cafe => (
                    SpaceRole::Service,
                    vec![ObjectKind::ServiceCounter, ObjectKind::DisplayCase],
                ),
                IndoorLayout::Cafeteria => (
                    SpaceRole::Dining,
                    vec![ObjectKind::ServiceCounter, ObjectKind::TrayReturn],
                ),
                IndoorLayout::Restaurant => (SpaceRole::Dining, vec![ObjectKind::ServiceCounter]),
                IndoorLayout::GroceryStore | IndoorLayout::ClothingStore => {
                    (SpaceRole::Retail, vec![ObjectKind::CheckoutCounter])
                }
                IndoorLayout::RehearsalRoom => (SpaceRole::Teaching, vec![]),
                IndoorLayout::LockerRoom => (SpaceRole::Changing, vec![]),
                IndoorLayout::Laundromat => (SpaceRole::Service, vec![]),
                IndoorLayout::CyclingStudio | IndoorLayout::YogaStudio => {
                    (SpaceRole::Exercise, vec![])
                }
                IndoorLayout::FitnessRoom => (SpaceRole::Exercise, vec![ObjectKind::DumbbellRack]),
                IndoorLayout::Classroom | IndoorLayout::LectureHall => (
                    SpaceRole::Teaching,
                    vec![ObjectKind::TeachingBoard, ObjectKind::Lectern],
                ),
                IndoorLayout::Gallery | IndoorLayout::Showroom => (
                    if zone.activity == IndoorLayout::Gallery {
                        SpaceRole::Exhibition
                    } else {
                        SpaceRole::Demonstration
                    },
                    exhibition::anchors(self, zone_index, zone.activity),
                ),
                IndoorLayout::Workshop => (SpaceRole::Work, vec![]),
                IndoorLayout::Lounge => (SpaceRole::Waiting, vec![]),
                _ => unreachable!("public zone is explicitly typed"),
            };
            let aisle = parameters.aisle_metres * 0.5;
            let venue = matches!(
                zone.activity,
                IndoorLayout::Restaurant
                    | IndoorLayout::FitnessRoom
                    | IndoorLayout::YogaStudio
                    | IndoorLayout::CyclingStudio
                    | IndoorLayout::GroceryStore
                    | IndoorLayout::ClothingStore
                    | IndoorLayout::LockerRoom
                    | IndoorLayout::Laundromat
                    | IndoorLayout::RehearsalRoom
            );
            let mut venue_rng = venue.then(|| {
                stream(
                    self.seed,
                    u64::from_le_bytes(*b"VenueWay") + zone_index as u64,
                )
            });
            let across_x = match zone.activity {
                IndoorLayout::Workshop | IndoorLayout::Lounge => (max - min).x > (max - min).y,
                IndoorLayout::RehearsalRoom => rehearsal::across_x(self.seed, min, max),
                IndoorLayout::LockerRoom => {
                    let size = max - min;
                    size.x > size.y * venue_rng.as_mut().unwrap().random_range(0.77..1.30)
                }
                _ => false,
            };
            let axis_index = usize::from(across_x);
            let axis = venue_rng.as_mut().map_or(center[axis_index], |r| {
                center[axis_index]
                    + (max[axis_index] - min[axis_index]) * r.random_range(-0.115..0.115)
            });
            let axis = if zone.activity == IndoorLayout::Workshop {
                super::circulation::stock_aisle(self, zone_index, min, max, axis_index, axis, aisle)
            } else {
                axis
            };
            let cross_aisles =
                zone.activity.is_retail() || zone.activity == IndoorLayout::Laundromat;
            let axis = if cross_aisles
                || matches!(
                    zone.activity,
                    IndoorLayout::RehearsalRoom
                        | IndoorLayout::LockerRoom
                        | IndoorLayout::Workshop
                        | IndoorLayout::Lounge
                ) {
                super::circulation::aisle_coordinate(self, min, max, axis_index, axis, aisle)
            } else {
                axis
            };
            let side_entry =
                super::circulation::side_entry(self, zone_index, min, max, &parameters);
            let spine = if let Some(route) = &side_entry {
                (route.spine.min, route.spine.max)
            } else if !venue
                && !matches!(zone.activity, IndoorLayout::Workshop | IndoorLayout::Lounge)
            {
                let spine =
                    super::circulation::longitudinal_aisle(self, zone_index, min, max, &parameters);
                (spine.min, spine.max)
            } else if across_x {
                (
                    Vec2::new(min.x, axis - aisle),
                    Vec2::new(max.x, axis + aisle),
                )
            } else {
                (
                    Vec2::new(axis - aisle, min.y),
                    Vec2::new(axis + aisle, max.y),
                )
            };
            let mut reservations = vec![Reservation {
                role: ReservationRole::Circulation,
                min: spine.0,
                max: spine.1,
            }];
            if let Some((cross, approach)) = matches!(
                zone.activity,
                IndoorLayout::Gallery | IndoorLayout::Showroom
            )
            .then(|| super::circulation::exhibition_cross_aisle(self, zone_index, min, max, aisle))
            .flatten()
            {
                reservations[0] = cross;
                reservations.push(approach);
            }
            if let Some(r) = venue_rng
                .as_mut()
                .filter(|_| zone.activity == IndoorLayout::Restaurant)
            {
                reservations.push(Reservation {
                    role: ReservationRole::Circulation,
                    min,
                    max: Vec2::new(max.x, min.y + r.random_range(0.9..1.14)),
                });
            }
            if let Some(r) = venue_rng.as_mut().filter(|_| cross_aisles) {
                let mid = min.y + (max.y - min.y) * r.random_range(0.34..0.66);
                let mid = super::circulation::aisle_coordinate(self, min, max, 1, mid, aisle);
                reservations.push(Reservation {
                    role: ReservationRole::Circulation,
                    min: Vec2::new(min.x, mid - aisle),
                    max: Vec2::new(max.x, mid + aisle),
                });
            }
            if self.layout == IndoorLayout::PublicSuite {
                reservations.push(Reservation {
                    role: ReservationRole::Circulation,
                    min: Vec2::new(min.x, max.y - parameters.aisle_metres),
                    max,
                });
            }
            if let Some(route) = side_entry {
                reservations.push(route.turn);
                reservations.extend(route.arrival);
                reservations.extend(route.foot);
            }
            let index = self.assembly_diagnostics.programs.len();
            // Keep the through aisle inside the inscribed floor rectangle. A
            // changing station can also use the wings alongside a chamfer or
            // recess. Each cabinet, seat and working front tests the real slab.
            let (min, max) = if matches!(
                zone.activity,
                IndoorLayout::LockerRoom | IndoorLayout::Lounge | IndoorLayout::Workshop
            ) {
                (zone.min, zone.max)
            } else {
                (min, max)
            };
            self.assembly_diagnostics.programs.push(ProgramAssembly {
                zone: zone_index,
                activity: zone.activity,
                role,
                capacity_unit: match role {
                    SpaceRole::Work => CapacityUnit::StockStations,
                    SpaceRole::Waiting if zone.activity == IndoorLayout::Lounge => {
                        CapacityUnit::SeatingStations
                    }
                    _ if zone.activity == IndoorLayout::Laundromat => CapacityUnit::LaundryMachines,
                    SpaceRole::Changing => CapacityUnit::LockerBanks,
                    SpaceRole::Transit => CapacityUnit::ElevatorCars,
                    SpaceRole::Retail => CapacityUnit::MerchandisingFixtures,
                    SpaceRole::Exercise => CapacityUnit::ExerciseStations,
                    SpaceRole::Exhibition | SpaceRole::Demonstration => {
                        CapacityUnit::DisplayStations
                    }
                    _ if matches!(
                        zone.activity,
                        IndoorLayout::Cafe | IndoorLayout::Cafeteria | IndoorLayout::Restaurant
                    ) =>
                    {
                        CapacityUnit::SeatingStations
                    }
                    _ => CapacityUnit::ChairStations,
                },
                parameters: parameters.clone(),
                min,
                max,
                members: vec![],
                required: required.clone(),
                requested_capacity: 0,
                accepted_capacity: 0,
                rejected_candidates: 0,
                reservations,
                services: vec![],
                focus: Vec3::new(center.x, 1.25, min.y + 1.2),
            });
            let first = self.objects.len();
            let mut r = stream(self.seed, 8240 + zone_index as u64);
            // Required anchors are placed first. Failure is recorded and validation
            // rejects the program; unrelated furniture cannot satisfy this contract.
            let sizes: Vec<_> = required
                .iter()
                .map(|&kind| {
                    let mut size = geometry::dimensions(kind, r.random());
                    if kind == ObjectKind::ServiceCounter {
                        size.x = parameters.service_length_metres;
                    }
                    size
                })
                .collect();
            let fixed_routes = self.assembly_diagnostics.programs[index].reservations.len();
            let installed = self.generator_version >= dining::SERVICE_VERSION
                && matches!(zone.activity, IndoorLayout::Cafe | IndoorLayout::Cafeteria)
                && self.install_service_line(index, &sizes, &mut r);
            // The tray return can terminate either end of the serving line.
            // Its handedness and installation gap are independent of product sizes.
            let (anchor_gap, reverse_line) = if !installed
                && zone.activity == IndoorLayout::Cafeteria
                && self.generator_version
                    >= crate::scene::procedural_indoor::objects::containers::bins::CONTENTS_VERSION
            {
                let mut line = stream(
                    self.seed,
                    u64::from_le_bytes(*b"TrayLine") ^ zone_index as u64,
                );
                (line.random_range(0.19..0.78), line.random_bool(0.5))
            } else {
                (0.30, false)
            };
            let total = sizes.iter().map(|s| s.x).sum::<f32>()
                + anchor_gap * sizes.len().saturating_sub(1) as f32;
            let mut cursor = center.x - total * 0.5;
            let remaining = if installed { &[][..] } else { &required[..] };
            for (i, &kind) in remaining.iter().enumerate() {
                let mut size = sizes[i];
                if kind == ObjectKind::Elevator
                    && self.generator_version >= transit::BANK_VERSION
                    && self.install_lift_bank(index, size)
                {
                    continue;
                }
                if (zone.activity == IndoorLayout::Restaurant && kind == ObjectKind::ServiceCounter)
                    || kind == ObjectKind::CheckoutCounter
                {
                    self.install_staffed_counter(index, kind, size, &mut r);
                    continue;
                }
                let mut x = cursor + size.x * 0.5;
                cursor += size.x + anchor_gap;
                if reverse_line {
                    x = center.x + (center.x - x);
                }
                if kind == ObjectKind::Lectern
                    && self.generator_version >= geometry::furnishing::lectern::VERSION
                {
                    self.install_presenter_station(index, size);
                    continue;
                }
                let yaw = variation::anchor_yaw(kind, &mut r);
                if let Some(venue_rng) = &mut venue_rng {
                    let (left, right) = if venue_rng.random_bool(0.5) {
                        (min.x, axis - aisle)
                    } else {
                        (axis + aisle, max.x)
                    };
                    let slack = (right - left - size.x).max(0.);
                    x = (left + right) * 0.5 + slack * venue_rng.random_range(-0.40..0.40);
                }
                if kind == ObjectKind::TeachingBoard {
                    x = center.x + (max.x - min.x) * r.random_range(-0.08..0.08);
                    size.x = size.x.min((max.x - min.x) * r.random_range(0.27..0.46));
                }
                if kind == ObjectKind::Lectern {
                    let side = if r.random_bool(0.5) { -1. } else { 1. };
                    x = center.x + side * (max.x - min.x) * r.random_range(0.23..0.34);
                }
                let z = min.y
                    + size.z * 0.5
                    + if kind == ObjectKind::ServiceCounter {
                        1.25
                    } else if dining::needs_staff_access(
                        kind,
                        zone.activity,
                        self.generator_version,
                    ) {
                        r.random_range(1.08..1.42)
                    } else {
                        r.random_range(0.14..0.48)
                    };
                let position = Vec3::new(x, 0., z);
                if self
                    .public_fit(index, kind, position, size, yaw, &mut r)
                    .is_none()
                {
                    let (s, c) = yaw.sin_cos();
                    let extent = Vec2::new(
                        size.x * c.abs() + size.z * s.abs(),
                        size.x * s.abs() + size.z * c.abs(),
                    );
                    let span = max - min - extent - Vec2::splat(0.04);
                    if span.min_element() >= 0. {
                        for uv in variation::recovery_points(10, &mut r) {
                            let q = min + extent * 0.5 + Vec2::splat(0.02) + span * uv;
                            if self
                                .public_fit(index, kind, Vec3::new(q.x, 0., q.y), size, yaw, &mut r)
                                .is_some()
                            {
                                break;
                            }
                        }
                    }
                    if kind == ObjectKind::Elevator
                        && !self.objects[first..].iter().any(|o| o.kind == kind)
                    {
                        self.recover_elevator_anchor(index, size, &mut r);
                    }
                    if kind == ObjectKind::DisplayCase
                        && !self.objects[first..].iter().any(|o| o.kind == kind)
                    {
                        self.recover_display_anchor(index, size, &mut r);
                    }
                    if kind == ObjectKind::DumbbellRack
                        && self.generator_version >= geometry::strength::VERSION
                        && !self.objects[first..].iter().any(|o| o.kind == kind)
                    {
                        self.recover_dumbbell_anchor(index, size, &mut r);
                    }
                }
            }
            if self.generator_version >= 493
                && zone.activity == IndoorLayout::Cafe
                && !installed
                && !required
                    .iter()
                    .all(|kind| self.objects[first..].iter().any(|o| o.kind == *kind))
            {
                self.recover_cafe_pair(index, first, fixed_routes, &sizes, &mut r);
            }
            match zone.activity {
                IndoorLayout::ElevatorLanding => self.transit_program(index, &mut r),
                IndoorLayout::Cafe | IndoorLayout::Cafeteria | IndoorLayout::Restaurant => {
                    self.dining_program(index, &mut r)
                }
                IndoorLayout::GroceryStore | IndoorLayout::ClothingStore => {
                    self.retail_program(index, &mut r)
                }
                IndoorLayout::RehearsalRoom => {
                    self.rehearsal_program(index, &mut r);
                    self.furnish_percussion(index);
                }
                IndoorLayout::LockerRoom => self.changing_program(index, &mut r),
                IndoorLayout::Laundromat => self.laundry_program(index, &mut r),
                IndoorLayout::YogaStudio => self.yoga_program(index, &mut r),
                IndoorLayout::CyclingStudio => self.cycling_program(index, &mut r),
                IndoorLayout::FitnessRoom => self.fitness_program(index, &mut r),
                IndoorLayout::Classroom | IndoorLayout::LectureHall => {
                    self.teaching_program(index, &mut r)
                }
                IndoorLayout::Workshop | IndoorLayout::Lounge => {
                    self.furnish_public_side(index, &zone, &mut r)
                }
                IndoorLayout::Gallery | IndoorLayout::Showroom => {
                    self.exhibition_program(index, &mut r)
                }
                _ => unreachable!(),
            }
            if matches!(zone.activity, IndoorLayout::Cafe | IndoorLayout::Cafeteria) {
                self.assembly_diagnostics.programs[index].required.push(
                    if zone.activity == IndoorLayout::Cafe {
                        if self.objects[first..]
                            .iter()
                            .any(|o| o.kind == ObjectKind::EspressoMachine)
                        {
                            ObjectKind::EspressoMachine
                        } else {
                            ObjectKind::CoffeeMaker
                        }
                    } else {
                        ObjectKind::DrinkDispenser
                    },
                );
            }
            if matches!(
                zone.activity,
                IndoorLayout::Cafe
                    | IndoorLayout::Cafeteria
                    | IndoorLayout::Restaurant
                    | IndoorLayout::Classroom
                    | IndoorLayout::LectureHall
            ) && self.objects[first..]
                .iter()
                .filter(|o| self.assembly_diagnostics.programs[index].counts_toward_capacity(o))
                .count()
                < 2
            {
                let collection = variation::Collection::sample(self.seed, zone_index);
                let linens = self.dining_linens(index);
                for uv in variation::recovery_points(8, &mut r) {
                    if self.objects[first..]
                        .iter()
                        .filter(|o| {
                            self.assembly_diagnostics.programs[index].counts_toward_capacity(o)
                        })
                        .count()
                        >= 2
                    {
                        break;
                    }
                    let mut q = min + Vec2::splat(0.70) + (max - min - Vec2::splat(1.4)) * uv;
                    if matches!(
                        zone.activity,
                        IndoorLayout::Classroom | IndoorLayout::LectureHall
                    ) {
                        let size = collection.chair(&mut r);
                        let yaw = r.random_range(-0.12..0.12);
                        let classroom = zone.activity == IndoorLayout::Classroom;
                        let front = min.y + CLASSROOM_FRONT_M;
                        if classroom {
                            q.y = front + 0.48 + (max.y - front - 0.96).max(0.) * uv.y;
                        }
                        self.public_fit_with(
                            index,
                            FloorProposal {
                                kind: ObjectKind::Chair,
                                position: Vec3::new(q.x, 0., q.y),
                                size,
                                yaw,
                            },
                            &mut r,
                            |o| {
                                o.variant = if classroom { 10 } else { 11 };
                                !classroom || o.bounds().0.z >= front
                            },
                        );
                    } else {
                        self.dining_table(
                            index,
                            Vec3::new(q.x, 0., q.y),
                            0.90,
                            0.,
                            linens.as_ref(),
                            &mut r,
                        );
                    }
                }
                if zone.activity == IndoorLayout::Cafe {
                    self.recover_shared_table(index, first, &mut r);
                }
            }
            self.assembly_diagnostics.programs[index].members =
                (first..self.objects.len()).collect();
            self.assembly_diagnostics.programs[index].accepted_capacity =
                self.assembly_diagnostics.programs[index].realized_capacity(&self.objects);
        }
    }
    pub(super) fn public_fit(
        &mut self,
        index: usize,
        kind: ObjectKind,
        pos: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) -> Option<usize> {
        self.public_fit_with(
            index,
            FloorProposal {
                kind,
                position: pos,
                size,
                yaw,
            },
            rng,
            |_| true,
        )
    }

    /// Prepare paired furniture before clearance, and constrain local recovery
    /// to its row/support domain. Admission still uses the shared placement gate.
    fn public_fit_with(
        &mut self,
        index: usize,
        proposal: FloorProposal,
        rng: &mut ChaCha8Rng,
        prepare: impl Fn(&mut IndoorObject) -> bool,
    ) -> Option<usize> {
        self.public_fit_with_structure(index, proposal, rng, &PlacementStructure::new(), prepare)
    }

    fn public_fit_with_structure(
        &mut self,
        index: usize,
        proposal: FloorProposal,
        rng: &mut ChaCha8Rng,
        structure: &PlacementStructure,
        prepare: impl Fn(&mut IndoorObject) -> bool,
    ) -> Option<usize> {
        let offsets = variation::local_alternatives(rng);
        self.public_fit_at_offsets(index, proposal, rng, structure, &offsets, prepare)
    }

    fn public_fit_at_offsets(
        &mut self,
        index: usize,
        proposal: FloorProposal,
        rng: &mut ChaCha8Rng,
        structure: &PlacementStructure,
        offsets: &[Vec2],
        prepare: impl Fn(&mut IndoorObject) -> bool,
    ) -> Option<usize> {
        let FloorProposal {
            kind,
            position: pos,
            size,
            yaw,
        } = proposal;
        // Deterministic local alternatives, all subject to the same floor/portal,
        // physical-occupancy and circulation constraints as the rest of the engine.
        let core_passes = if kind == ObjectKind::Elevator { 2 } else { 1 };
        let room_lot = self.program_finish_lot(index);
        let cycle_stock = (kind == ObjectKind::StationaryBike && self.generator_version >= 349)
            .then(|| {
                use crate::scene::procedural_indoor::objects::public::cardio;
                let lot = cardio::cycle_lot(room_lot, self.objects.len());
                (lot, cardio::cycle_variant(lot))
            });
        for pass in 0..core_passes {
            for delta in offsets {
                let p = pos + Vec3::new(delta.x, 0., delta.y);
                let mut o = self.floor_candidate(kind, p, size, yaw, rng);
                o.finish_seed = Some(room_lot);
                if let Some((lot, variant)) = cycle_stock {
                    o.finish_seed = Some(lot);
                    o.variant = variant;
                    use crate::scene::procedural_indoor::objects::public::cardio;
                    o.size.y += cardio::extra_stem(&o, self.generator_version);
                }
                if !prepare(&mut o) {
                    self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                    continue;
                }
                if kind == ObjectKind::Elevator {
                    o.variant = 20;
                    // A low soffit may prevent the full-height shaft, but the
                    // fallback still needs a masonry enclosure and car headroom.
                    o.size.y = o.size.y.max(geometry::elevator::MIN_CORE_HEIGHT);
                }
                if kind == ObjectKind::Elevator && pass == 0 {
                    let (lo, hi) = o.bounds();
                    let roof = self.minimum_ceiling_height(lo.xz(), hi.xz());
                    o.size.y = roof - o.position.y - 0.012;
                    o.variant = 20;
                    if o.size.y < 2.70 {
                        continue;
                    }
                }
                let (a, b) = o.bounds();
                let program = &self.assembly_diagnostics.programs[index];
                if a.x < program.min.x
                    || b.x > program.max.x
                    || a.z < program.min.y
                    || b.z > program.max.y
                    || !self.placement_clear_with_structure(&o, 0.035, false, structure)
                {
                    self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                    continue;
                }
                let id = o.id;
                if kind == ObjectKind::Elevator
                    && self.generator_version >= geometry::elevator::LANDING_VERSION
                {
                    o.variant = geometry::elevator::Levels::sample(self.seed).core_variant();
                    if self.generator_version >= geometry::elevator::METRIC_ENTRANCE_VERSION {
                        o.variant |= geometry::elevator::METRIC_ENTRANCE;
                    }
                }
                let operational = match kind {
                    _ if dining::needs_staff_access(
                        kind,
                        program.activity,
                        self.generator_version,
                    ) =>
                    {
                        Some(dining::staff_access(&o))
                    }
                    ObjectKind::Elevator => {
                        Some(transit::door_approach(&o, self.generator_version))
                    }
                    _ => None,
                };
                if let Some(route) = &operational {
                    let supported = if (kind == ObjectKind::Elevator
                        && self.generator_version >= transit::BANK_VERSION)
                        || (route.role == ReservationRole::StaffAccess
                            && self.generator_version >= dining::SERVICE_VERSION)
                    {
                        self.front_supported(
                            program,
                            route,
                            o.position.y,
                            structure.get_or_init(|| self.columns()),
                        )
                    } else {
                        route.min.cmpge(program.min).all() && route.max.cmple(program.max).all()
                    };
                    if !supported
                        || self.objects.iter().filter(|o| o.solid).any(|o| {
                            let (a, b) =
                                crate::scene::procedural_indoor::layout::programs::access::bounds(
                                    o,
                                );
                            route.overlaps(a, b)
                        })
                    {
                        self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                        continue;
                    }
                }
                if matches!(
                    kind,
                    ObjectKind::DumbbellRack
                        | ObjectKind::PowerRack
                        | ObjectKind::WeightBench
                        | ObjectKind::ExerciseMatRack
                        | ObjectKind::ExerciseMat
                        | ObjectKind::StationaryBike
                        | ObjectKind::Treadmill
                ) {
                    let Some(access) = fitness::equipment_access(self, index, &o, structure) else {
                        self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                        continue;
                    };
                    self.assembly_diagnostics.programs[index]
                        .reservations
                        .extend(access);
                }
                let program = &self.assembly_diagnostics.programs[index];
                if waiting::is_waiting_seat(program.activity, kind) {
                    let Some(routes) = waiting::routes(program, &o).filter(|routes| {
                        routes.iter().flatten().all(|route| {
                            self.envelope.as_ref().is_none_or(|e| {
                                crate::scene::procedural_indoor::envelope::polygon::box_inside(
                                    &e.footprint,
                                    route.min,
                                    route.max,
                                    0.,
                                )
                            }) && self.clear_front(
                                program,
                                route,
                                o.position.y,
                                structure.get_or_init(|| self.columns()),
                            )
                        })
                    }) else {
                        self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                        continue;
                    };
                    self.assembly_diagnostics.programs[index]
                        .reservations
                        .extend(routes.into_iter().flatten());
                }
                if self.generator_version >= dining::SERVICE_VERSION {
                    if let Some(route) =
                        dining::guest_access(self.functional_programs()[index].activity, &o)
                    {
                        if !self.clear_front(
                            &self.functional_programs()[index],
                            &route,
                            a.y,
                            structure.get_or_init(|| self.columns()),
                        ) {
                            self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                            continue;
                        }
                        self.assembly_diagnostics.programs[index]
                            .reservations
                            .push(route);
                    }
                }
                if let Some(depth) = frontage::access_depth(kind) {
                    let Some(route) = self.front_access(
                        index,
                        &o,
                        depth,
                        structure.get_or_init(|| self.columns()),
                    ) else {
                        self.assembly_diagnostics.programs[index].rejected_candidates += 1;
                        continue;
                    };
                    self.assembly_diagnostics.programs[index]
                        .reservations
                        .extend(route);
                }
                if kind == ObjectKind::InformationStand
                    && self.generator_version >= geometry::signage::floor_guide::INTRODUCED
                {
                    transit::identify_landing(self, index, &mut o);
                }
                self.objects.push(o);
                if let Some(route) = operational {
                    self.assembly_diagnostics.programs[index]
                        .reservations
                        .push(route);
                }
                return Some(id);
            }
        }
        None
    }
}
