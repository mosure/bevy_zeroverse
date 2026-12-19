//! Capacity-aware spatial programs. These are not aliases for the office activity
//! mixture. Geometry, reserved routes, support levels and receipts share one plan.
mod architecture;
mod circulation;
mod furnishing;
mod seating;
mod services;
mod table_rows;
mod ventilation;
pub use seating::LectureSeating;
pub use table_rows::TableRowSeating;
mod validation;
pub use services::MountedUnit;
#[cfg(test)]
mod tests;
use super::super::{envelope::FloorPatch, program::Zone};
use super::*;
pub use architecture::{prepare_architecture, size_room, support_regions};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpaceRole {
    Service,
    Dining,
    Teaching,
    Audience,
    Transit,
    Waiting,
    Exhibition,
    Demonstration,
    Exercise,
    Retail,
    Work,
    Changing,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReservationRole {
    Circulation,
    Queue,
    StaffAccess,
    Viewing,
    DoorApproach,
    EquipmentAccess,
    Browsing,
    FittingAccess,
    PlayingArea,
    SeatingAccess,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reservation {
    pub role: ReservationRole,
    pub min: Vec2,
    pub max: Vec2,
}
impl Reservation {
    pub fn overlaps(&self, lo: Vec3, hi: Vec3) -> bool {
        lo.x < self.max.x - 0.001
            && hi.x > self.min.x + 0.001
            && lo.z < self.max.y - 0.001
            && hi.z > self.min.y + 0.001
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServiceKind {
    Power,
    Water,
    Drain,
    Ventilation,
    Display,
    Data,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServiceConnection {
    pub kind: ServiceKind,
    pub source: usize,
    pub target: usize,
    pub source_point: Vec3,
    pub target_point: Vec3,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramParameters {
    /// Shared stock for this furnished zone. Older assemblies stored only the realized object finishes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_lot: Option<u64>,
    #[serde(default)]
    pub lecture_seating: LectureSeating,
    #[serde(default)]
    pub table_rows: TableRowSeating,
    pub aisle_metres: f32,
    pub row_pitch_metres: f32,
    pub seat_pitch_metres: f32,
    pub row_curvature_metres: f32,
    pub group_rotation_radians: f32,
    pub tier_rise_metres: f32,
    pub collaborative_fraction: f32,
    pub display_spacing_metres: f32,
    pub service_length_metres: f32,
    pub occupancy: f32,
}
impl ProgramParameters {
    pub fn sample(seed: u64, zone: usize, density: f32) -> Self {
        let mut r = stream(seed, 8230 + zone as u64);
        Self {
            finish_lot: Some(stream(seed, u64::from_le_bytes(*b"ZoneLots") ^ zone as u64).random()),
            lecture_seating: LectureSeating::sample(seed, zone),
            table_rows: TableRowSeating::sample(seed, zone),
            aisle_metres: r.random_range(1.10..1.50),
            row_pitch_metres: r.random_range(1.32..1.65),
            seat_pitch_metres: r.random_range(0.84..1.07),
            row_curvature_metres: r.random_range(0.0..0.20),
            group_rotation_radians: r.random_range(-0.22..0.22),
            tier_rise_metres: r.random_range(0.24..0.30),
            collaborative_fraction: r.random(),
            display_spacing_metres: r.random_range(2.0..3.1),
            service_length_metres: r.random_range(1.7..2.7),
            occupancy: 0.60 + 0.40 * density,
        }
    }

    pub(super) fn lecture_rows(&self, start: f32, end: f32) -> Vec<[f32; 2]> {
        if !self.table_rows.lecture_tables {
            return self.lecture_seating.rows(start, end, self.row_pitch_metres);
        }
        // A writing top, a full chair envelope, and a passage behind each row.
        // The surplus varies continuously; even the shortest tier fits the group.
        let minimum = self.table_rows.lecture_depth_metres + 1.02 + self.table_rows.aisle_metres;
        self.lecture_seating.rows_with_clearance(
            start,
            end,
            minimum + self.row_pitch_metres - 1.15,
            minimum,
        )
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramAssembly {
    pub zone: usize,
    pub activity: IndoorLayout,
    pub role: SpaceRole,
    pub capacity_unit: CapacityUnit,
    pub parameters: ProgramParameters,
    pub min: Vec2,
    pub max: Vec2,
    pub members: Vec<usize>,
    pub required: Vec<ObjectKind>,
    pub requested_capacity: usize,
    pub accepted_capacity: usize,
    pub rejected_candidates: usize,
    pub reservations: Vec<Reservation>,
    pub services: Vec<ServiceConnection>,
    pub focus: Vec3,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapacityUnit {
    /// Individual chairs only. Retained for teaching programs and old receipts.
    ChairStations,
    DisplayStations,
    ElevatorCars,
    /// One station per chair or banquette, conservatively counting a shared
    /// bench once instead of estimating how many people fit along its length.
    SeatingStations,
    /// Each bench, mat, bike or treadmill is one independently usable station.
    ExerciseStations,
    /// One stocked fixture accessible from the sales floor.
    MerchandisingFixtures,
    PlayingCourts,
    /// One independently installed cabinet. Stacked dryers have two drum pockets.
    LaundryMachines,
    /// A packing bench or an accessible stock unit in a service room.
    StockStations,
    /// Installed, usable banks. Each bank can contain multiple individual compartments.
    LockerBanks,
}
/// Both stations must face into the same class even after a local placement offset.
fn class_stations_face(
    activity: IndoorLayout,
    instructor: &IndoorObject,
    participant: &IndoorObject,
) -> bool {
    let heading = |yaw: f32| Vec2::new(yaw.sin(), yaw.cos());
    let toward = (instructor.position - participant.position)
        .xz()
        .normalize_or_zero();
    let alignment = if activity == IndoorLayout::YogaStudio {
        0.22
    } else {
        0.55
    };
    toward.dot(heading(participant.yaw)) >= alignment
        && (-toward).dot(heading(instructor.yaw)) >= 0.18
}

impl ProgramAssembly {
    fn longitudinal_axis(&self) -> f32 {
        let aisle = &self.reservations[0];
        (aisle.min.x + aisle.max.x) * 0.5
    }

    /// The accepted instructor bike at the focus of an instructor-led class.
    /// Its local +Z faces the participants. Capacity includes this station.
    pub fn cycling_instructor<'a>(&self, objects: &'a [IndoorObject]) -> Option<&'a IndoorObject> {
        if self.activity != IndoorLayout::CyclingStudio {
            return None;
        }
        self.class_instructor(objects)
    }

    /// Instructor station at the class focus, facing the participants along local +Z.
    pub fn class_instructor<'a>(&self, objects: &'a [IndoorObject]) -> Option<&'a IndoorObject> {
        let kind = match self.activity {
            IndoorLayout::CyclingStudio => ObjectKind::StationaryBike,
            IndoorLayout::YogaStudio => ObjectKind::ExerciseMat,
            _ => return None,
        };
        self.members
            .iter()
            .filter_map(|&id| objects.get(id))
            .find(|o| o.kind == kind && o.position.xz().distance_squared(self.focus.xz()) < 1e-6)
    }

    /// The longitudinal public aisle separates the two dining areas. A suite
    /// can also have a transverse route spanning the full width of the zone.
    pub(crate) fn dining_aisle(&self) -> Option<&Reservation> {
        if !matches!(
            self.activity,
            IndoorLayout::Cafe | IndoorLayout::Cafeteria | IndoorLayout::Restaurant
        ) {
            return None;
        }
        self.reservations.iter().find(|r| {
            r.role == ReservationRole::Circulation && r.min.x > self.min.x && r.max.x < self.max.x
        })
    }

    fn counts_toward_capacity(&self, object: &IndoorObject) -> bool {
        match self.capacity_unit {
            CapacityUnit::StockStations => matches!(
                object.kind,
                ObjectKind::Workbench | ObjectKind::StorageBox | ObjectKind::Locker
            ),
            CapacityUnit::LockerBanks => object.kind == ObjectKind::Locker,
            CapacityUnit::LaundryMachines => matches!(
                object.kind,
                ObjectKind::WashingMachine | ObjectKind::TumbleDryer
            ),
            CapacityUnit::PlayingCourts => false, // Count the reserved playing surfaces.
            CapacityUnit::ChairStations => object.kind == ObjectKind::Chair,
            CapacityUnit::SeatingStations => {
                matches!(
                    object.kind,
                    ObjectKind::Chair | ObjectKind::Banquette | ObjectKind::BeamSeating
                ) || (matches!(
                    self.activity,
                    IndoorLayout::StairHall | IndoorLayout::Courtyard
                ) && object.kind == ObjectKind::Bench)
            }
            CapacityUnit::DisplayStations => matches!(
                object.kind,
                ObjectKind::ExhibitPlinth | ObjectKind::ExhibitionPanel | ObjectKind::DisplayCase
            ),
            CapacityUnit::MerchandisingFixtures => matches!(
                object.kind,
                ObjectKind::GroceryDisplay | ObjectKind::ApparelDisplay
            ),
            CapacityUnit::ElevatorCars => object.kind == ObjectKind::Elevator,
            CapacityUnit::ExerciseStations => matches!(
                object.kind,
                ObjectKind::WeightBench
                    | ObjectKind::PowerRack
                    | ObjectKind::ExerciseMat
                    | ObjectKind::StationaryBike
                    | ObjectKind::Treadmill
            ),
        }
    }

    /// Fitted wall equipment can occupy the perimeter of its architectural zone.
    /// The interior rectangle for loose furnishings may be inset from that wall.
    pub(crate) fn member_region(
        &self,
        scene: &IndoorManifest,
        object: &IndoorObject,
    ) -> (Vec2, Vec2) {
        use super::super::objects::public::education;
        if matches!(
            object.kind,
            ObjectKind::DrinkingFountain | ObjectKind::HandwashBasin
        ) || (object.kind == ObjectKind::Locker
            && education::wall_bank(object)
            && scene.generator_version >= education::FITTED_VERSION)
        {
            if let Some(z) = scene.program.as_ref().and_then(|p| p.zones.get(self.zone)) {
                return (z.min, z.max);
            }
        }
        (self.min, self.max)
    }

    pub fn realized_capacity(&self, objects: &[IndoorObject]) -> usize {
        if self.capacity_unit == CapacityUnit::PlayingCourts {
            return self
                .reservations
                .iter()
                .filter(|r| r.role == ReservationRole::PlayingArea)
                .count();
        }
        self.members
            .iter()
            .filter_map(|&id| objects.get(id))
            .filter(|o| self.counts_toward_capacity(o))
            .count()
    }
}
/// A named architectural support surface can overlap another one in X/Z (e.g. a mezzanine).
/// Elevation is authoritative; this is an export view of the construction model.
/// Furniture overlays retain their separate `IndoorManifest::rug_supports` contours.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupportRegion {
    pub name: String,
    pub min: Vec2,
    pub max: Vec2,
    pub elevation_metres: f32,
    /// Actual support footprint. Bounds alone may include holes or other levels.
    pub triangles: Vec<[Vec2; 3]>,
    pub overhead: bool,
}
fn usable_region(scene: &IndoorManifest, zone: &Zone) -> (Vec2, Vec2) {
    // Staff shelving and packing benches use the perimeter of a back room.
    // Every actual piece still checks the finished shell and operating clearance.
    let (inset, margin) = if zone.activity == IndoorLayout::Workshop
        && scene
            .program
            .as_ref()
            .is_some_and(|p| p.has_public_side_room())
    {
        (0.25, 0.20)
    } else {
        (0.55, 0.35)
    };
    let lo = zone.min + Vec2::splat(inset);
    let hi = zone.max - Vec2::splat(inset);
    let Some(e) = &scene.envelope else {
        return (lo, hi);
    };
    let original = inscribed(&e.footprint, lo, hi, margin, Vec2::ZERO, 4, 0.);
    let full = original.unwrap_or((lo, hi));
    if scene.generator_version < 510 {
        return full;
    }
    // Optimizing area alone can trade the entire last row of seats for
    // unusable length along a wall. Leave room for circulation too. These
    // spans rank proposals, while the actual furniture and access volumes
    // still have to fit the finished slab, doors and partitions.
    let target = match zone.activity {
        IndoorLayout::YogaStudio => Vec2::new(6.3, 7.4),
        // Two banks of four writing stations and a centre aisle.
        // A deep but narrow bay can lose more seats to this aisle
        // than it gains in the rear row.
        IndoorLayout::Classroom => Vec2::new(9.5, CLASSROOM_FRONT_M + 3.6),
        IndoorLayout::Cafe | IndoorLayout::ElevatorLanding => Vec2::new(5.8, 6.0),
        // Two opposing cabinets plus standing space and an open
        // cross aisle. Extra wall length cannot replace that width.
        IndoorLayout::Laundromat => Vec2::splat(4.4),
        _ => return full,
    };
    let score = |span: Vec2| span.min(target).element_product();
    let span = full.1 - full.0;
    // Keep the perimeter of an already usable classroom. The width
    // preference only matters when clawing back space around a recess.
    if zone.activity == IndoorLayout::Classroom && span.x >= 5.9 && span.y >= target.y {
        return full;
    }
    if span.cmpge(target).all() {
        return full;
    }
    let edge = Vec2::splat(0.27);
    // A row of writing stations can shift clear of a deep notch. Keep
    // the long service wall in a café. A short square in one corner can
    // fit the counter and queue but lose the entire seating bay.
    let (limit, min_area) = match zone.activity {
        IndoorLayout::Classroom => (8, 0.),
        // Let a counter shift around a chamfer to keep its turning
        // space. Spend at most a quarter of a usable rectangle on
        // that shift. A failed first search has no area to preserve.
        IndoorLayout::Cafe => (8, original.map_or(0., |_| 0.75 * span.element_product())),
        _ => (4, 0.),
    };
    inscribed(
        &e.footprint,
        zone.min + edge,
        zone.max - edge,
        0.22,
        target,
        limit,
        min_area,
    )
    .filter(|(a, b)| score(*b - *a) > score(span))
    .unwrap_or(full)
}

fn inscribed(
    outline: &[Vec2],
    lo: Vec2,
    hi: Vec2,
    margin: f32,
    target: Vec2,
    limit: usize,
    min_area: f32,
) -> Option<(Vec2, Vec2)> {
    use super::super::envelope::polygon;
    let score = |span: Vec2| (span.min(target).element_product(), span.element_product());
    // Bounded maximum-area search. A single chamfer must not shrink all four
    // sides and erase otherwise usable teaching or dining space.
    let step = (hi - lo) * 0.075;
    // Keep at least a tenth of each span even on the longer search.
    let mut best = None;
    for a in 0..=limit {
        for b in 0..=limit {
            let min = lo + step * Vec2::new(a as f32, b as f32);
            if best
                .as_ref()
                .is_some_and(|(best, _, _)| *best >= score(hi - min))
            {
                break; // Larger b only shortens the available depth.
            }
            // This corner is shared by every upper-right candidate. If it is
            // outside the clearance envelope, none of those boxes can fit.
            if !polygon::contains(outline, min, margin) {
                continue;
            }
            for c in 0..=limit.min(12 - a) {
                for d in 0..=limit.min(12 - b) {
                    let max = hi - step * Vec2::new(c as f32, d as f32);
                    let area = score(max - min);
                    // Increasing d only shortens this rectangle at fixed width.
                    if area.1 < min_area
                        || best.as_ref().is_some_and(|(score, _, _)| *score >= area)
                    {
                        break;
                    }
                    if polygon::box_from_inside_corner(outline, min, max, margin) {
                        if min == lo && max == hi {
                            return Some((min, max));
                        }
                        best = Some((area, min, max));
                        break;
                    }
                }
            }
        }
    }
    best.map(|(_, a, b)| (a, b))
}

/// Keep the front teaching area clear as students pull out their chairs.
const CLASSROOM_FRONT_M: f32 = 2.65;

impl ProgramAssembly {
    /// The installed net occupies its own playing area. A low mat at the fitted
    /// hallway entrance can be walked on; equipment and side-door passages stay clear.
    pub(super) fn space_clear_for(
        &self,
        scene: &IndoorManifest,
        o: &IndoorObject,
        lo: Vec3,
        hi: Vec3,
    ) -> bool {
        if self.activity == IndoorLayout::Classroom
            && scene.generator_version >= 482
            && o.kind == ObjectKind::Chair
            && lo.z < self.min.y + CLASSROOM_FRONT_M - 0.001
            && ((scene.generator_version >= 504 && self.members.contains(&o.id))
                || o.interaction_target.is_some_and(|id| {
                    scene
                        .objects
                        .get(id)
                        .is_some_and(super::super::objects::tables::is_classroom_table)
                        && self.members.contains(&id)
                }))
        {
            return false;
        }
        self.reservations.iter().all(|r| {
            !r.overlaps(lo, hi)
                || (self.activity == IndoorLayout::Hallway
                    && matches!(
                        r.role,
                        ReservationRole::Circulation | ReservationRole::DoorApproach
                    )
                    && floor::entry::walkable_at_entry(scene, o, lo, hi))
                || (r.role == ReservationRole::PlayingArea
                    && self.activity == IndoorLayout::Gymnasium
                    && scene.program.as_ref().is_some_and(|p| {
                        p.volleyball.is_some_and(|c| {
                            (self.members.contains(&o.id)
                                && furnishing::gymnasium::matches_net(o, c))
                                || ((o.id == scene.objects.len() || self.members.contains(&o.id))
                                    && furnishing::gymnasium::class_mat(p.gym_use, c, o))
                        })
                    }))
        })
    }
}

impl IndoorManifest {
    pub fn functional_programs(&self) -> &[ProgramAssembly] {
        &self.assembly_diagnostics.programs
    }
}
