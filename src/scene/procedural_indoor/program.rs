//! Replayable spatial program: recursively split usable space, retain real portals,
//! then populate each leaf with dimensioned functional groups. All units are metres.
pub mod activity;
pub mod boardroom;
pub mod court;
pub mod furnishing;
pub(crate) mod hallway;
mod partition;
pub use bevy_zeroverse_capture::PartitionAccess;
pub(crate) use partition::frontage::Profile as PartitionCut;
pub(crate) use partition::overlight::install_overlights;
pub use partition::overlight::{DoorOverlight, OverlightDivision};
mod public_suite;
pub mod region;
pub mod relationships;
pub mod room_signs;
mod side_rooms;
pub mod topology;
pub(crate) mod workplace;
use super::layout::{stream, IndoorLayout, IndoorManifest};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub(crate) const LOCAL_ACTIVITY_VERSION: u32 = 430;
/// Supply places belong to actual seats. Study fixations require that association.
pub(crate) const STUDY_PLACES_VERSION: u32 = 497;
/// Staff kitchens and low-table groups are fitted to the local activity.
pub(crate) const SOCIAL_SPACE_VERSION: u32 = 558;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    #[serde(default)]
    pub composition: Option<activity::ActivityMix>,
    #[serde(default)]
    pub furnishing: Option<furnishing::FurnishingField>,
    pub min: Vec2,
    pub max: Vec2,
    pub activity: IndoorLayout,
    pub orientation: f32,
    pub aisle: f32,
    pub desk_width: f32,
    pub desk_depth: f32,
    pub seat_pitch: f32,
    pub occupancy: f32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Partition {
    /// Construction of the opening, independent of the current state of a door leaf.
    #[serde(default, skip_serializing_if = "PartitionAccess::is_doorway")]
    pub access: PartitionAccess,
    /// Axis normal to the wall: 0 = X, 1 = Z.
    pub axis: usize,
    pub coordinate: f32,
    pub start: f32,
    pub end: f32,
    pub door_center: f32,
    pub door_width: f32,
    pub door_height: f32,
    /// Elliptic arch rise; zero retains a rectangular portal.
    #[serde(default)]
    pub arch_rise: f32,
    #[serde(default)]
    pub door: Option<super::architecture::doors::DoorProgram>,
    pub thickness: f32,
    pub sill: f32,
    pub glazing_fraction: f32,
    #[serde(default = "default_mullion_pitch")]
    pub mullion_pitch: f32,
    #[serde(default)]
    pub transom_fraction: Option<f32>,
    /// Fixed borrowed-light glazing above this particular door head, in room metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub door_overlight: Option<DoorOverlight>,
}
fn default_mullion_pitch() -> f32 {
    1.35
}
impl Partition {
    pub(crate) fn glazing_height(&self, height: f32) -> f32 {
        (height - self.sill - 0.16) * self.glazing_fraction
    }
    pub fn opening_height(&self, along: f32) -> f32 {
        if !self.has_portal() {
            return 0.;
        }
        let x = ((along - self.door_center) / (self.door_width * 0.5)).clamp(-1., 1.);
        self.door_height - self.arch_rise + self.arch_rise * (1. - x * x).max(0.).sqrt()
    }
    pub fn portal_obstacles(&self, height: f32) -> Vec<(Vec3, Vec3)> {
        if !self.has_portal() {
            return Vec::new();
        }
        let n = if self.arch_rise > 0. { 32 } else { 1 };
        (0..n)
            .map(|i| {
                let lo = self.door_center - self.door_width * 0.5
                    + self.door_width * i as f32 / n as f32;
                let hi = lo + self.door_width / n as f32;
                let floor = self.opening_height(lo).min(self.opening_height(hi)) - 0.025;
                let a = self.position(lo, floor);
                let b = self.position(hi, height);
                let pad =
                    if self.axis == 0 { Vec3::X } else { Vec3::Z } * (self.thickness * 0.5 + 0.02);
                (a - pad, b + pad)
            })
            .collect()
    }
    pub fn position(&self, along: f32, height: f32) -> Vec3 {
        if self.axis == 0 {
            Vec3::new(self.coordinate, height, along)
        } else {
            Vec3::new(along, height, self.coordinate)
        }
    }
    fn size(&self, length: f32, height: f32, depth: f32) -> Vec3 {
        if self.axis == 0 {
            Vec3::new(depth, height, length)
        } else {
            Vec3::new(length, height, depth)
        }
    }
    /// Wall runs beside the opening. A solid partition has one full run and an empty second run.
    pub fn spans(&self) -> [(f32, f32); 2] {
        if !self.has_portal() {
            return [(self.start, self.end), (self.end, self.end)];
        }
        [
            (self.start, self.door_center - self.door_width * 0.5),
            (self.door_center + self.door_width * 0.5, self.end),
        ]
    }
    pub fn approach(&self) -> (Vec3, Vec3) {
        let p = self.position(self.door_center, 0.0);
        if !self.has_portal() {
            return (p, p);
        }
        // The approach is the passage, not the full track width. Leaf/handle
        // collision boxes separately reserve the realized moving-front volume.
        let half = self.size(self.door_width + 0.30, 0., 2.0) * 0.5;
        (p - half, p + half)
    }
    pub fn obstacles(&self, height: f32) -> Vec<(Vec3, Vec3)> {
        self.spans()
            .into_iter()
            .filter(|(lo, hi)| hi > lo)
            .map(|(lo, hi)| self.span_obstacle(lo, hi, height))
            .collect()
    }
    pub(crate) fn span_obstacle(&self, lo: f32, hi: f32, height: f32) -> (Vec3, Vec3) {
        let p = self.position((lo + hi) * 0.5, height * 0.5);
        let half = self.size(hi - lo, height, self.thickness + 0.045) * 0.5;
        (p - half, p + half)
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndoorProgram {
    /// Numbered suite entrances, in room-local metres. Their order is the print atlas order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub room_signs: Vec<room_signs::RoomSign>,
    /// A flush floor replacement in one enclosed zone, with a metric UV origin and heading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_refit: Option<super::materials::flooring::refit::FloorRefit>,
    /// Zones where the original carpet gives way to a durable workshop slab finish.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workshop_floor_zones: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volleyball: Option<court::VolleyballCourt>,
    /// Absent on older gym manifests, which retain their volleyball floor paint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gym_use: Option<court::GymUse>,
    /// Floor paint belonging to installed practice baskets, in world metres.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_throw_marks: Vec<court::FreeThrowMark>,
    /// An executive meeting reserves its central table and perimeter seating before subdivision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executive_boardroom: Option<boardroom::BoardroomPlan>,
    /// Reconstruction room selected after furnishing. Missing in older archives,
    /// which retain their original largest-floor-area selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_zone: Option<usize>,
    #[serde(default)]
    pub domain: Option<super::domain::SceneDomain>,
    pub zones: Vec<Zone>,
    pub partitions: Vec<Partition>,
    /// Clear floor reserved across unpartitioned workplace boundaries, in local X/Z metres.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_aisles: Vec<Rect>,
    pub light_spacing: Vec2,
    pub light_phase: Vec2,
    pub light_drop: f32,
    pub fixture_size: Vec2,
    pub materials: Vec<super::materials::program::MaterialRecipe>,
    #[serde(default)]
    pub finishes: Option<super::architecture::details::FinishParameters>,
}
impl IndoorProgram {
    pub(crate) fn containing_zone(&self, p: Vec2) -> Option<usize> {
        self.zones
            .iter()
            .position(|z| p.cmpge(z.min).all() && p.cmple(z.max).all())
    }

    pub fn sample(seed: u64, size: Vec3, activity: IndoorLayout, density: f32) -> Self {
        let boardroom = boardroom::BoardroomPlan::sample(seed, activity)
            .and_then(|p| p.fit_existing_floor(size));
        let mut program = Self::sample_for_floor(seed, size, activity, density, boardroom);
        let h = size.xz() * 0.5;
        let outline = [-h, Vec2::new(h.x, -h.y), h, Vec2::new(-h.x, h.y)];
        program.fit_public_side_room(seed, activity, size, &outline, None);
        if program.zones.len() > 1 && IndoorLayout::OFFICE_PROFILES.contains(&activity) {
            program.arrange_workplace(seed, activity, size, &outline, None);
            program.open_workplace_fronts(seed, activity, &outline);
        }
        program.fit_second_door(seed, |_, _| size.y);
        program
    }

    pub(crate) fn sample_for_floor(
        seed: u64,
        size: Vec3,
        activity: IndoorLayout,
        density: f32,
        boardroom: Option<boardroom::BoardroomPlan>,
    ) -> Self {
        let mut rng = stream(seed, 70);
        let domain = super::domain::SceneDomain::sample(seed);
        let half = Vec2::new(size.x, size.z) * 0.5;
        let mut leaves = vec![(-half, half)];
        let mut partitions: Vec<Partition> = Vec::new();
        // Conference programs include boardrooms as well as small meeting rooms.
        // Preserve continuous subdivision, without always cutting the long span
        // into office-sized leaves before a large table can be proposed.
        let target_area = if activity == IndoorLayout::Conference {
            rng.random_range(35.0_f32.ln()..240.0_f32.ln()).exp()
        } else {
            rng.random_range(14.0_f32.ln()..140.0_f32.ln()).exp()
        };
        // Where a loft could fit, reserve a usable stair-and-deck bay. The
        // remaining floor can still hold an office, meeting or service room.
        let loft_bay = |extent: Vec2| extent.max_element() >= 9.25 && extent.min_element() >= 4.9;
        let reserve_bay = size.y > 5.8 && loft_bay(size.xz());
        let attempts = if boardroom.is_some() || activity.is_kitchen() || activity.is_public() {
            0
        } else {
            ((size.x * size.z / target_area).round() as usize).clamp(1, 12) - 1
        };
        for _ in 0..attempts {
            let index = leaves
                .iter()
                .enumerate()
                .max_by(|(_, (a, b)), (_, (c, d))| {
                    ((b.x - a.x) * (b.y - a.y)).total_cmp(&((d.x - c.x) * (d.y - c.y)))
                })
                .unwrap()
                .0;
            let (lo, hi) = leaves[index];
            let extent = hi - lo;
            let axis = if extent.x > extent.y * 1.25 {
                0
            } else if extent.y > extent.x * 1.25 {
                1
            } else {
                rng.random_range(0..2)
            };
            if extent[axis] < 6.6 {
                continue;
            }
            let coordinate = rng.random_range(lo[axis] + 3.25..hi[axis] - 3.25);
            let mut mid_hi = hi;
            mid_hi[axis] = coordinate;
            let mut mid_lo = lo;
            mid_lo[axis] = coordinate;
            if reserve_bay
                && !loft_bay(mid_hi - lo)
                && !loft_bay(hi - mid_lo)
                && !leaves
                    .iter()
                    .enumerate()
                    .any(|(i, &(a, b))| i != index && loft_bay(b - a))
            {
                continue;
            }
            let along = 1 - axis;
            // A later branch may not terminate inside an existing portal or its
            // approach. This preserves connectivity through recursive subdivision.
            if partitions.iter().any(|p| {
                p.axis != axis
                    && (coordinate - p.door_center).abs() < p.door_width * 0.5 + 0.65
                    && (p.coordinate - lo[along])
                        .abs()
                        .min((p.coordinate - hi[along]).abs())
                        < 0.02
            }) {
                continue;
            }
            let width = super::architecture::doors::partition_width(&mut rng);
            let door =
                rng.random_range(lo[along] + width * 0.5 + 0.30..hi[along] - width * 0.5 - 0.30);
            partitions.push(Partition {
                access: PartitionAccess::Doorway,
                axis,
                coordinate,
                start: lo[along],
                end: hi[along],
                door_center: door,
                door_width: width,
                door_height: super::architecture::doors::passage_height(&mut rng),
                arch_rise: 0.0,
                door: None,
                thickness: rng.random_range(0.10..0.18),
                sill: rng.random_range(0.10..1.35),
                glazing_fraction: if rng.random_bool(0.35) {
                    0.0
                } else {
                    rng.random_range(0.25..1.0)
                },
                mullion_pitch: rng.random_range(0.65..2.1),
                transom_fraction: rng.random_bool(0.45).then(|| rng.random_range(0.35..0.80)),
                door_overlight: None,
            });
            leaves[index] = (lo, mid_hi);
            leaves.push((mid_lo, hi));
        }
        let suite = (activity == IndoorLayout::PublicSuite)
            .then(|| public_suite::PublicSuite::sample(seed, size.xz()));
        if let Some(plan) = &suite {
            let mut left_max = half;
            let mut right_min = -half;
            left_max[plan.axis] = plan.division;
            right_min[plan.axis] = plan.division;
            leaves[0].1 = left_max;
            leaves.push((right_min, half));
        }
        let zones = leaves
            .into_iter()
            .enumerate()
            .map(|(i, (min, max))| {
                let activity = if let Some(plan) = &suite {
                    plan.activities[i]
                } else if i == 0 || rng.random_bool(0.68) {
                    activity
                } else {
                    IndoorLayout::OFFICE_PROFILES
                        [rng.random_range(0..IndoorLayout::OFFICE_PROFILES.len())]
                };
                Zone {
                    composition: Some(activity::ActivityMix::sample(seed, i, activity)),
                    furnishing: Some(furnishing::FurnishingField::sample(seed, i, activity)),
                    min,
                    max,
                    activity,
                    orientation: rng.random_range(0..4) as f32 * std::f32::consts::FRAC_PI_2
                        + rng.random_range(-1.0..1.0) * (0.18 + 0.62 * domain.disorder),
                    aisle: rng.random_range(0.78..1.9),
                    desk_width: rng.random_range(0.95..2.25),
                    desk_depth: rng.random_range(0.56..1.05),
                    seat_pitch: rng.random_range(0.78..1.45),
                    occupancy: (0.40 + density * 0.60) * rng.random_range(0.72..1.0),
                }
            })
            .collect();
        if let Some(wall) = suite.and_then(|plan| plan.partition) {
            partitions.push(wall);
        }
        let gym_use = (activity == IndoorLayout::Gymnasium).then(|| court::GymUse::sample(seed));
        let mut program = Self {
            room_signs: Vec::new(),
            floor_refit: None,
            workshop_floor_zones: Vec::new(),
            free_throw_marks: Vec::new(),
            gym_use,
            volleyball: gym_use.and_then(|gym_use| {
                let mut c = court::VolleyballCourt::fit(seed, size)?;
                c.net_deployed = gym_use == court::GymUse::Volleyball;
                Some(c)
            }),
            executive_boardroom: boardroom,
            primary_zone: None,
            zones,
            partitions,
            shared_aisles: Vec::new(),
            light_spacing: Vec2::new(rng.random_range(2.1..5.3), rng.random_range(2.1..5.3)),
            light_phase: Vec2::new(rng.random_range(-0.15..0.15), rng.random_range(-0.15..0.15)),
            light_drop: domain.ceiling_relief + rng.random_range(0.12..0.40),
            fixture_size: Vec2::new(rng.random_range(0.3..1.6), rng.random_range(0.10..0.65)),
            materials: super::materials::program::sample(seed),
            finishes: Some(
                super::architecture::details::FinishParameters::sample_for_room(seed, activity),
            ),
            domain: Some(domain),
        };
        if activity == IndoorLayout::Gymnasium {
            let mut lights = stream(seed, u64::from_le_bytes(*b"HighBays"));
            program.light_spacing =
                Vec2::new(lights.random_range(4.8..6.6), lights.random_range(4.8..6.6));
            program.fixture_size = Vec2::new(
                lights.random_range(0.85..1.65),
                lights.random_range(0.30..0.59),
            );
            program.light_drop = lights.random_range(0.20..0.62);
        }
        if activity == IndoorLayout::Hallway {
            hallway::Section::sample(seed).subdivide(seed, size, &mut program);
        }
        program
    }
    pub(super) fn zone_containing(&self, lo: Vec2, hi: Vec2) -> Option<&Zone> {
        self.zones
            .iter()
            .find(|z| lo.cmpge(z.min).all() && hi.cmple(z.max).all())
    }

    pub fn portal_clear(&self, lo: Vec3, hi: Vec3) -> bool {
        if lo.y < 2.10
            && hi.y > 0.035
            && self
                .shared_aisles
                .iter()
                .any(|r| lo.xz().cmplt(r.max).all() && hi.xz().cmpgt(r.min).all())
        {
            return false;
        }
        !self.partitions.iter().filter(|p| p.has_portal()).any(|p| {
            let (a, b) = p.approach();
            lo.x < b.x && hi.x > a.x && lo.z < b.z && hi.z > a.z
        })
    }
}

pub fn primary_zone(scene: &IndoorManifest) -> Option<(Vec3, Vec2)> {
    let program = scene.program.as_ref()?;
    let zone = if scene.layout == IndoorLayout::Hallway {
        program.primary_zone.and_then(|i| program.zones.get(i))
    } else {
        program.zones.iter().max_by(|a, b| {
            let x = a.max - a.min;
            let y = b.max - b.min;
            (x.x * x.y).total_cmp(&(y.x * y.y))
        })
    };
    zone.map(|z| {
        let c = (z.min + z.max) * 0.5;
        (Vec3::new(c.x, 0.0, c.y), z.max - z.min)
    })
}

impl IndoorProgram {
    pub fn validate(&self, scene: &IndoorManifest) -> Result<(), String> {
        if !self.room_signs.is_empty() {
            room_signs::validate(self, scene)?;
        }
        if !self.free_throw_marks.is_empty() {
            court::FreeThrowMark::validate_set(scene, &self.free_throw_marks)?;
        }
        if scene.layout == IndoorLayout::Gymnasium {
            let planned_use = (scene.generator_version >= court::GYM_USE_VERSION)
                .then(|| court::GymUse::sample(scene.seed));
            let has_goal = || {
                scene
                    .objects
                    .iter()
                    .any(|o| !o.neighbor && o.kind == super::layout::ObjectKind::BasketballGoal)
            };
            let realized_use = match planned_use {
                Some(court::GymUse::BasketballPractice) if !has_goal() => {
                    Some(court::GymUse::Multipurpose)
                }
                other => other,
            };
            let expected = court::VolleyballCourt::fit(scene.seed, scene.room_size).map(|mut c| {
                if let Some(gym_use) = realized_use {
                    c.net_deployed = gym_use == court::GymUse::Volleyball;
                } else if scene.generator_version < 349 {
                    c.net_deployed = true;
                }
                c
            });
            if self.volleyball.is_none()
                || self.volleyball != expected
                || self.gym_use != realized_use
                || self.zones.len() != 1
                || !self.partitions.is_empty()
            {
                return Err("invalid gymnasium court dimensions or spatial program".into());
            }
        } else if self.volleyball.is_some() || self.gym_use.is_some() {
            return Err("volleyball court outside a gymnasium".into());
        }
        if self.executive_boardroom.is_some_and(|p| {
            scene.layout != IndoorLayout::Conference
                || self.zones.len() != 1
                || !self.partitions.is_empty()
                || !p.span().abs_diff_eq(scene.room_size.xz(), 0.001)
                || !(0.7..=1.5).contains(&p.seat_pitch_m)
                || p.table_size_m.min_element() <= 0.
                || p.facade_allowance().min_element() <= 0.
                || p.entry_extra_m < 0.
        }) {
            return Err("invalid executive boardroom dimensions or circulation plan".into());
        }
        if let Some(trim) = self.finishes.as_ref().and_then(|f| f.trim.as_ref()) {
            trim.validate()?;
        }
        if let Some(glazing) = self
            .finishes
            .as_ref()
            .and_then(|f| f.interior_glazing.as_ref())
        {
            glazing.validate()?;
        }
        if self.floor_refit.is_some_and(|f| !f.valid(self)) {
            return Err("invalid interior floor installation".into());
        }
        if self
            .workshop_floor_zones
            .iter()
            .any(|&z| z >= self.zones.len() || self.floor_refit.is_some_and(|f| f.zone == z))
            || !self.workshop_floor_zones.windows(2).all(|p| p[0] < p[1])
        {
            return Err("invalid workshop floor installation".into());
        }
        if let Some(niche) = self.finishes.as_ref().and_then(|f| f.niche.as_ref()) {
            niche.validate()?;
        }
        if let Some(domain) = &self.domain {
            domain.validate()?;
        }
        if self
            .primary_zone
            .is_some_and(|index| index >= self.zones.len())
            || self.zones.is_empty()
            || self.zones.len() > 16
            || if scene.layout == IndoorLayout::Hallway {
                !hallway::connected(self)
            } else if scene.envelope.is_some()
                || (scene.generator_version >= workplace::INTRODUCED
                    && IndoorLayout::OFFICE_PROFILES.contains(&scene.layout))
                || (scene.layout == IndoorLayout::PublicSuite && self.zones.len() == 2)
            {
                self.partitions.len() >= self.zones.len() && !self.two_door_divider()
            } else {
                self.partitions.len() + 1 != self.zones.len()
            }
        {
            return Err("invalid spatial program topology".into());
        }
        let half = Vec2::new(scene.room_size.x, scene.room_size.z) * 0.5;
        let mut area = 0.0;
        for (i, zone) in self.zones.iter().enumerate() {
            if let Some(mix) = &zone.composition {
                mix.validate()?;
            }
            if let Some(field) = &zone.furnishing {
                field.validate()?;
            }
            let size = zone.max - zone.min;
            if !zone.min.is_finite()
                || !zone.max.is_finite()
                || size.min_element() < 3.0
                || zone.min.cmplt(-half - Vec2::splat(0.001)).any()
                || zone.max.cmpgt(half + Vec2::splat(0.001)).any()
                || !zone.orientation.is_finite()
                || !(0.0..=1.0).contains(&zone.occupancy)
            {
                return Err("invalid spatial program zone".into());
            }
            area += size.x * size.y;
            for other in &self.zones[i + 1..] {
                let overlap = zone.max.min(other.max) - zone.min.max(other.min);
                if overlap.min_element() > 0.001 {
                    return Err("spatial program zones overlap".into());
                }
            }
        }
        if (area - scene.room_size.x * scene.room_size.z).abs() > 0.01 {
            return Err("spatial program does not cover envelope".into());
        }
        for p in &self.partitions {
            if p.axis > 1
                || !(0.55..=2.4).contains(&p.mullion_pitch)
                || p.transom_fraction
                    .is_some_and(|f| !(0.2..=0.85).contains(&f))
                || ![
                    p.coordinate,
                    p.start,
                    p.end,
                    p.door_center,
                    p.door_width,
                    p.door_height,
                    p.arch_rise,
                    p.thickness,
                    p.sill,
                    p.glazing_fraction,
                ]
                .into_iter()
                .all(f32::is_finite)
                || p.start >= p.end
                || !p.valid_access(scene)
                || !(0.0..=1.0).contains(&p.glazing_fraction)
            {
                return Err("invalid partition or portal".into());
            }
        }
        if self.floor_refit.is_some()
            || self.two_door_divider()
            || self.has_public_side_room()
            || !self.shared_aisles.is_empty()
            || (scene.generator_version >= workplace::INTRODUCED
                && IndoorLayout::OFFICE_PROFILES.contains(&scene.layout)
                && (self.partitions.len() + 1 < self.zones.len()
                    || self.partitions.iter().any(|p| !p.has_portal())))
        {
            let topology = scene.topology_for(self);
            if self.floor_refit.is_some_and(|f| {
                !f.enclosed(&topology)
                    || scene
                        .envelope
                        .as_ref()
                        .is_none_or(|e| e.courtyard.is_some() || !e.floor_patches.is_empty())
            }) {
                return Err("interior floor installation requires an enclosed, level bay".into());
            }
            if self.two_door_divider() && topology.portals.len() != 2 {
                return Err("paired entrances must both connect the two rooms".into());
            }
            if !topology.connected() {
                return Err("workplace has an isolated floor region".into());
            }
            for aisle in &self.shared_aisles {
                if !topology.contains_aisle(*aisle)
                    || aisle.min.cmplt(-half).any()
                    || aisle.max.cmpgt(half).any()
                    || scene.envelope.as_ref().is_some_and(|e| {
                        !super::envelope::polygon::box_inside(
                            &e.footprint,
                            aisle.min,
                            aisle.max,
                            0.,
                        )
                    })
                {
                    return Err("shared aisle lies outside its open floor connection".into());
                }
            }
        }
        if self.materials.len() != super::materials::program::SURFACES.len()
            || !self.light_spacing.is_finite()
            || self.light_spacing.min_element() < 1.0
            || !self.fixture_size.is_finite()
            || self.fixture_size.min_element() < 0.08
            || !self.light_drop.is_finite()
        {
            return Err("invalid material or lighting program".into());
        }
        for (i, r) in self.materials.iter().enumerate() {
            r.validate()?;
            if r.surface as usize != i {
                return Err("material roles are not in canonical order".into());
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn program_replays_covers_space_and_has_clear_portals() {
        let mut signatures = std::collections::HashSet::new();
        let mut max_zones = 0;
        for seed in 0..512 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 0, 0.0)
                    .unwrap();
            let p = scene.program.as_ref().unwrap();
            p.validate(&scene).unwrap();
            max_zones = max_zones.max(p.zones.len());
            signatures
                .insert(serde_json::to_string(&(p.zones.clone(), p.partitions.clone())).unwrap());
            for portal in p
                .partitions
                .iter()
                .filter(|p| p.has_portal() && p.door.is_none())
            {
                let midpoint = portal.position(portal.door_center, 1.0);
                for (lo, hi) in super::super::floorplan::obstacles(&scene) {
                    assert!(
                        !(midpoint.cmpgt(lo).all() && midpoint.cmplt(hi).all()),
                        "portal blocked seed={seed}"
                    );
                }
            }
        }
        assert_eq!(signatures.len(), 512);
        assert!(max_zones >= 4);
    }
}
