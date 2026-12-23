//! Compose sized furniture groups into the leaves of the spatial program.
use super::*;
pub(super) mod access;
mod atelier;
mod belongings;
mod breakroom;
#[cfg(test)]
mod diversity_tests;
pub(super) mod library;
mod lounge;
mod primary;
mod reception;
mod recovery;
#[cfg(test)]
mod tests;
mod workshop;

use super::super::program::SOCIAL_SPACE_VERSION;

/// Position on a rectangular activity-zone edge and heading of its inward normal.
/// Shelf openings and cabinet handles are on local +Z.
pub(super) fn zone_edge(
    min: Vec2,
    max: Vec2,
    side: usize,
    along: f32,
    setback: f32,
) -> (Vec2, f32) {
    let p = min + (max - min) * along;
    match side {
        0 => (Vec2::new(min.x + setback, p.y), std::f32::consts::FRAC_PI_2),
        1 => (
            Vec2::new(max.x - setback, p.y),
            -std::f32::consts::FRAC_PI_2,
        ),
        2 => (Vec2::new(p.x, min.y + setback), 0.),
        _ => (Vec2::new(p.x, max.y - setback), std::f32::consts::PI),
    }
}
impl IndoorManifest {
    pub(super) fn furnish_program(&mut self, rng: &mut ChaCha8Rng) {
        let zones = self.program.as_ref().unwrap().zones.clone();
        if self.layout == IndoorLayout::Library && self.generator_version >= library::INTRODUCED {
            self.furnish_library_stacks(&zones);
        }
        if self.layout == IndoorLayout::Reception && self.generator_version >= reception::INTRODUCED
        {
            self.furnish_reception();
        }
        if self.layout == IndoorLayout::Studio && self.generator_version >= atelier::INTRODUCED {
            self.furnish_artist_studio();
        }
        let workshop_zone = if self.layout == IndoorLayout::Workshop
            && self.generator_version >= super::super::objects::public::workbench::VERSION
        {
            self.furnish_workshop(&zones)
        } else {
            None
        };
        let boardroom = self.program.as_ref().unwrap().executive_boardroom;
        if boardroom.is_none() && self.generator_version >= SOCIAL_SPACE_VERSION {
            self.fit_staff_pantry(&zones);
        }
        // On split levels, total floor area overestimates the number of
        // independent workstations that fit on contiguous usable floor.
        // Leave the rest of the budget for a shared table and side pieces
        // after a run of misses. Keep the usual search if no group fits.
        let split_meeting = self.generator_version >= 505
            && self.layout == IndoorLayout::Conference
            && boardroom.is_none()
            && zones.len() == 1
            && self
                .envelope
                .as_ref()
                .is_some_and(|e| e.step_installation.is_some());
        let mut dimension_rng = stream(self.seed, 0x5245_5041_4952_5349);
        for (zone_index, zone) in zones.into_iter().enumerate() {
            // Placement refinements must not consume the activity/composition
            // stream and accidentally change the next zone's function.
            // Dedicated namespace: 5810/5811 belong to wall composition.
            let mut transform_rng = stream(self.seed, 0x5a4f_4e45_504f_5345 + zone_index as u64);
            let extent = zone.max - zone.min;
            if zone.activity.is_kitchen() {
                self.furnish_kitchen(&zone, zone_index);
                self.furnish_kitchen_dining(&zone, rng);
                continue;
            }
            let activity = zone
                .composition
                .as_ref()
                .map_or(zone.activity, |mix| mix.choose(rng));
            let field = zone.furnishing.as_ref();
            let center =
                (zone.min + zone.max) * 0.5 + field.map_or(Vec2::ZERO, |f| f.offset * extent);
            let tf = Transform::from_xyz(center.x, 0.0, center.y)
                .with_rotation(Quat::from_rotation_y(zone.orientation));
            // Shrink the local envelope for the continuously sampled rotation,
            // rather than placing axis-aligned layouts through partition walls.
            let (s, c) = zone.orientation.sin_cos();
            let quarter = c.abs() < s.abs();
            let usable = (extent - Vec2::splat(0.85)) / (s.abs() + c.abs());
            let (w, d) = if quarter {
                (usable.y, usable.x)
            } else {
                (usable.x, usable.y)
            };
            let point = |x, y, z| tf.transform_point(Vec3::new(x, y, z));
            let local_shop = self.generator_version >= 432
                && workshop_zone != Some(zone_index)
                && zone.activity == IndoorLayout::Workshop
                && (self.layout != IndoorLayout::Workshop
                    || self.activity_room_bounds() != (zone.min, zone.max))
                && {
                    let mut shop = stream(
                        self.seed,
                        u64::from_le_bytes(*b"MakerBay") ^ zone_index as u64,
                    );
                    shop.random_bool(0.48)
                        && self.fit_workbenches(&zone, zone.min, zone.max, &mut shop, 2)
                };
            let furnished = if workshop_zone == Some(zone_index) || local_shop {
                self.shop_storage(&zone);
                true
            } else if let Some(plan) = boardroom {
                self.furnish_boardroom(plan);
                true
            } else if self.generator_version >= SOCIAL_SPACE_VERSION
                && zone.activity == IndoorLayout::Breakroom
                && self.lunch_seating(&zone, zone_index, activity, center)
            {
                true
            } else if activity == IndoorLayout::Lounge && w > 2.7 && d > 3.0 {
                self.furnish_lounge(tf, Vec2::new(w, d), zone_index, zone.activity);
                true
            } else if activity == IndoorLayout::Conference && w > 3.0 && d > 3.0 {
                self.meeting_group(&zone, zone_index, center);
                true
            } else {
                false
            };
            if !furnished {
                let pitch_x = zone.desk_width + zone.aisle * rng.random_range(0.65..1.0);
                let pitch_z = zone.desk_depth + 1.25 + zone.aisle * 0.5;
                let cols = ((w + zone.aisle * 0.5) / pitch_x).floor().max(1.0) as usize;
                let rows = ((d + zone.aisle * 0.5) / pitch_z).floor().max(1.0) as usize;
                let teaching = activity == IndoorLayout::Training;
                let rows = field.map_or(rows, |f| {
                    f.desk_rows(rows, d, pitch_z, zone.desk_depth, teaching)
                });
                let stagger = rng.random_range(-0.15..0.15);
                let opposing = rng.random_bool(0.5);
                for row in 0..rows {
                    for col in 0..cols {
                        let station = field.map_or_else(
                            || super::super::program::furnishing::DeskStation {
                                center: Vec2::new(
                                    (col as f32 - (cols - 1) as f32 * 0.5) * pitch_x
                                        + (row as f32 % 2.0 - 0.5) * stagger,
                                    (row as f32 - (rows - 1) as f32 * 0.5) * pitch_z - 0.45,
                                ),
                                turn: 0.,
                                occupancy: 1.,
                                opposite: None,
                                paired: false,
                            },
                            |f| {
                                f.desk_station(
                                    [col, row],
                                    [cols, rows],
                                    Vec2::new(pitch_x, pitch_z),
                                    zone.desk_depth,
                                    teaching,
                                )
                            },
                        );
                        if row + col > 0
                            && !rng
                                .random_bool((zone.occupancy * station.occupancy).min(1.0) as f64)
                        {
                            continue;
                        }
                        let jitter = field.map_or(0.0, |f| f.jitter)
                            * if station.paired { 0.18 } else { 1. };
                        let x = station.center.x + rng.random_range(-1.0..1.0) * jitter;
                        let z = station.center.y + rng.random_range(-1.0..1.0) * jitter;
                        let opposing = field.map_or(opposing && col % 2 == 1, |f| {
                            rng.random_bool(f.opposing_probability as f64)
                        });
                        let turn = station.turn
                            + if station.opposite.unwrap_or(opposing) {
                                std::f32::consts::PI
                            } else {
                                0.0
                            };
                        let depth = zone.desk_depth * rng.random_range(0.94..1.02);
                        self.workstation(
                            ObjectKind::Desk,
                            point(x, 0.0, z),
                            Vec3::new(
                                zone.desk_width * transform_rng.random_range(0.93..1.05),
                                rng.random_range(0.71..0.79),
                                depth,
                            ),
                            zone.orientation + turn,
                            rng,
                        );
                    }
                }
            }
            if boardroom.is_none() && workshop_zone != Some(zone_index) {
                self.fill_functional_zone(&zone, zone_index, rng, split_meeting);
            }
            // A mixed-use meeting room may first try independent desks.
            // Give a small group priority over perimeter storage when
            // none of those work surfaces fitted.
            if self.generator_version >= 505
                && boardroom.is_none()
                && self.layout == IndoorLayout::Conference
                && zone.activity == IndoorLayout::Conference
                && activity != IndoorLayout::Conference
                && self.primary_activity_surface_missing()
            {
                self.assembly_diagnostics.proposed_meetings += 1;
                if !self.meeting_bay(&zone, zone_index, 0) {
                    self.assembly_diagnostics.rejected_meetings += 1;
                }
            }
            // Sample perimeter service objects by free space, not fixed global
            // corners. Plants, storage and bins compete for valid placements.
            let service_count = ((extent.x + extent.y)
                * rng.random_range(0.16..0.36)
                * self.domain().map_or(1.0, |d| d.service_density))
                as usize;
            for _ in 0..service_count {
                let side = rng.random_range(0..4);
                let t = rng.random_range(0.14..0.86);
                let setback = transform_rng.random_range(0.48..0.92);
                let (edge, inward) = zone_edge(zone.min, zone.max, side, t, setback);
                let service = if rng.random_bool(
                    zone.composition
                        .as_ref()
                        .map_or(0.16, |mix| mix.storage_bias) as f64,
                ) {
                    3
                } else {
                    rng.random_range(0..8)
                };
                let (kind, size) = match service {
                    0 | 1 => (
                        ObjectKind::Plant,
                        Vec3::new(
                            rng.random_range(0.55..0.9),
                            rng.random_range(0.65..1.85),
                            rng.random_range(0.55..0.9),
                        ),
                    ),
                    2 => (
                        ObjectKind::Cabinet,
                        Vec3::new(
                            rng.random_range(0.75..1.55),
                            rng.random_range(0.72..1.3),
                            transform_rng.random_range(0.34..0.52),
                        ),
                    ),
                    3 => (
                        ObjectKind::Bookcase,
                        Vec3::new(
                            rng.random_range(0.70..1.4),
                            rng.random_range(1.35..1.95),
                            transform_rng.random_range(0.26..0.42),
                        ),
                    ),
                    4 => (
                        ObjectKind::CoatRack,
                        super::super::objects::utilities::racks::dimensions(&mut transform_rng),
                    ),
                    5 => (
                        ObjectKind::Bag,
                        super::super::items::sizing::loose(ObjectKind::Bag, &mut transform_rng)
                            .unwrap(),
                    ),
                    6 => (
                        ObjectKind::StorageBox,
                        super::super::items::sizing::loose(
                            ObjectKind::StorageBox,
                            &mut transform_rng,
                        )
                        .unwrap()
                            * transform_rng.random_range(1.15..1.65),
                    ),
                    _ => (
                        ObjectKind::TrashCan,
                        super::super::objects::containers::bins::dimensions(&mut transform_rng),
                    ),
                };
                let yaw = if matches!(
                    kind,
                    ObjectKind::CoatRack | ObjectKind::StorageBox | ObjectKind::TrashCan
                ) && transform_rng.random_bool(0.40)
                {
                    transform_rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)
                } else {
                    // Preserve the established orientations of loose items. Only units
                    // with a front opening need a prescribed approach from the zone.
                    let base = if side < 2
                        && !matches!(kind, ObjectKind::Bookcase | ObjectKind::Cabinet)
                    {
                        -inward
                    } else {
                        inward
                    };
                    base + transform_rng.random_range(-0.20..0.20)
                };
                let position = Vec3::new(edge.x, 0., edge.y);
                if kind == ObjectKind::Bag
                    && self.generator_version >= super::super::objects::bags::OPEN_TOTE_VERSION
                {
                    self.place_floor_bag(&zone, size, position, yaw, rng);
                } else {
                    self.add(kind, position, size, yaw, rng);
                }
            }
        }
        // A usable upper floor gets its own work area; base-floor proposals do
        // not get lifted onto the deck merely because their footprints overlap.
        if let Some(m) = self.envelope.as_ref().and_then(|e| e.mezzanine.clone()) {
            for _ in 0..48 {
                let count = self
                    .objects
                    .iter()
                    .filter(|o| {
                        !o.neighbor && o.solid && (o.position.y - m.deck.height).abs() < 0.01
                    })
                    .count();
                if count >= 4 {
                    break;
                }
                let center = (m.deck.min + m.deck.max) * 0.5;
                let extent = m.deck.max - m.deck.min;
                let p = center
                    + extent
                        * Vec2::new(rng.random_range(-0.25..0.25), rng.random_range(-0.25..0.25));
                self.workstation(
                    ObjectKind::Desk,
                    Vec3::new(p.x, m.deck.height, p.y),
                    Vec3::new(
                        dimension_rng.random_range(0.96..1.30),
                        dimension_rng.random_range(0.71..0.79),
                        dimension_rng.random_range(0.55..0.72),
                    ),
                    rng.random_range(0..4) as f32 * std::f32::consts::FRAC_PI_2
                        + dimension_rng.random_range(-0.24..0.24),
                    rng,
                );
            }
        }
        // Constraint rejection can remove a complete group near a portal. Repair
        // underfilled rooms with supported workstations before adding service pieces.
        let repair_attempts = if split_meeting && !self.primary_activity_surface_missing() {
            48
        } else {
            384
        };
        for _ in 0..repair_attempts {
            if self
                .objects
                .iter()
                .filter(|o| o.solid && !o.neighbor)
                .count()
                >= self.minimum_main_objects()
                && self.objects.iter().any(|o| {
                    !o.neighbor
                        && (matches!(o.kind, ObjectKind::Desk | ObjectKind::Table)
                            || self.layout == IndoorLayout::Reception
                                && o.kind == ObjectKind::ReceptionDesk
                            || self.layout == IndoorLayout::Workshop
                                && o.kind == ObjectKind::Workbench
                            || self.layout == IndoorLayout::Studio
                                && o.kind == ObjectKind::ArtistEasel
                            || self.layout.is_kitchen() && o.kind == ObjectKind::KitchenCounter
                            || self.layout.prefers_soft_seating()
                                && o.kind == ObjectKind::CoffeeTable)
                })
            {
                break;
            }
            let x = rng.random_range(-0.40..0.40) * self.room_size.x;
            let z = rng.random_range(-0.40..0.40) * self.room_size.z;
            let yaw = rng.random_range(0..4) as f32 * std::f32::consts::FRAC_PI_2
                + rng.random_range(-0.12..0.12);
            self.workstation(
                if self.layout == IndoorLayout::Conference || self.layout.is_kitchen() {
                    ObjectKind::Table
                } else if self.layout.prefers_soft_seating() {
                    ObjectKind::CoffeeTable
                } else {
                    ObjectKind::Desk
                },
                Vec3::new(x, 0.0, z),
                Vec3::new(
                    dimension_rng.random_range(1.0..1.34),
                    if self.layout.prefers_soft_seating() {
                        dimension_rng.random_range(0.34..0.48)
                    } else {
                        dimension_rng.random_range(0.71..0.79)
                    },
                    dimension_rng.random_range(0.56..0.74),
                ),
                yaw,
                rng,
            );
        }
        self.complete_lounge_groups();
    }

    /// A workstation is transactional: failed seating must not leave another
    /// unusable desk that consumes the space needed to repair the room.
    pub(super) fn workstation(
        &mut self,
        kind: ObjectKind,
        position: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        if kind == ObjectKind::CoffeeTable && self.generator_version >= SOCIAL_SPACE_VERSION {
            return self.conversation_group(position, size, yaw, rng);
        }
        self.assembly_diagnostics.proposed_workstations += 1;
        let before = self.objects.len();
        let office = kind == ObjectKind::Desk
            && matches!(
                self.layout,
                IndoorLayout::OpenOffice | IndoorLayout::Coworking
            )
            && size.x >= 0.90
            && size.z >= 0.50;
        // A separate stream keeps the floor plan's composition independent of its desk products.
        let cell = u64::from(position.x.to_bits()) << 32 | u64::from(position.z.to_bits());
        let mut installation = stream(self.seed ^ cell, 0x42454e4348444553);
        let raised = office && installation.random_bool(0.24);
        let bench = office
            && !raised
            && size.x >= 0.96
            && installation.random_bool(if self.layout == IndoorLayout::Coworking {
                0.54
            } else {
                0.32
            });
        let mut installed = size;
        if raised {
            installed.y = installation.random_range(0.94..1.19);
        } else if bench {
            installed.x = installed.x.max(installation.random_range(1.44..1.94));
            installed.z = installation.random_range(1.17..1.52);
        }
        let mut desk = self.add(kind, position, installed, yaw, rng);
        if desk.is_none() && bench {
            let compact = Vec3::new(installation.random_range(1.24..1.42), size.y, 1.17);
            desk = self
                .add(kind, position, compact, yaw, rng)
                .or_else(|| self.add(kind, position, size, yaw, rng));
        }
        let Some(desk) = desk else {
            self.assembly_diagnostics.rejected_surfaces += 1;
            return false;
        };
        let depth = self.objects[desk].size.z;
        let rotation = Quat::from_rotation_y(yaw);
        if let Some(gap) = self.fit_front_chair(desk, position, rng) {
            let mut seats = Vec::new();
            let mut capacity = 1;
            if raised {
                // The temporary chair proved that an operator can approach this desk.
                self.objects.pop();
            } else {
                seats.push(before + 1);
                if bench && depth >= 1.17 {
                    capacity = 2;
                    let offset = installation.random_range(-0.20..0.20);
                    for (side, setback) in [(offset, gap), (-offset, 0.39)] {
                        self.chair_in_family_at_surface(
                            position + rotation * Vec3::new(side, 0., -depth * 0.5 - setback),
                            yaw + std::f32::consts::PI,
                            None,
                            Some(desk),
                            rng,
                        );
                        if self.objects.len() == before + 3 {
                            seats.push(before + 2);
                            break;
                        }
                    }
                }
            }
            self.assembly_diagnostics
                .accepted
                .push(assemblies::FunctionalAssembly {
                    role: if raised {
                        assemblies::AssemblyRole::StandingWorkstation
                    } else {
                        assemblies::AssemblyRole::Workstation
                    },
                    surface: desk,
                    seats,
                    requested_capacity: capacity,
                    attempts: 1,
                });
            return true;
        }
        self.assembly_diagnostics.rejected_seating += 1;
        self.objects.truncate(before);
        false
    }

    /// Align one local chair to a run, stepping it back from the near edge
    /// if the first placement cannot accommodate the chair's footprint.
    fn fit_front_chair(
        &mut self,
        desk: usize,
        position: Vec3,
        rng: &mut ChaCha8Rng,
    ) -> Option<f32> {
        let before = self.objects.len();
        let table = &self.objects[desk];
        let depth = table.size.z;
        let yaw = table.yaw;
        let rotation = Quat::from_rotation_y(yaw);
        let sideways = rng.random_range(-0.10..0.10);
        let mut spacing = stream(table.seed, 0x5345_4154_4741_5053);
        let initial_gap = spacing.random_range(0.48..0.62);
        let step = spacing.random_range(0.11..0.17);
        for gap in [initial_gap, initial_gap + step, initial_gap + step * 2.] {
            self.chair_in_family_at_surface(
                position + rotation * Vec3::new(sideways, 0., depth * 0.5 + gap),
                yaw,
                None,
                Some(desk),
                rng,
            );
            if self.objects.len() > before {
                return Some(gap);
            }
        }
        None
    }

    fn fill_functional_zone(
        &mut self,
        zone: &super::super::program::Zone,
        zone_index: usize,
        rng: &mut ChaCha8Rng,
        split_meeting: bool,
    ) {
        let mut dimension_rng = stream(self.seed, 0x4649_4c4c_5349_5a45 + zone_index as u64);
        let extent = zone.max - zone.min;
        let area = extent.x * extent.y;
        let area_per_seat = if zone.activity == IndoorLayout::Lounge {
            14.0
        } else {
            9.0
        };
        let target = (area * (0.30 + 0.70 * self.density) / area_per_seat)
            .ceil()
            .clamp(1.0, 32.0) as usize;
        let mut misses = 0;
        // Fill proposals only append objects. Failed seating transactions roll
        // back their own tails, so count each accepted chair or sofa just once.
        let capacity = |objects: &[IndoorObject]| -> usize {
            objects
                .iter()
                .filter(|o| {
                    !o.neighbor
                        && o.position.x > zone.min.x
                        && o.position.x < zone.max.x
                        && o.position.z > zone.min.y
                        && o.position.z < zone.max.y
                })
                .map(|o| match o.kind {
                    ObjectKind::Chair => 1,
                    ObjectKind::Sofa => (o.size.x / 0.65).floor() as usize,
                    _ => 0,
                })
                .sum()
        };
        let mut seats = capacity(&self.objects);
        let break_area = self.generator_version >= SOCIAL_SPACE_VERSION
            && zone.activity == IndoorLayout::Breakroom;
        let mut meals = break_area.then(|| {
            let mut r = stream(
                self.seed,
                u64::from_le_bytes(*b"MealFill") ^ zone_index as u64,
            );
            (r.random_range(0.62..0.96), r)
        });
        for _ in 0..128 {
            if seats >= target || (split_meeting && misses == 32) {
                break;
            }
            let p = Vec3::new(
                rng.random_range(zone.min.x + 0.7..zone.max.x - 0.7),
                0.0,
                rng.random_range(zone.min.y + 0.7..zone.max.y - 0.7),
            );
            let yaw = zone.orientation + rng.random_range(-0.65..0.65);
            let before = self.objects.len();
            let lounge = zone
                .composition
                .as_ref()
                .map_or(zone.activity, |mix| mix.choose(rng))
                == IndoorLayout::Lounge;
            if let Some(meal) = meals.as_mut().and_then(|(chance, r)| {
                (!lounge && misses < 16 && r.random_bool(*chance)).then_some(r)
            }) {
                self.fit_lunch_group(zone, zone_index, p.xz(), yaw, meal);
            } else {
                let social = self.generator_version >= SOCIAL_SPACE_VERSION;
                // In a primary lounge a shared sofa is common. Keep the usual
                // mix of smaller seats when infilling a work or teaching bay.
                let sofa_chance = if social
                    && matches!(
                        zone.activity,
                        IndoorLayout::Lounge | IndoorLayout::Breakroom
                    ) {
                    0.68
                } else {
                    0.55
                };
                let sofa = if lounge && rng.random_bool(sofa_chance) {
                    let sofa_size = super::super::objects::seating::dimensions(rng);
                    self.add(ObjectKind::Sofa, p, sofa_size, yaw, rng)
                } else {
                    None
                };
                let size = Vec3::new(
                    rng.random_range(0.95..1.55),
                    if lounge {
                        dimension_rng.random_range(0.34..0.48)
                    } else {
                        dimension_rng.random_range(0.71..0.79)
                    },
                    rng.random_range(0.56..0.76),
                );
                if let Some(id) = sofa.filter(|_| social) {
                    self.sofa_table(id, size, rng);
                } else {
                    self.workstation(
                        if lounge {
                            ObjectKind::CoffeeTable
                        } else {
                            ObjectKind::Desk
                        },
                        p,
                        size,
                        yaw,
                        rng,
                    );
                }
            }
            if self.objects.len() == before {
                misses += 1;
            } else {
                seats += capacity(&self.objects[before..]);
                misses = 0;
            }
        }
    }
}
