//! Functional furniture groups are transformed together inside the architectural zone.
use super::*;
mod coat_racks;
mod heaters;
pub(super) mod neighbor;
mod perimeter;
mod sunken;
impl IndoorManifest {
    pub(super) fn furnish(&mut self, rng: &mut ChaCha8Rng) {
        use std::f32::consts::{FRAC_PI_2, PI};
        if self.layout.is_public() {
            self.furnish_public_programs();
            return;
        }
        let (_, area) = super::super::floorplan::work_area(self);
        let (w, d) = if self.furnishing_quarter_turn.is_multiple_of(2) {
            (area.x, area.y)
        } else {
            (area.y, area.x)
        };
        if self.program.is_some() {
            self.furnish_program(rng);
            self.furnish_sunken_seating();
        } else {
            match self.layout {
                IndoorLayout::Conference => {
                    let length = (d * rng.random_range(0.43..0.52)).min(d - 2.65);
                    let width = rng.random_range(1.25..1.60);
                    self.add_work(
                        ObjectKind::Table,
                        Vec3::ZERO,
                        Vec3::new(width, 0.75, length),
                        0.0,
                        rng,
                    );
                    let rows = ((length - 0.65) / 1.05).floor() as usize + 1;
                    for side in [-1.0, 1.0] {
                        for row in 0..rows {
                            let z = (row as f32 - (rows - 1) as f32 * 0.5) * (length - 0.65)
                                / (rows - 1) as f32;
                            self.chair_work(
                                Vec3::new(side * (width * 0.5 + 0.57), 0.0, z),
                                side * FRAC_PI_2,
                                rng,
                            );
                        }
                    }
                    self.chair_work(Vec3::new(0.0, 0.0, length * 0.5 + 0.60), 0.0, rng);
                    self.chair_work(Vec3::new(0.0, 0.0, -length * 0.5 - 0.60), PI, rng);
                }
                IndoorLayout::OpenOffice
                | IndoorLayout::Coworking
                | IndoorLayout::Library
                | IndoorLayout::Workshop
                | IndoorLayout::Studio => {
                    let rows = if d > 9.7 {
                        3
                    } else if d > 6.5 {
                        2
                    } else {
                        1
                    };
                    for row in 0..rows {
                        for side in [-1.0, 1.0] {
                            let x = side * w * 0.235;
                            let z = if rows == 1 {
                                0.0
                            } else {
                                (row as f32 / (rows - 1) as f32 - 0.5) * (d - 3.2)
                            };
                            let facing = if side > 0.0 { 0.0 } else { PI };
                            self.add_work(
                                ObjectKind::Desk,
                                Vec3::new(x, 0.0, z),
                                Vec3::new(rng.random_range(1.35..1.7), 0.74, 0.76),
                                facing,
                                rng,
                            );
                            self.chair_work(
                                Vec3::new(
                                    x + rng.random_range(-0.08..0.08),
                                    0.0,
                                    z + 0.94 * facing.cos(),
                                ),
                                facing + rng.random_range(-0.12..0.12),
                                rng,
                            );
                        }
                    }
                }
                IndoorLayout::Lounge | IndoorLayout::Reception | IndoorLayout::Breakroom => {
                    let sofa_size = super::super::objects::seating::dimensions(rng);
                    self.add_work(
                        ObjectKind::Sofa,
                        Vec3::new(0.0, 0.0, -1.45),
                        sofa_size,
                        PI,
                        rng,
                    );
                    self.add_work(
                        ObjectKind::CoffeeTable,
                        Vec3::ZERO,
                        Vec3::new(1.7, 0.40, 0.80),
                        0.0,
                        rng,
                    );
                    for side in [-1.0, 1.0] {
                        self.chair_work(Vec3::new(side * 1.55, 0.0, 0.20), side * FRAC_PI_2, rng);
                    }
                    self.fixture(
                        ObjectKind::Rug,
                        self.work_transform()
                            .transform_point(Vec3::new(0.0, 0.002, -0.2)),
                        Vec3::new((w - 0.8).min(4.3), 0.008, (d - 0.8).min(3.5)),
                        0.0,
                        rng,
                    );
                    // A separate collaboration nook provides a second functional zone.
                    self.add_work(
                        ObjectKind::Desk,
                        Vec3::new(-w * 0.24, 0.0, d * 0.27),
                        Vec3::new(1.40, 0.74, 0.70),
                        PI,
                        rng,
                    );
                    self.chair_work(Vec3::new(-w * 0.24, 0.0, d * 0.27 - 0.95), PI, rng);
                }
                IndoorLayout::Training => {
                    let rows = if d > 9.0 { 3 } else { 2 };
                    for row in 0..rows {
                        for side in [-1.0, 1.0] {
                            let x = side * w * 0.215;
                            let z = -d * 0.23 + row as f32 * 2.1;
                            self.add_work(
                                ObjectKind::Desk,
                                Vec3::new(x, 0.0, z),
                                Vec3::new(1.8, 0.74, 0.65),
                                0.0,
                                rng,
                            );
                            for offset in [-0.44, 0.44] {
                                self.chair_work(Vec3::new(x + offset, 0.0, z + 0.83), 0.0, rng);
                            }
                        }
                    }
                }
                IndoorLayout::Kitchen | IndoorLayout::Kitchenette => {
                    // Archived manifests without a spatial program retain usable dining.
                    self.add_work(
                        ObjectKind::Table,
                        Vec3::ZERO,
                        Vec3::new(1.4, 0.75, 0.9),
                        0.,
                        rng,
                    );
                }
                IndoorLayout::Mixed
                | IndoorLayout::ElevatorLanding
                | IndoorLayout::Cafe
                | IndoorLayout::Cafeteria
                | IndoorLayout::Classroom
                | IndoorLayout::LectureHall
                | IndoorLayout::Gallery
                | IndoorLayout::Showroom
                | IndoorLayout::PublicSuite
                | IndoorLayout::Restaurant
                | IndoorLayout::FitnessRoom
                | IndoorLayout::YogaStudio
                | IndoorLayout::CyclingStudio
                | IndoorLayout::Laundromat
                | IndoorLayout::LockerRoom
                | IndoorLayout::RehearsalRoom
                | IndoorLayout::GroceryStore
                | IndoorLayout::ClothingStore
                | IndoorLayout::Hallway
                | IndoorLayout::StairHall
                | IndoorLayout::Courtyard
                | IndoorLayout::Gymnasium => unreachable!(),
            }
        }
        let w = self.room_size.x;
        let d = self.room_size.z;
        let storage = if self.program.is_some() {
            self.furnish_perimeter_services()
        } else {
            self.add(
                ObjectKind::Cabinet,
                Vec3::new(0.0, 0.0, -d * 0.5 + 0.64),
                Vec3::new(w * 0.29, 0.82, 0.55),
                0.0,
                rng,
            );
            self.add(
                ObjectKind::Bookcase,
                Vec3::new(w * 0.5 - 0.65, 0.0, -d * 0.20),
                Vec3::new(1.50, 1.85, 0.36),
                -FRAC_PI_2,
                rng,
            );
            for (x, z) in [
                (-w * 0.5 + 0.88, -d * 0.5 + 0.92),
                (-w * 0.5 + 0.95, d * 0.5 - 0.96),
                (w * 0.5 - 0.90, -d * 0.5 + 0.88),
            ] {
                if rng.random_bool((0.65 + self.density * 0.3) as f64) {
                    let h = rng.random_range(1.15..1.95);
                    self.add(
                        ObjectKind::Plant,
                        Vec3::new(x, 0.0, z),
                        Vec3::new(0.9, h, 0.9),
                        rng.random_range(0.0..std::f32::consts::TAU),
                        rng,
                    );
                }
            }
            let bin_size = super::super::objects::containers::bins::dimensions(rng);
            self.add(
                ObjectKind::TrashCan,
                Vec3::new(
                    w * 0.5 - rng.random_range(0.45..0.85),
                    0.0,
                    d * 0.5 - rng.random_range(1.45..2.55),
                ),
                bin_size,
                rng.random_range(-std::f32::consts::PI..std::f32::consts::PI),
                rng,
            );
            if self.layout == IndoorLayout::Lounge || rng.random_bool(0.4) {
                let size = super::super::objects::standing_lamp::dimensions(rng.random());
                self.add(
                    ObjectKind::FloorLamp,
                    Vec3::new(-w * 0.5 + 0.70, 0.0, -d * 0.18),
                    size,
                    rng.random_range(-std::f32::consts::PI..std::f32::consts::PI),
                    rng,
                );
            }
            // Daylit side zones receive small potted plants without occupying the
            // partition openings or the shared circulation route.
            if matches!(
                self.floor_plan,
                super::super::floorplan::FloorPlan::WindowGallery
                    | super::super::floorplan::FloorPlan::DividedSuite
            ) {
                let x = if self.floor_plan == super::super::floorplan::FloorPlan::WindowGallery {
                    -w * 0.5 + 0.82
                } else {
                    w * 0.5 - 0.86
                };
                for z in [-d * 0.29, d * 0.23] {
                    self.add(
                        ObjectKind::Plant,
                        Vec3::new(x, 0.0, z),
                        Vec3::new(0.65, rng.random_range(0.85..1.35), 0.65),
                        rng.random_range(-PI..PI),
                        rng,
                    );
                }
            }
            None
        };
        self.complete_underfilled_activity_groups();
        if let Some(unit) = storage {
            self.fit_perimeter_storage(unit);
        }
    }

    pub(super) fn chair(&mut self, pos: Vec3, yaw: f32, rng: &mut ChaCha8Rng) {
        self.chair_in_family(pos, yaw, None, rng);
    }

    pub(super) fn chair_in_family(
        &mut self,
        pos: Vec3,
        yaw: f32,
        family: Option<u32>,
        rng: &mut ChaCha8Rng,
    ) {
        self.chair_in_family_at_surface(pos, yaw, family, None, rng);
    }

    pub(super) fn chair_in_family_at_surface(
        &mut self,
        pos: Vec3,
        yaw: f32,
        family: Option<u32>,
        surface: Option<usize>,
        rng: &mut ChaCha8Rng,
    ) {
        let height = if let Some(table) = surface.map(|id| &self.objects[id]).filter(|o| {
            o.kind == ObjectKind::Table
                && o.variant == super::super::objects::tables::BOARDROOM_VARIANT
        }) {
            let product_height = stream(table.seed, 0x4241_434b_5245_5354).random_range(1.02..1.36);
            product_height + rng.random_range(-0.045..0.045)
        } else {
            rng.random_range(0.83..1.44)
        };
        let collection = surface.map(|id| &self.objects[id]);
        let mut yaw_jitter = if rng.random_bool(0.24) { 1.20 } else { 0.48 };
        let social = self.generator_version >= super::super::program::SOCIAL_SPACE_VERSION
            && collection.is_some_and(|o| o.kind == ObjectKind::CoffeeTable);
        if social {
            yaw_jitter *= 0.62;
        }
        let delta = rng.random_range(-yaw_jitter..yaw_jitter);
        let mut chair = self.chair_product(pos, yaw + delta, height, family, collection, rng);
        if collection.is_some_and(|top| {
            !super::super::objects::chairs::working_floor_fits(&chair, top, self.generator_version)
        }) {
            self.rejected_placements += 1;
            return;
        }
        chair.interaction_target = surface;
        let structure = PlacementStructure::new();
        // Tight conference rows allow less swivel than an open workstation.
        // Preserve every planned seat, choosing the widest collision-free angle.
        for fraction in [1.0, 0.5, 0.2, 0.0] {
            chair.yaw = yaw + delta * fraction;
            if self.placement_clear_with_structure(&chair, 0.06, false, &structure) {
                if self.generator_version >= super::super::objects::chairs::OCCUPIED_LOUNGE
                    && chair.variant == 8
                {
                    if let Some(top) = collection {
                        match top.kind {
                            ObjectKind::Desk => {
                                super::super::objects::seating::fit_work_chair(&mut chair)
                            }
                            ObjectKind::CoffeeTable => {
                                self.make_foot_room(&mut chair, top, &structure)
                            }
                            _ => {}
                        }
                    }
                }
                if social
                    && collection.is_some_and(|top| {
                        self.program.as_ref().is_some_and(|p| {
                            p.containing_zone(top.position.xz())
                                != p.containing_zone(chair.position.xz())
                        })
                    })
                {
                    self.rejected_placements += 1;
                    return;
                }
                self.objects.push(chair);
                return;
            }
        }
        self.rejected_placements += 1;
    }

    // At a low table a solid front leaves no room to tuck the shoes.
    // Keep the angle of the armchair. When a wall or an aisle prevents
    // the full setback, use a shorter cushion inside the proven footprint.
    fn make_foot_room(
        &self,
        chair: &mut IndoorObject,
        table: &IndoorObject,
        structure: &PlacementStructure,
    ) {
        let away = chair.transform().rotation * Vec3::Z;
        let front = chair.position - away * (0.5 * chair.size.z);
        let local = table.transform().rotation.inverse() * (front - table.position);
        let gap = (local.xz().abs() - table.size.xz() * 0.5)
            .max(Vec2::ZERO)
            .length();
        let pitch = stream(chair.seed, u64::from_le_bytes(*b"LoungeFt")).random_range(0.31..0.43);
        let shortage = pitch - gap;
        if shortage <= 0.01 {
            return;
        }
        let origin = chair.position;
        for shift in [shortage, shortage * 0.5] {
            chair.position = origin + shift * away;
            if self.placement_clear_with_structure(chair, 0.06, false, structure) {
                if shift < shortage {
                    super::super::objects::seating::fit_work_chair(chair);
                }
                return;
            }
        }
        chair.position = origin;
        super::super::objects::seating::fit_work_chair(chair);
    }

    fn chair_product(
        &self,
        pos: Vec3,
        yaw: f32,
        height: f32,
        family: Option<u32>,
        collection: Option<&IndoorObject>,
        rng: &mut ChaCha8Rng,
    ) -> IndoorObject {
        let mut chair = self.floor_candidate(ObjectKind::Chair, pos, Vec3::Y * height, yaw, rng);
        if let Some(family) = family {
            chair.variant = family;
        }
        match chair.variant % super::super::objects::chairs::FAMILIES {
            // Tall upholstered task backs and headrests have different envelopes
            // from a dining shell or a lounge armchair.
            2..=4 => chair.size.y = 0.80 + (height - 0.83) / 0.61 * 0.32,
            6 | 7 => {
                chair.size.y =
                    super::super::objects::chairs::stool::fitted_envelope(&chair, collection)
            }
            8 => {
                chair.size.y = 0.78 + (height - 0.83) / 0.61 * 0.30;
                chair.size.x = rng.random_range(0.77..1.02);
                chair.size.z = rng.random_range(0.77..1.02);
                if super::super::objects::seating::recliner::selected(chair.seed) {
                    let mut shape = stream(chair.seed, 6440);
                    chair.size = Vec3::new(
                        shape.random_range(0.84..1.02),
                        shape.random_range(1.12..1.30),
                        shape.random_range(1.35..1.65),
                    );
                }
            }
            9 => chair.size.y = rng.random_range(1.16..1.48),
            _ => {}
        }
        if chair.variant % super::super::objects::chairs::FAMILIES != 8 {
            let footprint = super::super::objects::chairs::footprint(
                chair.variant,
                collection.map_or(chair.seed, |o| o.seed),
                chair.seed,
            );
            chair.size.x = footprint.x;
            chair.size.z = footprint.y;
        }
        chair
    }

    fn work_transform(&self) -> Transform {
        Transform::from_translation(super::super::floorplan::work_area(self).0).with_rotation(
            Quat::from_rotation_y(
                self.furnishing_quarter_turn as f32 * std::f32::consts::FRAC_PI_2,
            ),
        )
    }
    fn add_work(
        &mut self,
        kind: ObjectKind,
        p: Vec3,
        size: Vec3,
        yaw: f32,
        rng: &mut ChaCha8Rng,
    ) -> Option<usize> {
        self.add(
            kind,
            self.work_transform().transform_point(p),
            size,
            yaw + self.furnishing_quarter_turn as f32 * std::f32::consts::FRAC_PI_2,
            rng,
        )
    }
    fn chair_work(&mut self, p: Vec3, yaw: f32, rng: &mut ChaCha8Rng) {
        self.chair(
            self.work_transform().transform_point(p),
            yaw + self.furnishing_quarter_turn as f32 * std::f32::consts::FRAC_PI_2,
            rng,
        );
    }
}
