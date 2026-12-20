//! Supplemental storage/greenery uses the real envelope, including oblique edges.
//! A fixed attempt budget bounds cost; ordinary placement rules remain authoritative.
use super::*;
use crate::scene::procedural_indoor::objects::storage;
use std::f32::consts::PI;

impl IndoorManifest {
    /// Islands and easels can reserve the last freestanding sites. Let
    /// heaters take priority, then fit shallow storage before placing wall
    /// fixtures so an outlet cannot end up hidden behind a cabinet.
    pub(in crate::scene::procedural_indoor::layout) fn complete_perimeter_storage(&mut self) {
        if !(self.layout.is_kitchen() || self.layout == IndoorLayout::Studio)
            || self.generator_version < storage::WALL_VERSION
        {
            return;
        }
        let mut missing = self
            .minimum_main_objects()
            .saturating_sub(self.main_furniture_count());
        if missing == 0 || self.missing_kitchen_program() {
            return;
        }
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"WallFill"));
        let rejected = self.rejected_placements;
        let count = self.objects.len();
        // Start with regular wall cases. Narrower cabinets can clear an
        // easel or heater on a short run.
        for attempt in 0..12 {
            let compact = attempt >= 4;
            let size = Vec3::new(
                rng.random_range(if compact { 0.46..0.64 } else { 0.65..0.96 }),
                rng.random_range(0.66..0.93),
                rng.random_range(if compact { 0.28..0.34 } else { 0.33..0.40 }),
            );
            let mut unit = self.candidate(ObjectKind::Cabinet, Vec3::ZERO, size, 0., &mut rng);
            unit.variant |= storage::WALL_UNIT;
            let before = self.objects.len();
            self.fit_perimeter_storage(unit);
            if self.objects.len() == before {
                continue;
            }
            missing -= 1;
            if missing == 0 {
                break;
            }
        }
        if self.objects.len() == count {
            self.rejected_placements = rejected;
        }
    }

    fn additional_storage(&self) -> Option<ObjectKind> {
        if self.generator_version < storage::WALL_VERSION {
            return None;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"WallCase"));
        let mut kitchen = false;
        let mut cabinet = false;
        let mut books = false;
        for o in self.objects.iter().filter(|o| !o.neighbor) {
            cabinet |= o.kind == ObjectKind::Cabinet;
            kitchen |= o.kind.is_kitchen();
            books |= matches!(o.kind, ObjectKind::Bookcase | ObjectKind::LibraryStack);
        }
        let chance = (0.29 + self.density * 0.43)
            * if cabinet || books || kitchen {
                0.56
            } else {
                1.
            };
        if (books && cabinet) || r.random::<f32>() >= chance {
            None
        } else if books || (!cabinet && (kitchen || r.random_bool(0.64))) {
            Some(ObjectKind::Cabinet)
        } else {
            Some(ObjectKind::Bookcase)
        }
    }

    pub(super) fn furnish_perimeter_services(&mut self) -> Option<IndoorObject> {
        let wanted = self.additional_storage();
        let mut proposal = None;
        let mut r = stream(self.seed, 0x5045_5249_4d45_5445);
        let mut kinds = vec![ObjectKind::Cabinet, ObjectKind::Bookcase];
        for _ in 0..r.random_range(1..=4) {
            if r.random_bool((0.45 + self.density * 0.5) as f64) {
                kinds.push(ObjectKind::Plant);
            }
        }
        kinds.push(ObjectKind::TrashCan);
        if self.layout.prefers_soft_seating() || r.random_bool(0.45) {
            kinds.push(ObjectKind::FloorLamp);
        }
        use rand::seq::SliceRandom;
        kinds.shuffle(&mut r);
        for kind in kinds {
            let size = match kind {
                ObjectKind::Cabinet => Vec3::new(
                    r.random_range(0.65..1.85),
                    r.random_range(0.66..1.28),
                    r.random_range(0.33..0.59),
                ),
                ObjectKind::Bookcase => Vec3::new(
                    r.random_range(0.65..1.55),
                    r.random_range(1.05..2.08),
                    r.random_range(0.26..0.46),
                ),
                ObjectKind::Plant => {
                    let width = r.random_range(0.43..1.03);
                    Vec3::new(
                        width,
                        r.random_range(0.68..1.98),
                        width * r.random_range(0.78..1.13),
                    )
                }
                ObjectKind::FloorLamp => {
                    super::super::super::objects::standing_lamp::dimensions(r.random())
                }
                ObjectKind::TrashCan => {
                    super::super::super::objects::containers::bins::dimensions(&mut r)
                }
                _ => unreachable!(),
            };
            let storage = matches!(kind, ObjectKind::Cabinet | ObjectKind::Bookcase);
            for _ in 0..4 {
                let (wall, span) = self.attachment_wall(&mut r);
                let yaw = wall.rotation.to_euler(EulerRot::YXZ).0
                    + if storage {
                        r.random_range(-0.055..0.055)
                    } else {
                        r.random_range(-PI..PI)
                    };
                let relative = yaw - wall.rotation.to_euler(EulerRot::YXZ).0;
                let (sin, cos) = relative.sin_cos();
                let width = size.x * cos.abs() + size.z * sin.abs();
                let depth = size.z * cos.abs() + size.x * sin.abs();
                let available = (span - width) * 0.5 - 0.20;
                if available <= 0. {
                    continue;
                }
                let along = r.random_range(-1.0..1.0) * available;
                let gap = if storage {
                    r.random_range(0.10..0.27)
                } else {
                    r.random_range(0.15..0.54)
                };
                let position = wall.transform_point(Vec3::new(along, 0., depth * 0.5 + gap));
                if storage && self.generator_version >= storage::WALL_VERSION {
                    // Consume all four proposals as before. Ordinary furniture
                    // never fit a 10–27 cm gap with its 30 cm setback. Preserve
                    // the other services' stream regardless of shelf demand.
                    let mut unit = self.candidate(kind, position, size, yaw, &mut r);
                    if wanted == Some(kind) && proposal.is_none() {
                        unit.variant |= storage::WALL_UNIT;
                        proposal = Some(unit);
                    }
                } else if self.add(kind, position, size, yaw, &mut r).is_some() {
                    break;
                }
            }
        }
        proposal
    }

    /// Finish primary seating, work surfaces and library collections first.
    pub(super) fn fit_perimeter_storage(&mut self, mut unit: IndoorObject) {
        let walls = wall_runs::installation_walls(self);
        let half_height = unit.size.y * 0.5;
        let runs = wall_runs::courses(
            self,
            &walls,
            half_height,
            half_height,
            unit.size.x * 0.5 + 0.14,
        );
        let length: f32 = runs.iter().map(|s| s.length).sum();
        if length <= 0. {
            return;
        }
        let mut r = stream(unit.seed, u64::from_le_bytes(*b"WallRuns"));
        let structure = PlacementStructure::new();
        unit.id = self.objects.len();
        // A random phase spreads four trials across the combined usable lengths.
        // The same physical product moves between trials, including on oblique walls.
        let phase = r.random::<f32>();
        for attempt in 0..4 {
            let u = (phase + attempt as f32 * 0.25).fract();
            let (index, along) = wall_runs::site(&runs, length * u);
            let tf = walls[index].0;
            let relative: f32 = r.random_range(-0.055..0.055);
            let depth = unit.size.z * relative.cos() + unit.size.x * relative.sin().abs();
            let gap = r.random_range(0.10..0.27);
            unit.yaw = tf.rotation.to_euler(EulerRot::YXZ).0 + relative;
            let center = tf.transform_point(Vec3::new(along, 0., gap + depth * 0.5));
            unit.position = center.with_y(self.floor_height(center.xz()));
            if self.placement_clear_with_structure(&unit, 0.06, false, &structure) {
                self.objects.push(unit);
                return;
            }
            self.rejected_placements += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::facade, layout::programs::access, validation,
    };

    #[test]
    fn crowded_rooms_keep_working_space_and_meet_the_furniture_minimum() {
        for seed in [21_163, 42_363, 67_456, 75_457] {
            let mut room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.95, 0, 0.85)
                    .unwrap();
            assert!(
                room.main_furniture_count() >= room.minimum_main_objects(),
                "{seed}"
            );
            if seed == 75_457 {
                let island = room
                    .objects
                    .iter()
                    .find(|o| crate::scene::procedural_indoor::objects::kitchen::is_island(o))
                    .unwrap();
                assert!(room.placement_clear(island, 0.90));
                assert!(room
                    .objects
                    .iter()
                    .any(|o| !o.neighbor && o.kind == ObjectKind::MobileCart));
            }
            validation::validate_layout(&room).unwrap();
            validation::validate_geometry(&room).unwrap();
            let before = room.clone();
            room.complete_perimeter_storage();
            assert_eq!(room, before);
        }
    }

    #[test]
    fn admitted_wall_storage_faces_a_clear_aisle_and_preserves_windows() {
        let mut cabinets = 0;
        let mut shelves = 0;
        let mut rooms = 0;
        let mut turned = 0;
        let mut sizes = std::collections::BTreeSet::new();
        for seed in 467000..467096 {
            let layout = [
                IndoorLayout::OpenOffice,
                IndoorLayout::Coworking,
                IndoorLayout::Conference,
                IndoorLayout::Training,
                IndoorLayout::Lounge,
                IndoorLayout::Studio,
            ][seed as usize % 6];
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.7, 0, 0.).unwrap();
            let mut units = scene.objects.iter().filter(|o| storage::wall_unit(o));
            let Some(unit) = units.next() else { continue };
            assert!(units.next().is_none());
            rooms += 1;
            cabinets += usize::from(unit.kind == ObjectKind::Cabinet);
            shelves += usize::from(unit.kind == ObjectKind::Bookcase);
            sizes.insert(unit.size.to_array().map(|v| (v * 100.).round() as i32));
            assert!(!unit.neighbor && unit.solid);
            let (lo, hi) = unit.bounds();
            assert!(!facade::overlaps_opening(&scene, lo, hi, 0.03));
            let stance = access::envelope(unit).unwrap();
            assert!(stance.size.z > unit.size.z + 0.6);
            assert!(scene.placement_clear(unit, 0.));
            let mut loose = unit.clone();
            loose.variant &= !storage::WALL_UNIT;
            assert_eq!(loose.wall_clearance(scene.generator_version), 0.30);
            assert_eq!(unit.wall_clearance(storage::WALL_VERSION - 1), 0.30);
            assert!(
                !scene.placement_clear(&loose, 0.),
                "ordinary setback was bypassed: {seed}"
            );
            let mut obstruction = loose;
            obstruction.id = scene.objects.len();
            obstruction.size = Vec3::splat(0.24);
            obstruction.position = unit
                .transform()
                .transform_point(Vec3::Z * (unit.size.z * 0.5 + 0.36));
            assert!(access::blocks(unit, &obstruction));
            assert!(access::blocks(&obstruction, unit));
            let envelope = scene.envelope.as_ref().unwrap();
            let near = envelope
                .walls
                .iter()
                .find_map(|w| {
                    let wall = envelope.wall_transform(w.edge);
                    let z = wall.rotation * Vec3::Z;
                    let forward = unit.transform().rotation * Vec3::Z;
                    let cos = z.dot(forward);
                    let sin = (wall.rotation * Vec3::X).dot(forward).abs();
                    let gap = (unit.position - wall.translation).dot(z)
                        - (cos * unit.size.z + sin * unit.size.x) * 0.5;
                    (cos > 0.998 && (0.0999..0.2701).contains(&gap)).then_some(sin)
                })
                .expect("missing backing wall");
            turned += usize::from(near > 0.020);
            validation::validate_layout(&scene).unwrap();
        }
        eprintln!("96 perimeter rooms: {cabinets} cabinets, {shelves} bookcases, {} distinct sizes, {turned} turned",sizes.len());
        assert!(cabinets >= 3 && shelves >= 3 && rooms < 64);
        assert!(sizes.len() * 4 > rooms * 3 && turned * 4 > rooms);
    }
}
