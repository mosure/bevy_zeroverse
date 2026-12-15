//! Fit an optional back room to the usable shell, keeping the public entrance in the main room.
use super::{activity::ActivityMix, furnishing::FurnishingField, *};
use crate::scene::procedural_indoor::envelope::polygon;

impl IndoorProgram {
    pub(crate) fn fit_public_side_room(
        &mut self,
        seed: u64,
        layout: IndoorLayout,
        size: Vec3,
        outline: &[Vec2],
        entry_span: Option<Vec2>,
    ) {
        use IndoorLayout::*;
        let main_clear = match layout {
            GroceryStore | ClothingStore => Vec2::new(8.4, 8.6),
            Cafe | Cafeteria | Restaurant => Vec2::new(7.1, 7.4),
            Showroom | Gallery => Vec2::splat(6.5),
            _ => return,
        };
        let mut rng = stream(seed, u64::from_le_bytes(*b"BackRoom"));
        if self.zones.len() != 1 || !rng.random_bool(0.52) {
            return;
        }
        let first_axis = rng.random_range(0..2);
        let half = size.xz() * 0.5;
        for axis in [first_axis, 1 - first_axis] {
            let width = rng.random_range(3.55..4.95);
            if size.xz()[axis] - width < main_clear[axis] + 0.8 {
                continue;
            }
            // The main public space meets the entrance wall at +Z. Along X
            // the fitted back room must clear the existing door and its hardware.
            let preferred_low = axis == 1 || rng.random_bool(0.5);
            let fits_entry = |low| {
                entry_span.is_none_or(|span| {
                    axis != 0
                        || if low {
                            span.x > -half.x + width + 0.16
                        } else {
                            span.y < half.x - width - 0.16
                        }
                })
            };
            let low = if fits_entry(preferred_low) {
                preferred_low
            } else if fits_entry(!preferred_low) {
                !preferred_low
            } else {
                continue;
            };
            let split = if low {
                -half[axis] + width
            } else {
                half[axis] - width
            };
            let mut main = self.zones[0].clone();
            let mut side = main.clone();
            if low {
                main.min[axis] = split;
                side.max[axis] = split;
            } else {
                main.max[axis] = split;
                side.min[axis] = split;
            }
            let center = (main.min + main.max) * 0.5;
            let side_center = (side.min + side.max) * 0.5;
            if !polygon::box_inside(
                outline,
                center - main_clear * 0.5,
                center + main_clear * 0.5,
                0.12,
            ) || !polygon::box_inside(
                outline,
                side_center - Vec2::splat(1.35),
                side_center + Vec2::splat(1.35),
                0.08,
            ) {
                continue;
            }
            let staff = matches!(layout, GroceryStore | ClothingStore) || rng.random_bool(0.42);
            side.activity = if staff { Workshop } else { Lounge };
            side.composition = Some(ActivityMix::sample(seed, 1, side.activity));
            side.furnishing = Some(FurnishingField::sample(seed, 1, side.activity));
            side.orientation = rng.random_range(0..4) as f32 * std::f32::consts::FRAC_PI_2
                + rng.random_range(-0.32..0.32);
            side.aisle = rng.random_range(0.9..1.55);
            side.seat_pitch = rng.random_range(0.78..1.20);
            let along = 1 - axis;
            if staff || rng.random_bool(0.72) {
                let thickness = rng.random_range(0.105..0.18);
                let glazing = if staff {
                    0.
                } else {
                    rng.random_range(0.15..0.72)
                };
                self.partitions.push(Partition::sample_frontage(
                    &mut rng,
                    axis,
                    split,
                    (-half[along], half[along]),
                    thickness,
                    0.9,
                    glazing,
                ));
            }
            self.zones[0] = main;
            self.zones.push(side);
            self.primary_zone = Some(0);
            return;
        }
    }

    pub(crate) fn has_public_side_room(&self) -> bool {
        self.zones.len() == 2
            && matches!(
                self.zones[0].activity,
                IndoorLayout::GroceryStore
                    | IndoorLayout::ClothingStore
                    | IndoorLayout::Cafe
                    | IndoorLayout::Cafeteria
                    | IndoorLayout::Restaurant
                    | IndoorLayout::Showroom
                    | IndoorLayout::Gallery
            )
            && matches!(
                self.zones[1].activity,
                IndoorLayout::Workshop | IndoorLayout::Lounge
            )
    }

    /// Two independently operated doors in one divider. Keeping two abutting wall
    /// runs makes collision, motion, schematics and ray queries consume the same openings.
    pub(crate) fn fit_second_door(&mut self, seed: u64, ceiling: impl Fn(Vec2, Vec2) -> f32) {
        if self.zones.len() != 2 || self.partitions.len() != 1 {
            return;
        }
        let wall = &self.partitions[0];
        let mut rng = stream(seed, u64::from_le_bytes(*b"TwinDoor"));
        if wall.arch_rise > 0.
            || wall.access != PartitionAccess::Doorway
            || wall.end - wall.start < 9.0
            || !rng.random_bool(0.34)
        {
            return;
        }
        let left = wall.door_center - wall.start;
        let right = wall.end - wall.door_center;
        let spare = left.max(right);
        if spare < 5.6 {
            return;
        }
        let sign = if right > left { 1. } else { -1. };
        let distance = rng.random_range(3.5..=spare - 1.65);
        let center = wall.door_center + sign * distance;
        let join = (wall.door_center + center) * 0.5;
        let mut second = wall.clone();
        second.door_center = center;
        second.door_width = rng.random_range(0.95..1.24);
        let half = second
            .size(second.door_width + 0.12, 0., second.thickness + 0.08)
            .xz()
            * 0.5;
        let at = second.position(center, 0.).xz();
        second.door_height = second.door_height.min(ceiling(at - half, at + half) - 0.15);
        if second.door_height < 2. {
            return;
        }
        let first = &mut self.partitions[0];
        if sign > 0. {
            first.end = join;
            second.start = join;
        } else {
            first.start = join;
            second.end = join;
        }
        self.partitions.push(second);
    }

    pub(crate) fn two_door_divider(&self) -> bool {
        let [a, b] = self.partitions.as_slice() else {
            return false;
        };
        self.zones.len() == 2
            && a.axis == b.axis
            && a.coordinate == b.coordinate
            && a.thickness == b.thickness
            && a.has_portal()
            && b.has_portal()
            && (a.end == b.start || b.end == a.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::ObjectKind,
        validation::{validate_geometry, validate_layout},
    };

    #[test]
    fn public_side_rooms_retain_the_entrance_and_a_furnished_main_activity() {
        for seed in [910149, 910444, 910175, 910011, 910027, 910008, 910166] {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25)
                    .unwrap();
            validate_layout(&scene).unwrap();
            let p = scene.program.as_ref().unwrap();
            assert!(p.has_public_side_room(), "{seed}");
            assert_eq!(p.primary_zone, Some(0));
            assert_eq!(p.zones[0].activity, scene.layout);
            let front = &p.zones[0];
            let (start, end) = scene.entry_door.as_ref().unwrap().reservation();
            assert!(
                front.min.x <= start.x
                    && front.max.x >= end.x
                    && front.max.y == scene.room_size.z * 0.5
            );
            let main = scene
                .functional_programs()
                .iter()
                .find(|a| a.zone == 0)
                .unwrap();
            assert!(
                main.accepted_capacity > 0 && main.activity == scene.layout,
                "{seed}"
            );
            let side = scene
                .functional_programs()
                .iter()
                .find(|a| a.zone == 1)
                .unwrap();
            assert!(
                side.accepted_capacity > 0 && !side.members.is_empty(),
                "{seed}: {side:?}"
            );
            assert_eq!(
                side.accepted_capacity,
                side.realized_capacity(&scene.objects)
            );
            assert!(scene.room_topology().connected());
            if seed == 910011 {
                validate_geometry(&scene).unwrap();
            }
        }
        let scene = IndoorManifest::generate(910017, IndoorLayout::Mixed, 0.65, 0).unwrap();
        let zone = scene
            .program
            .as_ref()
            .unwrap()
            .zones
            .iter()
            .find(|z| z.activity == IndoorLayout::Workshop)
            .unwrap();
        assert!(scene.objects.iter().any(|o| o.kind == ObjectKind::Workbench
            && o.position.xz().cmpgt(zone.min).all()
            && o.position.xz().cmplt(zone.max).all()));
        validate_layout(&scene).unwrap();
    }

    #[test]
    fn alternate_entrances_have_distinct_leaves_and_one_continuous_divider() {
        for seed in [910006, 910011, 910216] {
            let scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 0).unwrap();
            let p = scene.program.as_ref().unwrap();
            assert!(p.two_door_divider());
            let t = scene.room_topology();
            assert_eq!(t.portals.len(), 2);
            assert!(t.open_connections.is_empty() && t.connected());
            assert_eq!(t.portals[0].regions, t.portals[1].regions);
            let [a, b] = p.partitions.as_slice() else {
                panic!("unexpected wall count")
            };
            assert!((a.door_center - b.door_center).abs() >= 3.5 - 0.0001);
            let doors = scene.door_installations();
            assert_eq!(doors.len(), 3);
            assert_ne!(doors[1].id, doors[2].id);
            let half = b.size(b.door_width + 0.12, 0., b.thickness + 0.08).xz() * 0.5;
            let at = b.position(b.door_center, 0.).xz();
            assert!(scene.minimum_ceiling_height(at - half, at + half) >= b.door_height + 0.149);
            assert!(doors[1].center.distance(doors[2].center) >= 3.49);
            for door in &doors[1..] {
                let (lo, hi) = door.reservation();
                let peer = if door.id == doors[1].id {
                    &doors[2]
                } else {
                    &doors[1]
                };
                assert!(!peer.center.cmpge(lo).all() || !peer.center.cmple(hi).all());
            }
        }
    }
}
