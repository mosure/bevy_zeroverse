//! Keep the working fronts of loose storage accessible before fitting the tops.
use super::*;
use crate::scene::procedural_indoor::objects::{services::drawers, storage::wall_unit};
use std::f32::consts::{FRAC_PI_2, PI};

fn reach(unit: &IndoorObject) -> Option<f32> {
    Some(match unit.kind {
        ObjectKind::DrawerUnit => drawers::travel(unit) + 0.055,
        ObjectKind::Bookcase => 0.34,
        ObjectKind::Cabinet => 0.45,
        _ => return None,
    })
}

impl IndoorManifest {
    /// Check the working face once the surrounding furniture is in place.
    /// A half turn keeps the exact floor footprint and needs no new sampling.
    /// The extra space is a preference at installation, never a permanent
    /// obstacle to a person, another shared aisle or a camera.
    pub(in crate::scene::procedural_indoor::layout) fn face_storage_into_aisles(&mut self) {
        if self.generator_version < 500 {
            return;
        }
        let structure = PlacementStructure::new();
        for i in 0..self.objects.len() {
            let unit = &self.objects[i];
            let Some(depth) = reach(unit) else { continue };
            if unit.neighbor
                || !unit.solid
                || unit.support.is_some()
                || wall_unit(unit)
                || unit.interaction_target.is_some()
                || self
                    .objects
                    .iter()
                    .any(|o| o.support == Some(unit.id) || o.interaction_target == Some(unit.id))
            {
                continue;
            }
            let usable = |o: &IndoorObject, depth: f32, margin: f32| {
                let peers = self
                    .objects
                    .iter()
                    .filter(|b| b.id != o.id && b.blocks_placement(false));
                self.placement_clear_among_fitting(
                    o,
                    margin,
                    &structure,
                    peers,
                    None,
                    Some(with_margins(o, 0., depth, 0.)),
                )
            };
            if usable(unit, depth, 0.012) {
                continue;
            }
            let mut turned = unit.clone();
            turned.yaw += PI;
            // Require extra space for the operator on the other side. Never
            // exchange one tight gap for another or displace the neighbours.
            if usable(&turned, depth + 0.14, 0.012) {
                self.objects[i].yaw = turned.yaw;
                continue;
            }
            // A pedestal parked between two desks can open toward the
            // aisle at their ends. Only change its footprint if another
            // furnishing actually lies in the drawer's path.
            if unit.kind != ObjectKind::DrawerUnit {
                continue;
            }
            let sweep = with_margins(unit, 0., drawers::travel(unit), 0.);
            if !self.objects.iter().any(|o| {
                o.id != unit.id
                    && !o.neighbor
                    && o.position.y < unit.position.y + unit.size.y
                    && sweep.blocked_by(unit, o)
            }) {
                continue;
            }
            let side = if stream(unit.seed, u64::from_le_bytes(*b"SideOpen")).random_bool(0.5) {
                FRAC_PI_2
            } else {
                -FRAC_PI_2
            };
            for angle in [side, -side] {
                turned.yaw = unit.yaw + angle;
                // Recheck the original placement margin for the rotated
                // body. Don't trade away access to another case or turn
                // under a low attachment on the desk.
                if usable(&turned, depth + 0.14, 0.06) && self.clears_other_storage(&turned) {
                    self.objects[i].yaw = turned.yaw;
                    break;
                }
            }
        }
    }

    fn clears_other_storage(&self, unit: &IndoorObject) -> bool {
        let body = Footprint::object(unit);
        self.objects.iter().all(|o| {
            if o.id == unit.id || o.neighbor {
                return true;
            }
            if let Some(depth) = reach(o) {
                return !with_margins(o, 0., depth, 0.).blocked_by(o, unit);
            }
            o.support.is_none()
                || o.position.y >= unit.position.y + unit.size.y + 0.01
                || !body.overlaps(Footprint::object(o), 0.01)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::{audit, storage};

    fn room_without_obstacles() -> IndoorManifest {
        let mut room =
            IndoorManifest::generate_with_humans(17, IndoorLayout::OpenOffice, 0.6, 0, 0.).unwrap();
        room.envelope = None;
        room.room_size = Vec3::new(10., 4., 10.);
        room.program = None;
        room.ceiling_installation = None;
        room.rug_supports.clear();
        room.exterior = None;
        room
    }

    #[test]
    fn only_an_unloaded_case_with_a_better_working_face_turns() {
        let mut room = room_without_obstacles();
        for kind in [
            ObjectKind::DrawerUnit,
            ObjectKind::Bookcase,
            ObjectKind::Cabinet,
        ] {
            for yaw in [0., -2.652, 1.57, 2.01] {
                let mut unit = audit::fixture(kind, 5);
                unit.yaw = yaw;
                unit.id = 0;
                let front = unit.transform().rotation * Vec3::Z;
                let mut desk = audit::fixture(ObjectKind::Desk, 8);
                desk.id = 1;
                desk.yaw = yaw;
                desk.position = front * (0.12 + (unit.size.z + desk.size.z) * 0.5);
                let mut back = desk.clone();
                back.id = 2;
                back.position = -desk.position;
                let mut occupied = audit::fixture(ObjectKind::Books, 6);
                occupied.id = 2;
                occupied.support = Some(0);
                occupied.position.y = unit.size.y;
                let mut fixed = unit.clone();
                fixed.variant |= storage::WALL_UNIT;
                let mut same = vec![
                    vec![unit.clone()],
                    vec![unit.clone(), desk.clone(), occupied],
                ];
                if kind != ObjectKind::DrawerUnit {
                    same.push(vec![unit.clone(), desk.clone(), back]);
                    same.push(vec![fixed, desk.clone()]);
                } else {
                    let mut at_end = desk.clone();
                    at_end.position = (unit.transform().rotation * Vec3::X)
                        * (unit.size.x.max(unit.size.z) * 0.5 + desk.size.z * 0.5 + 0.12);
                    at_end.yaw += FRAC_PI_2;
                    at_end.id = 3;
                    let mut opposite = at_end.clone();
                    opposite.position = -opposite.position;
                    opposite.id = 4;
                    same.push(vec![unit.clone(), desk.clone(), back, at_end, opposite]);
                }
                for before in same {
                    room.objects.clone_from(&before);
                    room.face_storage_into_aisles();
                    assert_eq!(room.objects, before);
                }
                let original = unit.bounds();
                room.objects = vec![unit.clone(), desk.clone()];
                room.face_storage_into_aisles();
                let turned = &room.objects[0];
                assert!((turned.transform().rotation * Vec3::Z).dot(front) < -0.99999);
                let bounds = turned.bounds();
                assert!(
                    bounds.0.distance(original.0) < 1e-5 && bounds.1.distance(original.1) < 1e-5
                );
                unit.yaw = turned.yaw;
                room.face_storage_into_aisles();
                assert_eq!(room.objects, [unit, desk]);
            }
        }
    }

    #[test]
    fn drawers_in_a_narrow_gap_turn_to_the_open_end_only_if_the_body_still_fits() {
        let mut room = room_without_obstacles();
        let mut unit = audit::fixture(ObjectKind::DrawerUnit, 1);
        unit.id = 0;
        unit.size = Vec3::new(0.44, 0.65, 0.56);
        let mut desk = audit::fixture(ObjectKind::Desk, 1);
        desk.id = 1;
        desk.position = Vec3::Z * (0.4 + desk.size.z * 0.5);
        let mut other = desk.clone();
        other.id = 2;
        other.position = -desk.position;
        let mut end = desk.clone();
        end.id = 3;
        end.yaw = FRAC_PI_2;
        for side in [-1., 1.] {
            end.position = Vec3::X * side * (0.4 + desk.size.z * 0.5);
            room.objects = vec![unit.clone(), desk.clone(), other.clone(), end.clone()];
            room.face_storage_into_aisles();
            let turned = &room.objects[0];
            assert!((turned.transform().rotation * Vec3::Z).x * side < -0.999);
            assert_eq!(turned.position, unit.position);
            assert_eq!(turned.size, unit.size);
            room.objects[0] = unit.clone();
            room.objects[0].size.x = 0.88;
            room.objects[3].position.x += side * 0.24;
            room.face_storage_into_aisles();
            assert_eq!(room.objects[0].yaw, unit.yaw);
        }
    }
}
