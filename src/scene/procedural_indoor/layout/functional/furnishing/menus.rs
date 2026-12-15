//! The board stands outside the aisle; its intended reader stands inside it.
use super::*;
use crate::scene::procedural_indoor::placement::rotated_half;
use geometry::signage::menu::{MenuService, MenuStand, VERSION};

fn readable_from(
    scene: &IndoorManifest,
    route: &Reservation,
    o: &IndoorObject,
    structure: &PlacementStructure,
) -> bool {
    if !matches!(
        route.role,
        ReservationRole::Queue | ReservationRole::Circulation
    ) {
        return false;
    }
    let reader = o
        .transform()
        .transform_point(Vec3::Z * (o.size.z * 0.5 + 0.64))
        .xz();
    let pad = Vec2::splat(0.22);
    if !(reader - pad).cmpge(route.min).all() || !(reader + pad).cmple(route.max).all() {
        return false;
    }
    let level = scene.floor_height(reader);
    let lo = (reader - pad).extend(level).xzy();
    let hi = (reader + pad).extend(level + 1.85).xzy();
    (level - o.position.y).abs() < 0.04
        && scene.floor_support_clear(lo, hi)
        && !scene.entry_approach_overlaps(lo, hi)
        && !scene
            .functional_programs()
            .iter()
            .flat_map(|p| &p.reservations)
            .any(|other| {
                matches!(
                    other.role,
                    ReservationRole::StaffAccess | ReservationRole::DoorApproach
                ) && other.overlaps(lo, hi)
            })
        && !structure
            .get_or_init(|| scene.columns())
            .iter()
            .any(|(a, b)| a.cmplt(hi).all() && b.cmpgt(lo).all())
}

fn on_guest_side(o: &IndoorObject, counter: &IndoorObject) -> bool {
    let local = counter.transform().rotation.inverse() * (o.position - counter.position);
    let along = (local.x.abs() - counter.size.x * 0.5).max(0.);
    let front = local.z - counter.size.z * 0.5;
    front >= -0.04 && Vec2::new(along, front).length_squared() <= 3.4_f32.powi(2)
}

impl IndoorManifest {
    pub(crate) fn valid_service_menu(&self, o: &IndoorObject) -> bool {
        let Some(menu) = MenuStand::for_object(o, self.generator_version) else {
            return false;
        };
        let Some(counter) = o.interaction_target.and_then(|id| self.objects.get(id)) else {
            return false;
        };
        let structure = PlacementStructure::new();
        counter.kind == ObjectKind::ServiceCounter
            && !counter.neighbor
            && !o.neighbor
            && o.solid
            && o.support.is_none()
            && on_guest_side(o, counter)
            && self.functional_programs().iter().any(|p| {
                MenuService::for_activity(p.activity) == Some(menu.service)
                    && p.members.contains(&o.id)
                    && p.members.contains(&counter.id)
                    && p.reservations
                        .iter()
                        .any(|route| readable_from(self, route, o, &structure))
            })
    }

    pub(super) fn furnish_service_menus(&mut self) {
        if self.generator_version < VERSION {
            return;
        }
        for index in 0..self.functional_programs().len() {
            let p = &self.functional_programs()[index];
            let Some(service) = MenuService::for_activity(p.activity) else {
                continue;
            };
            let mut r = stream(self.seed, u64::from_le_bytes(*b"MenuSite") ^ index as u64);
            let chance = match service {
                MenuService::Coffee => 0.73,
                MenuService::Canteen => 0.61,
                MenuService::Restaurant => 0.57,
            };
            if !r.random_bool(chance) {
                continue;
            }
            let Some(counter) = p
                .members
                .iter()
                .map(|&i| &self.objects[i])
                .find(|o| o.kind == ObjectKind::ServiceCounter && !o.neighbor)
            else {
                continue;
            };
            let menu = MenuStand::sample(service, &mut r);
            let size = menu.dimensions(&mut r);
            let mut o =
                self.floor_candidate(ObjectKind::InformationStand, Vec3::ZERO, size, 0., &mut r);
            menu.identify(&mut o);
            o.interaction_target = Some(counter.id);
            let pick = counter
                .transform()
                .transform_point(Vec3::new(
                    counter.size.x * r.random_range(-0.54..0.54),
                    0.,
                    counter.size.z * 0.5 + r.random_range(0.60..1.65),
                ))
                .xz();
            let structure = PlacementStructure::new();
            let mut roles = [ReservationRole::Queue, ReservationRole::Circulation];
            if r.random_bool(0.28) {
                roles.reverse();
            }
            let mut placed = false;
            'search: for role in roles {
                for route in p.reservations.iter().filter(|route| route.role == role) {
                    let span = route.max - route.min;
                    let narrow = usize::from(span.x > span.y);
                    let side = if r.random_bool(0.5) { 1. } else { -1. };
                    for (axis, sign) in [
                        (narrow, side),
                        (narrow, -side),
                        (1 - narrow, side),
                        (1 - narrow, -side),
                    ] {
                        let along = 1 - axis;
                        let mut forward = Vec2::ZERO;
                        forward[axis] = -sign;
                        o.yaw = forward.x.atan2(forward.y) + r.random_range(-0.26..0.26);
                        let radius = rotated_half(size.xz(), o.yaw);
                        let low = route.min[along] + 0.31;
                        let high = route.max[along] - 0.31;
                        if high < low {
                            continue;
                        }
                        let edge = if sign < 0. {
                            route.min[axis]
                        } else {
                            route.max[axis]
                        };
                        let mut at = Vec2::ZERO;
                        at[axis] = edge + sign * (radius[axis] + r.random_range(0.04..0.12));
                        for _ in 0..2 {
                            at[along] =
                                (pick[along] + r.random_range(-1.45..1.45)).clamp(low, high);
                            o.position = at.extend(self.floor_height(at)).xzy();
                            let (lo, hi) = o.bounds();
                            if on_guest_side(&o, counter)
                                && readable_from(self, route, &o, &structure)
                                && lo.xz().cmpge(p.min).all()
                                && hi.xz().cmple(p.max).all()
                                && self.placement_clear_with_structure(&o, 0.04, false, &structure)
                            {
                                placed = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
            if placed {
                self.assembly_diagnostics.programs[index].members.push(o.id);
                self.objects.push(o);
            }
        }
    }
}
