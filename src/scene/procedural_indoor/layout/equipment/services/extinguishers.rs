//! Fit the same sampled product to a reachable solid wall after furniture,
//! cables and floor levels are final. An installation is always optional.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::polygon,
    footprint::oriented_bounds,
    objects::{equipment::signals::extinguisher, wall},
};

fn incidence(layout: IndoorLayout) -> f64 {
    use IndoorLayout::*;
    match layout {
        Workshop | Kitchen | Hallway | StairHall => 0.64,
        Cafeteria | Restaurant | GroceryStore | ElevatorLanding | PublicSuite => 0.43,
        Cafe | Kitchenette | ClothingStore | Studio | Reception | Laundromat => 0.27,
        OpenOffice | Coworking | Conference | Training | LectureHall | Classroom | Library
        | Gallery | Showroom | Breakroom | FitnessRoom | RehearsalRoom => 0.13,
        _ => 0.,
    }
}

/// A clear place to stand directly in front, measured from the finished floor.
/// This is a placement reservation. Cameras and rays only see the actual fixture.
pub(super) fn approach(scene: &IndoorManifest, o: &IndoorObject) -> (Vec3, Vec3) {
    let center = o
        .transform()
        .transform_point(Vec3::Z * (o.size.z * 0.5 + 0.33));
    let floor = scene.floor_height(center.xz());
    oriented_bounds(center.with_y(floor), Vec3::new(0.53, 1.82, 0.62), o.yaw)
}

fn intersects((a, b): (Vec3, Vec3), (lo, hi): (Vec3, Vec3)) -> bool {
    lo.cmplt(b).all() && hi.cmpgt(a.with_y(a.y + 0.045)).all()
}

pub(super) fn blocks_approach(area: (Vec3, Vec3), other: &IndoorObject) -> bool {
    intersects(area, other.bounds())
        && other
            .obstacle_bounds()
            .any(|bounds| intersects(area, bounds))
}

pub(super) fn mounted(
    scene: &IndoorManifest,
    o: &IndoorObject,
    structure: &[(Vec3, Vec3)],
) -> bool {
    let (a, b) = approach(scene, o);
    let top = o.position.y + o.size.y - a.y;
    if !(0.90..=1.49).contains(&top)
        || !scene.wall_attachment_clear(o)
        || !scene.floor_support_clear(a, b)
        || !scene.envelope.as_ref().map_or_else(
            || {
                let half = scene.room_size.xz() * 0.5;
                a.xz().cmpge(-half).all() && b.xz().cmple(half).all()
            },
            |e| polygon::box_inside(&e.footprint, a.xz(), b.xz(), 0.),
        )
        || b.y > scene.minimum_ceiling_height(a.xz(), b.xz())
    {
        return false;
    }
    let (lo, hi) = o.bounds();
    let outer_lo = lo.min(a);
    let outer_hi = hi.max(b);
    if scene.entry_approach_overlaps(outer_lo, outer_hi)
        || scene.program.as_ref().is_some_and(|p| {
            !p.portal_clear(outer_lo, outer_hi)
                || p.partitions.iter().any(|wall| {
                    wall.spans().into_iter().any(|(from, to)| {
                        let (l, h) = wall.span_obstacle(from, to, scene.room_size.y);
                        l.cmplt(outer_hi).all() && h.cmpgt(outer_lo).all()
                    })
                })
        })
    {
        return false;
    }
    // The travel reservation also covers a sliding leaf parked beyond its jamb.
    // Its Y extent is zero by design, so compare the plan footprints.
    !scene.door_installations().iter().any(|door| {
        let (l, h) = door.reservation();
        l.xz().cmplt(outer_hi.xz()).all() && h.xz().cmpgt(outer_lo.xz()).all()
    }) && !structure.iter().any(|&bounds| intersects((a, b), bounds))
        && !scene
            .objects
            .iter()
            .filter(|p| p.id != o.id)
            .any(|p| blocks_approach((a, b), p))
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_extinguisher(
        &mut self,
        structure: &PlacementStructure,
    ) {
        if self.generator_version < extinguisher::VERSION {
            return;
        }
        let chance = incidence(self.layout);
        if chance == 0. {
            return;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"ExtMount"));
        if !r.random_bool(chance) {
            return;
        }
        let mut o = self.candidate(
            ObjectKind::FireExtinguisher,
            Vec3::ZERO,
            Vec3::ONE,
            0.,
            &mut r,
        );
        o.solid = false;
        o.size = extinguisher::dimensions(o.seed);
        let offset = wall::mount_offset(&o).unwrap();
        let height = r.random_range(0.95..1.46);
        let entry_tries = if self.entry_door.is_some() && r.random_bool(0.57) {
            3
        } else {
            0
        };
        let structure = structure.get_or_init(|| self.camera_obstacles());
        let thermostat = self
            .objects
            .iter()
            .find(|p| p.kind == ObjectKind::Thermostat && !p.neighbor);
        let mut fallback = None;
        for i in 0..10 {
            let (p, yaw) = if let Some(door) = self.entry_door.as_ref().filter(|_| i < entry_tries)
            {
                let side = if r.random_bool(0.5) { 1. } else { -1. };
                (
                    Vec3::new(
                        door.center.x + side * (door.width * 0.5 + r.random_range(0.38..1.63)),
                        0.,
                        door.center.z - offset,
                    ),
                    PI,
                )
            } else {
                let (tf, span) = self.attachment_wall(&mut r);
                let usable = (span - o.size.x) * 0.5 - 0.12;
                if usable <= 0. {
                    continue;
                }
                (
                    tf.transform_point(Vec3::new(r.random_range(-usable..usable), 0., offset)),
                    tf.rotation.to_euler(EulerRot::YXZ).0,
                )
            };
            o.position = p;
            o.yaw = yaw;
            let (feet, _) = approach(self, &o);
            o.position.y = feet.y + height - o.size.y;
            if mounted_clear_against(self, &o, structure)
                && thermostat.is_none_or(|p| {
                    // Their cases can be disjoint while the bottle still blocks
                    // the standing position or hand reach of an installed control.
                    p.position.xz().distance_squared(o.position.xz()) > 1.
                        || self.thermostat_accessible_with(p, structure, Some(&o))
                })
                && prefer_visible(self, &o, &mut fallback)
            {
                self.objects.push(o);
                return;
            }
        }
        self.objects.extend(fallback);
    }
}

#[cfg(test)]
mod tests;
