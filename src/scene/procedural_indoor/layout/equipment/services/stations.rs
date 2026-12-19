//! Fit a sampled manual control alongside the entrance or on a nearby return.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::doors::DoorMechanism, envelope::polygon, footprint::oriented_bounds,
    layout::segment_hits_box, objects::wall,
};
use rand::seq::IteratorRandom;

pub(super) const RADIUS: f32 = 2.2;

/// Intersect a real return wall with the area beside the doorway. This avoids
/// repeatedly proposing arbitrary perimeter points several metres away.
fn return_run(
    center: Vec3,
    offset: f32,
    width: f32,
    (wall, span): (Transform, f32),
) -> Option<(Transform, f32, f32)> {
    let tangent = wall.rotation * Vec3::X;
    let local = wall.rotation.inverse() * (center - wall.translation);
    let normal = local.z - offset;
    let end = (span - width) * 0.5 - 0.09;
    if tangent.z.abs() < 0.5 || !(0.38..RADIUS).contains(&normal) || end <= 0. {
        return None;
    }
    let reach = (RADIUS * RADIUS - normal * normal).sqrt();
    let origin = wall.transform_point(Vec3::Z * offset);
    let x_at = |depth: f32| (center.z - depth - origin.z) / tangent.z;
    let (a, b) = (x_at(0.38), x_at(1.6));
    let lo = a.min(b).max(-end).max(local.x - reach);
    let hi = a.max(b).min(end).min(local.x + reach);
    (hi - lo > 0.01).then_some((wall, lo, hi))
}

/// Occupancy test only at fitting time. The space to stand is not a physical
/// obstacle for rays, moving people or cameras.
fn approach_clear(
    scene: &IndoorManifest,
    o: &IndoorObject,
    structure: &[(Vec3, Vec3)],
    entry: Vec3,
) -> bool {
    let stand = o
        .transform()
        .transform_point(Vec3::Z * (o.size.z * 0.5 + 0.34));
    let floor = scene.floor_height(stand.xz());
    let (lo, hi) = oriented_bounds(stand.with_y(floor), Vec3::new(0.44, 1.76, 0.52), o.yaw);
    if (floor - scene.floor_height(o.position.xz())).abs() > 0.025
        || !scene.floor_support_clear(lo, hi)
        || scene
            .envelope
            .as_ref()
            .is_some_and(|e| !polygon::box_inside(&e.footprint, lo.xz(), hi.xz(), 0.005))
    {
        return false;
    }
    let lower = lo.with_y(floor + 0.08);
    let face = o.position + Vec3::Y * (o.size.y * 0.5);
    let hand = stand.with_y(face.y);
    // A nearby return around a partition corner may face a different room.
    let from_entry = entry.with_y(face.y) - Vec3::Z * 1.55;
    let side = o.yaw != PI;
    if side
        && scene.envelope.as_ref().is_some_and(|e| {
            !polygon::segment_inside(&e.footprint, from_entry.xz(), hand.xz(), 0.10)
        })
    {
        return false;
    }
    let blocks = |(a, b): (Vec3, Vec3)| {
        (lower.cmplt(b).all() && hi.cmpgt(a).all())
            || segment_hits_box(hand, face, a, b)
            || (side && segment_hits_box(from_entry, hand, a, b))
    };
    !structure.iter().copied().any(blocks)
        && !scene
            .objects
            .iter()
            .any(|p| p.id != o.id && blocks(p.bounds()) && p.obstacle_bounds().any(blocks))
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_pull_station(
        &mut self,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
    ) {
        let Some(door) = self.entry_door.as_ref() else {
            return;
        };
        let mut stock = sampling::Domain::PullStations.rng(self.seed);
        let (variant, size, height) = signals::fire::station_stock(&mut stock);
        let mut o = self.candidate(
            ObjectKind::FirePullStation,
            Vec3::ZERO,
            size,
            0.,
            &mut stock,
        );
        o.variant = variant;
        o.solid = false;
        let control_y = signals::fire::program(&o).actuator_y(size.y);
        let offset = wall::mount_offset(&o).unwrap();
        let mut rng = sampling::Domain::PullStations.proposal(self.seed, 0);
        // A modest preference for the latch side. Symmetric doors have none.
        let latch = match door.program.mechanism {
            DoorMechanism::Hinged | DoorMechanism::Sliding | DoorMechanism::Telescoping => 0.64,
            DoorMechanism::Paired | DoorMechanism::Revolving => 0.5,
        };
        let first = if rng.random_bool(latch) {
            -door.program.handedness
        } else {
            door.program.handedness
        };
        let side = walls
            .iter()
            .copied()
            .filter_map(|wall| return_run(door.center, offset, size.x, wall))
            .choose(&mut rng);
        let prefer_side = side.is_some() && rng.random_bool(0.38);
        let mut fallback = None;
        let mut fit = |position: Vec3, yaw: f32| {
            o.position = position.with_y(self.floor_height(position.xz()) + height - control_y);
            o.yaw = yaw;
            mounted_clear_against(self, &o, structure)
                && approach_clear(self, &o, structure, door.center)
                && prefer_visible(self, &o, &mut fallback)
        };
        for use_return in [prefer_side, !prefer_side] {
            if use_return {
                let Some((frame, lo, hi)) = side else {
                    continue;
                };
                for _ in 0..4 {
                    let position =
                        frame.transform_point(Vec3::new(rng.random_range(lo..hi), 0., offset));
                    if fit(position, frame.rotation.to_euler(EulerRot::YXZ).0) {
                        self.objects.push(o);
                        return;
                    }
                }
            } else {
                // Cover both jambs, including the narrow strip before a sidelight.
                for (min, max) in [
                    (0.18, 0.95),
                    (0.15, 0.30),
                    (0.30, 0.54),
                    (0.54, 0.92),
                    (0.92, 1.33),
                ] {
                    for sign in [first, -first] {
                        let gap = rng.random_range(min..max);
                        let position =
                            door.center + Vec3::new(sign * (door.width * 0.5 + gap), 0., -offset);
                        if fit(position, PI) {
                            self.objects.push(o);
                            return;
                        }
                    }
                }
            }
        }
        self.objects.extend(fallback);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_controls_need_clear_floor_and_an_open_approach_from_the_door() {
        let room =
            IndoorManifest::generate_with_humans(467152, IndoorLayout::Restaurant, 0.32, 0, 0.)
                .unwrap();
        let o = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::FirePullStation)
            .unwrap();
        let entry = room.entry_door.as_ref().unwrap().center;
        let frame = o.transform();
        assert!((frame.rotation * Vec3::Z).x > 0.9);
        assert!(approach_clear(&room, o, &room.camera_obstacles(), entry));
        let stand = frame.transform_point(Vec3::Z * (o.size.z * 0.5 + 0.34));
        for point in [
            stand,
            stand.lerp((entry - Vec3::Z * 1.55).with_y(stand.y), 0.5),
        ] {
            let obstacle = [(point - Vec3::splat(0.08), point + Vec3::splat(0.08))];
            assert!(!approach_clear(&room, o, &obstacle, entry));
        }
    }
}
