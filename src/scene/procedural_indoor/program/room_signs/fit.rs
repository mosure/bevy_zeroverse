use super::super::partition::{frontage, junctions::Junctions};
use super::*;
use crate::scene::procedural_indoor::{architecture::doors::DoorMechanism, layout::stream};
use rand::Rng;

struct Schedule {
    first: u16,
    reverse: bool,
    odd_on_negative_side: bool,
    size: Vec3,
    height: f32,
}

impl Schedule {
    fn sample(seed: u64) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"SuiteNos"));
        if !r.random_bool(0.84) {
            return None;
        }
        let h = r.random_range(0.105..0.166);
        Some(Self {
            first: if r.random_bool(0.74) {
                100 * r.random_range(1..=8)
            } else {
                10 * r.random_range(1..=8)
            },
            reverse: r.random_bool(0.5),
            size: Vec3::new(
                h * r.random_range(1.48..2.26),
                h,
                r.random_range(0.0032..0.011),
            ),
            height: r.random_range(1.37..1.61),
            odd_on_negative_side: r.random_bool(0.5),
        })
    }

    /// Number the architectural suites, including any with an omitted sign.
    /// Opposite sides use odd/even numbers; a single-loaded hall counts by one.
    fn number(&self, program: &IndoorProgram, zone: usize) -> u16 {
        let hall = &program.zones[0];
        let a = hallway::across(hall);
        let along = 1 - a;
        let left = |z: &super::super::Zone| z.max[a] <= hall.min[a] + 0.001;
        let room = &program.zones[zone];
        let side = left(room);
        let mut opposite = false;
        let mut rank = 0;
        for z in program.zones.iter().skip(1) {
            let precedes = if self.reverse {
                z.min[along] > room.min[along]
            } else {
                z.min[along] < room.min[along]
            };
            if left(z) != side {
                opposite = true;
            } else if precedes {
                rank += 1;
            }
        }
        self.first
            + if opposite {
                2 * rank + 1 + u16::from(side != self.odd_on_negative_side)
            } else {
                rank + 1
            }
    }
}

fn serves(program: &IndoorProgram, wall: &Partition, zone: usize) -> Option<f32> {
    let hall = program.zones.first()?;
    let room = program.zones.get(zone)?;
    let n = hallway::front_normal(hall, wall)?;
    let a = wall.axis;
    let boundary = if n > 0. { room.max[a] } else { room.min[a] };
    (zone != 0
        && wall.door.is_some()
        && (wall.coordinate - boundary).abs() < 0.001
        && (room.min[1 - a]..room.max[1 - a]).contains(&wall.door_center))
    .then_some(n)
}

/// Identify one continuous piece of plaster or glass under the entire plate.
/// The frontages use ten-millimetre glass set back inside the framing.
fn backing(
    wall: &Partition,
    joints: &Junctions,
    scene: &IndoorManifest,
    program: &IndoorProgram,
    along: f32,
    y: f32,
    size: Vec3,
) -> Option<(Mount, f32)> {
    let height = scene.room_size.y;
    let glazing = program
        .finishes
        .as_ref()
        .and_then(|f| f.interior_glazing.as_ref());
    let side = usize::from(along > wall.door_center);
    let (lo, hi) = wall.panel_spans()[side];
    let half = size.truncate() * 0.5 + Vec2::splat(0.012);
    if along - half.x < lo || along + half.x > hi || y - half.y <= 0. || y + half.y >= height {
        return None;
    }
    let glazed = wall.glazing_height(height);
    let top = wall.sill + glazed;
    if scene.generator_version >= frontage::INTRODUCED && glazed > 0.01 {
        let band = frontage::Band::fit(wall, (lo, hi), height, glazing, joints);
        let plate = Rect::from_center_size(Vec2::new(along, y), half * 2.);
        if plate.max.y < wall.sill - band.frame * 0.5 || plate.min.y > top + band.frame * 0.5 {
            return Some((Mount::Wall, wall.thickness * 0.5));
        }
        return band.supports(plate).then_some((
            Mount::Glass,
            super::super::partition::PANE_THICKNESS_M * 0.5,
        ));
    }
    let fw = glazing.map_or(0.035, |g| g.frame_width_m);
    if glazed <= 0.01 || y + half.y < wall.sill - fw * 0.5 || y - half.y > top + fw * 0.5 {
        return Some((Mount::Wall, wall.thickness * 0.5));
    }
    let pitch = (hi - lo) / ((hi - lo) / wall.mullion_pitch).ceil().max(1.);
    let bay = ((along - lo) / pitch).floor();
    if y - half.y > wall.sill + fw * 0.5
        && y + half.y < top - fw * 0.5
        && along - half.x > lo + bay * pitch + fw
        && along + half.x < lo + (bay + 1.) * pitch - fw
        && wall
            .transom_fraction
            .is_none_or(|t| (y - wall.sill - t * glazed).abs() > half.y + fw * 0.5)
    {
        return Some((
            Mount::Glass,
            super::super::partition::PANE_THICKNESS_M * 0.5,
        ));
    }
    None
}

fn clear(scene: &IndoorManifest, sign: &RoomSign) -> bool {
    let right = Vec3::Y.cross(sign.normal).abs();
    let half = right * (sign.size.x * 0.5 + 0.02) + Vec3::Y * (sign.size.y * 0.5 + 0.02);
    let front = sign.contact + sign.normal * (sign.size.z + 0.24);
    let lo = sign.contact.min(front) - half;
    let hi = sign.contact.max(front) + half;
    let overlaps = |(a, b): (Vec3, Vec3)| a.cmplt(hi).all() && b.cmpgt(lo).all();
    !scene.objects.iter().any(|o| overlaps(o.bounds()))
        && scene.envelope.as_ref().is_none_or(|e| {
            !e.pillars
                .iter()
                .any(|p| overlaps(p.obstacle_bounds(e, scene.room_size)))
        })
}

pub(super) fn sample(scene: &IndoorManifest) -> Vec<RoomSign> {
    let (Some(p), Some(schedule)) = (&scene.program, Schedule::sample(scene.seed)) else {
        return vec![];
    };
    let mut signs = Vec::new();
    for (partition, wall) in p.partitions.iter().enumerate() {
        let Some((zone, inward)) =
            (1..p.zones.len()).find_map(|z| serves(p, wall, z).map(|n| (z, n)))
        else {
            continue;
        };
        let mut r = stream(
            scene.seed,
            u64::from_le_bytes(*b"DoorMark") + partition as u64,
        );
        if !r.random_bool(0.94) || signs.len() == CAPACITY {
            continue;
        }
        let (wall, joints) = wall.fitted_to_junctions(&p.partitions, scene.generator_version);
        let door = wall.door.as_ref().unwrap();
        let side = if door.mechanism == DoorMechanism::Paired {
            if r.random_bool(0.5) {
                -1.
            } else {
                1.
            }
        } else {
            -door.handedness
        };
        let normal = if wall.axis == 0 { Vec3::X } else { Vec3::Z } * inward;
        let gap = r.random_range(0.12..0.23);
        let height = schedule.height + r.random_range(-0.025..0.025);
        let size = schedule.size;
        for face in [side, -side] {
            if face == door.handedness
                && matches!(
                    door.mechanism,
                    DoorMechanism::Sliding | DoorMechanism::Telescoping
                )
            {
                continue;
            }
            let along = wall.door_center + face * (wall.door_width * 0.5 + gap + size.x * 0.5);
            let at = wall.position(along, 0.) + normal * 0.24;
            let y = height + scene.floor_height(at.xz());
            let Some((mount, offset)) = backing(&wall, &joints, scene, p, along, y, size) else {
                continue;
            };
            let sign = RoomSign {
                partition,
                zone,
                number: schedule.number(p, zone),
                mount,
                normal,
                size,
                contact: wall.position(along, y) + normal * offset,
            };
            if clear(scene, &sign) {
                signs.push(sign);
                break;
            }
        }
    }
    signs
}

pub(super) fn valid(program: &IndoorProgram, scene: &IndoorManifest, s: &RoomSign) -> bool {
    let Some(wall) = program.partitions.get(s.partition) else {
        return false;
    };
    let Some(n) = serves(program, wall, s.zone) else {
        return false;
    };
    let Some(schedule) = Schedule::sample(scene.seed) else {
        return false;
    };
    let (wall, joints) = wall.fitted_to_junctions(&program.partitions, scene.generator_version);
    let normal = if wall.axis == 0 { Vec3::X } else { Vec3::Z } * n;
    if s.normal != normal
        || !s.contact.is_finite()
        || s.size != schedule.size
        || s.number != schedule.number(program, s.zone)
    {
        return false;
    }
    let along = s.contact.xz()[1 - wall.axis];
    let y = s.contact.y;
    let ledge = (along - wall.door_center).abs() - (wall.door_width + s.size.x) * 0.5;
    let installed_height = y - scene.floor_height((wall.position(along, 0.) + normal * 0.24).xz());
    let door = wall.door.as_ref().unwrap();
    let parked = matches!(
        door.mechanism,
        DoorMechanism::Sliding | DoorMechanism::Telescoping
    ) && (along - wall.door_center) * door.handedness > 0.;
    !parked
        && (0.119..=0.231).contains(&ledge)
        && (installed_height - schedule.height).abs() <= 0.026
        && backing(&wall, &joints, scene, program, along, y, s.size).is_some_and(|(m, d)| {
            m == s.mount && (s.contact - (wall.position(along, y) + normal * d)).length() < 0.0001
        })
        && clear(scene, s)
}
