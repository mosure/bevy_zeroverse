//! A low pot needs little wall length. Search a few local recesses when
//! length-weighted proposals keep landing on a bank of lockers or a doorway.
use super::*;

const SITES: usize = 6;
type Pocket = (Vec2, Vec2);

pub(super) fn nearby(
    room: &IndoorManifest,
    plant: &IndoorObject,
    r: &mut ChaCha8Rng,
) -> [Option<Pocket>; SITES] {
    let mut best = [None; SITES];
    let mut distance = [f32::INFINITY; SITES];
    let pos = plant.position.xz();
    let mut offer = |at: Vec2, axis| {
        let d = at.distance_squared(pos);
        if let Some(i) = distance.iter().position(|&limit| d < limit) {
            distance[i..].rotate_right(1);
            best[i..].rotate_right(1);
            distance[i] = d;
            best[i] = Some((at, axis));
        }
    };

    let (lo, hi) = plant.bounds();
    let half = (hi - lo).xz() * 0.5;
    // Unlike the primary draw, also consider ends where adjacent walls
    // turn away. Test the full footprint after selecting the shortlist.
    let mut recess = |a: Vec2, b: Vec2, gap: f32| {
        let length = a.distance(b);
        if length < half.min_element() * 2. {
            return;
        }
        let axis = (b - a) / length;
        let normal = axis.perp();
        let inset = half.dot(axis.abs()).min(length * 0.45);
        let along = (pos - a).dot(axis).clamp(inset, length - inset);
        let offset = along + (r.random::<f32>() * length - along) * 0.32;
        offer(
            a + axis * offset
                + normal * (half.dot(normal.abs()) + gap + r.random_range(0.01..0.16)),
            axis,
        );
    };
    if let Some(envelope) = &room.envelope {
        for (a, b) in polygon::edges(&envelope.footprint) {
            recess(a, b, plant.wall_clearance(room.generator_version));
        }
    }
    if let Some(program) = &room.program {
        for wall in &program.partitions {
            for (lo, hi) in wall.spans() {
                if hi <= lo {
                    continue;
                }
                let a = wall.position(lo, 0.).xz();
                let b = wall.position(hi, 0.).xz();
                let gap = wall.thickness * 0.5 + 0.19;
                if (b - a).perp_dot(pos - a) < 0. {
                    recess(b, a, gap);
                } else {
                    recess(a, b, gap);
                }
            }
        }
    }
    // Offer the two ends, never the frontage needed to use the furniture.
    for o in &room.objects {
        if o.neighbor
            || o.support.is_some()
            || !matches!(
                o.kind,
                ObjectKind::Bench
                    | ObjectKind::Bookcase
                    | ObjectKind::RoomDivider
                    | ObjectKind::Sofa
                    | ObjectKind::Cabinet
                    | ObjectKind::DisplayCase
                    | ObjectKind::Locker
            )
            || (o.position.y - plant.position.y).abs() >= 0.01
        {
            continue;
        }
        let x = (Quat::from_rotation_y(o.yaw) * Vec3::X).xz();
        let (s, c) = (plant.yaw - o.yaw).sin_cos();
        let width = plant.size.xz().dot(Vec2::new(c.abs(), s.abs())) * 0.5;
        let depth = plant.size.xz().dot(Vec2::new(s.abs(), c.abs())) * 0.5;
        for sign in [-1., 1.] {
            let at = o.position.xz()
                + x * (sign * (o.size.x * 0.5 + width + r.random_range(0.14..0.42)))
                + x.perp() * ((depth - o.size.z * 0.5).max(0.) + r.random_range(0.08..0.42));
            offer(at, x);
        }
    }
    best
}
