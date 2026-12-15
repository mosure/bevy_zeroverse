//! Portable kit follows the session. Class stations occupy the working floor;
//! spare balls stay together outside the playing area and its run-off.
use super::*;

pub(in crate::scene::procedural_indoor) fn class_mat(
    gym_use: Option<GymUse>,
    c: VolleyballCourt,
    o: &IndoorObject,
) -> bool {
    if gym_use != Some(GymUse::MatClass)
        || o.kind != ObjectKind::ExerciseMat
        || o.neighbor
        || !o.solid
        || o.support.is_some()
        || o.position.y.abs() > 0.002
        || !(0.004..=0.034).contains(&o.size.y)
        || !(0.56..=0.91).contains(&o.size.x)
        || !(1.61..=2.14).contains(&o.size.z)
    {
        return false;
    }
    let (lo, hi) = o.bounds();
    let half = Vec2::new(c.width, c.length) * 0.5 - 0.3;
    lo.xz().cmpge(c.world(-half)).all() && hi.xz().cmple(c.world(half)).all()
}

impl IndoorManifest {
    pub(super) fn gym_equipment(&mut self, c: VolleyballCourt, gym_use: GymUse) {
        let structure = PlacementStructure::new();
        if gym_use == GymUse::MatClass {
            let mut r = stream(self.seed, u64::from_le_bytes(*b"Gym Mats"));
            let rows = r.random_range(2..=4);
            let cols = r.random_range(2..=3);
            let facing = c.net_yaw() + if r.random_bool(0.5) { PI } else { 0. };
            let class_angle = facing + r.random_range(-0.14..0.14);
            let dx = ((c.width - 3.7) / (cols - 1) as f32).min(2.25);
            let dz = ((c.length - 4.6) / (rows - 1) as f32).min(3.25);
            let origin = Vec2::new(r.random_range(-0.36..0.36), r.random_range(-0.62..0.62));
            for row in 0..rows {
                let drift = r.random_range(-0.21..0.21);
                for col in 0..cols {
                    if r.random_bool(0.13) && (row > 1 || col != 0) {
                        continue;
                    }
                    let x = (col as f32 - 0.5 * (cols - 1) as f32) * dx
                        + drift
                        + r.random_range(-0.16..0.16);
                    let z =
                        (row as f32 - 0.5 * (rows - 1) as f32) * dz + r.random_range(-0.21..0.21);
                    let point = c.world(origin + Vec2::new(x, z));
                    let kind = ObjectKind::ExerciseMat;
                    let size = geometry::dimensions(kind, r.random());
                    let yaw = class_angle + r.random_range(-0.13..0.13);
                    let mat = self.floor_candidate(kind, point.extend(0.).xzy(), size, yaw, &mut r);
                    if class_mat(Some(gym_use), c, &mat)
                        && self.placement_clear_with_structure(&mat, 0.25, false, &structure)
                    {
                        self.objects.push(mat);
                    }
                }
            }
        }

        let mut r = stream(self.seed, u64::from_le_bytes(*b"GymBalls"));
        let chance = match gym_use {
            GymUse::BasketballPractice | GymUse::Volleyball => 0.9,
            GymUse::Multipurpose => 0.61,
            GymUse::MatClass => 0.28,
        };
        if !r.random_bool(chance) {
            return;
        }
        let kind = match gym_use {
            GymUse::Volleyball => ObjectKind::Volleyball,
            GymUse::BasketballPractice => ObjectKind::Basketball,
            _ if r.random_bool(0.5) => ObjectKind::Basketball,
            _ => ObjectKind::Volleyball,
        };
        let (lo, hi) = c.protected_bounds();
        let wanted = r.random_range(1..=3);
        let first_axis = r.random_range(0..2);
        let sign = if r.random_bool(0.5) { 1. } else { -1. };
        let mut left = wanted;
        for (axis, side) in [
            (first_axis, sign),
            (1 - first_axis, sign),
            (first_axis, -sign),
            (1 - first_axis, -sign),
        ] {
            let other = 1 - axis;
            let half = self.room_size.xz() * 0.5;
            let edge = if side > 0. { hi[axis] } else { -lo[axis] };
            if half[axis] - edge < 0.58 {
                continue;
            }
            let anchor = r.random_range(-0.77..0.77) * half[other];
            for i in 0..wanted + 1 {
                let mut point = Vec2::ZERO;
                point[axis] =
                    side * (edge + r.random_range(0.21..(half[axis] - edge - 0.23).min(1.5)));
                point[other] = anchor + i as f32 * 0.38 + r.random_range(-0.10..0.10);
                let size = geometry::dimensions(kind, r.random());
                let yaw = r.random_range(-PI..PI);
                let ball = self.floor_candidate(kind, point.extend(0.).xzy(), size, yaw, &mut r);
                if self.placement_clear_with_structure(&ball, 0.03, false, &structure) {
                    self.objects.push(ball);
                    left -= 1;
                    if left == 0 {
                        return;
                    }
                }
            }
        }
    }
}
