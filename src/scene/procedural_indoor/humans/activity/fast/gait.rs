//! Foot plants are positions along the room route. The supporting foot holds
//! its point and yaw through a turn; the swinging foot lands on the next plant.
use super::*;
mod balance;
mod footwork;
mod pace;
mod sole;
mod steps;
mod timing;
pub use balance::WalkingBalance;
pub use footwork::Footwork;
pub(super) use pace::FittedSwing;
pub use pace::PaceResponse;
pub(super) use steps::Walk;
pub use steps::{StrideResponse, WalkingCarriage, WalkingForm};
pub(super) use timing::pace_route;
pub(super) struct Gait {
    pub root: Vec3,
    pub yaw: Quat,
    pub gaze_yaw: f32,
    pub feet: [(Vec3, Quat); 2],
    pub phase: f32,
    pub engagement: f32,
    pub arm_swing: f32,
    pub pause_gesture: f32,
    pub transfer: Vec2,
}
fn yaw_lerp(a: f32, b: f32, t: f32) -> f32 {
    a + ((b - a + PI).rem_euclid(TAU) - PI) * t
}
pub(super) fn at(route: &[RouteKey], x: f32, axis: impl Fn(&RouteKey) -> f32) -> (Vec2, f32, f32) {
    let i = route
        .partition_point(|k| axis(k) < x)
        .clamp(1, route.len() - 1);
    let (a, b) = (route[i - 1], route[i]);
    let t = ((x - axis(&a)) / (axis(&b) - axis(&a)).max(1e-7)).clamp(0., 1.);
    (
        a.position.lerp(b.position, t),
        yaw_lerp(a.yaw, b.yaw, t),
        a.distance_m + (b.distance_m - a.distance_m) * t,
    )
}
fn sightline(take: &Take, frame: usize, yaw: f32) -> f32 {
    if take.gaze_lead_seconds <= 0. {
        return 0.;
    }
    let (_, next_yaw, _) = at(
        &take.route,
        frame as f32 + 20. * take.gaze_lead_seconds,
        |k| k.frame as f32,
    );
    ((next_yaw - yaw + PI).rem_euclid(TAU) - PI).clamp(-0.55, 0.55)
}
/// Right-hand keys of stationary segments in older route-based walking clips.
/// Distances and frame indices retain their serialized values.
pub(super) fn hold_ends(route: &[RouteKey]) -> Vec<usize> {
    route
        .windows(2)
        .enumerate()
        .filter_map(|(i, p)| (p[0].distance_m == p[1].distance_m).then_some(i + 1))
        .collect()
}

fn moving_interval(
    holds: &[usize],
    segment: usize,
    last: usize,
) -> std::ops::RangeInclusive<usize> {
    let i = holds.partition_point(|&right| right < segment);
    let start = i.checked_sub(1).map_or(0, |i| holds[i]);
    let end = holds.get(i).map_or(last, |right| right - 1);
    start..=end
}

#[cfg(test)]
#[test]
fn indexed_walking_intervals_preserve_stops_at_both_ends_and_consecutive_holds() {
    for mask in 0..256 {
        let mut distance = 0.;
        let route: Vec<_> = (0..=8)
            .map(|frame| {
                if frame > 0 && mask & (1 << (frame - 1)) == 0 {
                    distance += 0.25;
                }
                RouteKey {
                    frame,
                    position: Vec2::X * distance,
                    yaw: 0.,
                    distance_m: distance,
                }
            })
            .collect();
        let holds = hold_ends(&route);
        for segment in 1..route.len() {
            if route[segment - 1].distance_m == route[segment].distance_m {
                assert!(holds.contains(&segment));
                continue;
            }
            let start = (1..segment)
                .rev()
                .find(|&i| route[i - 1].distance_m == route[i].distance_m)
                .unwrap_or(0);
            let end = (segment..8)
                .find(|&i| route[i].distance_m == route[i + 1].distance_m)
                .unwrap_or(8);
            assert_eq!(moving_interval(&holds, segment, 8), start..=end);
        }
    }
}

pub(super) fn sample(
    take: &Take,
    h: &IndoorHuman,
    j: &[Vec3; 21],
    frame: usize,
    holds: &[usize],
) -> Gait {
    let all = &take.route;
    let segment = all
        .partition_point(|k| k.frame < frame)
        .clamp(1, all.len() - 1);
    let (p, yaw, d) = at(all, frame as f32, |k| k.frame as f32);
    let gaze_yaw = sightline(take, frame, yaw);
    let inverse = Quat::from_rotation_y(-h.yaw);
    let local = |p: Vec2| inverse * (Vec3::new(p.x, 0., p.y) - h.position.with_y(0.));
    let plant = |p: Vec2, y: f32, i: usize| {
        let foot = j[15 + 4 * i];
        let side = if i == 0 { -1. } else { 1. };
        let rot = Quat::from_rotation_y(y - h.yaw);
        (
            local(p) + rot * Vec3::new(side * foot.x.abs().clamp(0.075, 0.155), foot.y, 0.),
            rot,
        )
    };
    // Split the cadence at each hold. Both feet finish their stride at the
    // pause and remain planted even if the clip rests midway around a corner.
    if all[segment - 1].distance_m == all[segment].distance_m {
        return Gait {
            root: local(p),
            yaw: Quat::from_rotation_y(yaw - h.yaw),
            gaze_yaw,
            feet: std::array::from_fn(|i| plant(p, yaw, i)),
            phase: 0.,
            engagement: 0.,
            arm_swing: 0.,
            transfer: Vec2::ZERO,
            pause_gesture: {
                let a = all[segment - 1].frame;
                let b = all[segment].frame;
                (PI * (frame - a) as f32 / (b - a) as f32).sin().powi(2)
            },
        };
    }
    let route = &all[moving_interval(holds, segment, all.len() - 1)];
    let offset = route[0].distance_m;
    let total = route.last().unwrap().distance_m - offset;
    let count = (total / take.step_m).ceil().max(2.);
    let step = total / count;
    let u = ((d - offset) / step).clamp(0., count);
    let k = (u.floor() as usize).min(count as usize - 1);
    let f = u - k as f32;
    let swing_side = (k + usize::from(take.lead > 0.)) % 2;
    let anchor = |n: i32, i: usize| {
        let d = if n < 0 {
            0.
        } else if n as f32 >= count - 2. {
            total
        } else {
            ((n as f32 + 1.45) * step).min(total)
        };
        let (p, y, _) = at(route, d + offset, |k| k.distance_m);
        plant(p, y, i)
    };
    let feet = std::array::from_fn(|i| {
        if i != swing_side {
            return anchor(k as i32 - 1, i);
        }
        let (a, qa) = anchor(k as i32 - 2, i);
        let (b, qb) = anchor(k as i32, i);
        let s = ((f - 0.08) / 0.84).clamp(0., 1.);
        let ease = s * s * (3. - 2. * s);
        let lift = (PI * s).sin().powi(2) * h.stature * (0.029 + 0.018 * take.amplitude);
        (a.lerp(b, ease) + Vec3::Y * lift, qa.slerp(qb, ease))
    });
    let phase = (u + usize::from(take.lead > 0.) as f32) * PI;
    Gait {
        root: local(p),
        yaw: Quat::from_rotation_y(yaw - h.yaw),
        gaze_yaw,
        feet,
        phase,
        engagement: 0.,
        // During heel strike the opposite arm leads. Ease from and to the
        // neutral double-support pose at each end of the walking bout.
        arm_swing: phase.cos() * u.min(count - u).clamp(0., 1.),
        transfer: Vec2::ZERO,
        pause_gesture: 0.,
    }
}
