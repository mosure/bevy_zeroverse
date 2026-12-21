//! Preserve a generated path and its exposure clock while fitting time
//! for starts, stops and changes of heading.
use super::*;
use crate::human_motion::POSE_HZ;

/// Author the waypoints once, before gestures, safety checks and export.
/// Playback and direct capture both consume this same route.
pub(in super::super) fn pace_route(take: &mut Take, stature: f32) {
    let Some(style) = take.walking_form.and_then(|form| form.carriage?.footwork) else {
        return;
    };
    let keys = &mut take.route;
    if keys.len() < 2 {
        return;
    }
    cue_bends(keys);
    let moving = |w: &[RouteKey]| w[0].distance_m < w[1].distance_m;
    let Some(first) = keys.windows(2).position(moving) else {
        return;
    };
    let end = keys.windows(2).rposition(moving).unwrap() + 1;
    let last = keys.last().unwrap().frame;
    let spare = keys[first].frame + last - keys[end].frame;
    if spare == 0 {
        return;
    }

    // A short bout needs both an advancing step and a gathering step.
    // Spend idle time at the ends of the capture, never shorten a pause
    // between two bouts, or accelerate an already occupied timeline.
    let mut spent = 0;
    let mut start = first;
    while start < end && spent < spare {
        let stop = keys[start..=end]
            .windows(2)
            .position(|w| !moving(w))
            .map_or(end, |n| start + n);
        if start < stop {
            let bout = &mut keys[start..=stop];
            let origin = bout[0].frame;
            let frames = bout[bout.len() - 1].frame - origin;
            let length = bout
                .windows(2)
                .map(|w| turn_cost(w[0], w[1], stature))
                .sum::<f32>();
            let pace = style.step_length(length * POSE_HZ / frames as f32, take.step_m, stature);
            let steps = (length / (0.305 * stature))
                .ceil()
                .max((length / pace - 0.15).round())
                + 1.;
            let needed = (steps * POSE_HZ / 2.35).ceil() as usize;
            let extra = needed.saturating_sub(frames).min(spare - spent).min(frames);
            if extra > 0 {
                for k in &mut bout[1..] {
                    k.frame += ((k.frame - origin) * extra + frames / 2) / frames;
                }
                for k in &mut keys[stop + 1..end + 1] {
                    k.frame += extra;
                }
                spent += extra;
            }
        }
        start = stop + 1;
    }
    if spent == 0 {
        return;
    }
    // Draw from lead-in and tail in proportion to their original lengths.
    let offset = (spent * keys[first].frame + spare / 2) / spare;
    for k in &mut keys[first..=end] {
        k.frame -= offset;
    }
    if end + 1 < keys.len() && keys[end].frame == last {
        keys.pop();
    }
    if first == 1 && keys[first].frame == 0 {
        keys.remove(0);
    }
}

/// Swept-floor navigation sometimes has to retain a sharp corner. The
/// corner heading bisects two segments. Interpolating that heading over
/// metres of straight travel would make the person step across their body.
/// Follow the tangent on the straight and turn close to the actual bend.
fn cue_bends(keys: &mut Vec<RouteKey>) {
    const MIN_TURN: f32 = 0.21;
    const TURN_SPEED: f32 = 2.15;
    let mut refined = Vec::new();
    let mut copied = 0;
    for (i, w) in keys.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let d = b.distance_m - a.distance_m;
        let length = b.frame - a.frame;
        if d < 0.24 || length < 7 {
            continue;
        }
        let v = a.position - b.position;
        let straight = v.x.atan2(v.y);
        let bend = |yaw: f32| ((yaw - straight + PI).rem_euclid(TAU) - PI).abs();
        let fa = bend(a.yaw);
        let fb = bend(b.yaw);
        let enter = |x: f32| {
            if x > 0.02 {
                ((x * POSE_HZ / TURN_SPEED).ceil() as usize).max(5)
            } else {
                0
            }
        };
        let (s, z) = (enter(fa), enter(fb));
        if fa.max(fb) <= MIN_TURN || s + z >= length {
            continue;
        }
        refined.extend_from_slice(&keys[copied..=i]);
        copied = i + 1;
        let mut add = |n: usize| {
            let f = n as f32 / length as f32;
            refined.push(RouteKey {
                frame: a.frame + n,
                distance_m: a.distance_m + d * f,
                position: a.position.lerp(b.position, f),
                yaw: straight,
            });
        };
        if fa > MIN_TURN {
            add(s);
        }
        if fb > MIN_TURN {
            add(length - z);
        }
    }
    if copied > 0 {
        refined.extend_from_slice(&keys[copied..]);
        *keys = refined;
    }
}

pub(super) fn turn_cost(a: RouteKey, b: RouteKey, stature: f32) -> f32 {
    let travel = b.distance_m - a.distance_m;
    let turn = ((b.yaw - a.yaw + PI).rem_euclid(TAU) - PI).abs() * stature * 0.505;
    travel.max(turn) + 0.1 * travel.min(turn)
}
