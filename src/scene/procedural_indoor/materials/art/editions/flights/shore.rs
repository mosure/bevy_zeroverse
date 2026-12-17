//! A headland can conceal part of a waterline. In wetlands a channel
//! narrows into the distance. Both leave some open ground for the flock.
use super::*;

pub(super) fn headland(c: &mut Drawing<'_>, p: &ArtProgram, horizon: i32, r: &mut impl Rng) {
    let [ink, deep, air, _, paper] = p.composition.palette;
    let side = if r.random_bool(0.5) { 1. } else { -1. };
    let horizon = horizon as f32;
    let crags = r.random_bool(0.47);
    let main = r.random_range(0.34..0.94);
    let depth = r.random_range(0.07..0.49);
    let tint = mix(air, paper, r.random_range(0.12..0.45));
    for i in 0..r.random_range(1..=3) {
        let t = i as f32;
        let peak = horizon * r.random_range(0.25..0.93);
        let foot = horizon + (256. - horizon) * (depth + t * 0.17);
        let along = if i == 0 {
            main
        } else {
            r.random_range(0.22..0.71)
        };
        let origin = if i == 1 { -side } else { side };
        let edge = |t: f32| 128. + origin * (256. * along * t - 129.);
        let height = |t: f32| {
            let drop = if crags { t * t * t * t } else { t };
            foot - peak * (1. - drop)
        };
        let rock = mix(deep, ink, t * 0.4);
        let face = mix(rock, tint, r.random_range(0.15..0.64) / (t + 1.));
        let mut y = height(0.);
        let mut x = edge(0.);
        let bands = r.random_range(9..=33);
        for j in 1..=bands {
            let k = j as f32 / bands as f32;
            let ripple = r.random_range(-0.09..0.09) * (1. - k);
            let top = (height(k) + peak * ripple).min(foot);
            let next = edge(k);
            let patch = mix(face, rock, r.random_range(0.0..0.28));
            let base = Vec2::new(x, foot);
            let end = Vec2::new(next, foot);
            let a = Vec2::new(x, y);
            let b = Vec2::new(next, top);
            path(c, [base, a, b, end], patch);
            if crags || r.random_bool(0.23) {
                path(c, [base, a, b.lerp(end, r.random_range(0.08..0.95))], rock);
            }
            if r.random_bool(0.67) {
                let line = mix(air, rock, r.random_range(0.28..0.84));
                let drop = r.random_range(1..=14);
                c.rect(
                    x.min(next) as i32,
                    foot as i32 + drop,
                    (x - next).abs() as i32 + 3,
                    2,
                    line,
                );
            }
            x = next;
            y = top;
        }
    }
}

pub(super) fn channel(c: &mut Drawing<'_>, p: &ArtProgram, horizon: i32, r: &mut impl Rng) {
    let [ink, deep, air, red, paper] = p.composition.palette;
    let start = r.random_range(37.0..219.);
    let bend = r.random_range(0.43..1.47) * TAU;
    let reach = r.random_range(32.0..101.);
    let turn = r.random_range(-PI..PI);
    let opening = r.random_range(18.0..125.);
    let sun = mix(paper, red, r.random_range(0.06..0.38));
    let far = mix(air, paper, r.random_range(0.04..0.65));
    let near = mix(deep, ink, r.random_range(0.04..0.89));
    let reflection = if r.random_bool(0.52) { sun } else { air };
    // Short strokes fall entirely in the ribbon of reflected sky.
    for y in horizon..N {
        let t = (y - horizon) as f32 / (N - horizon) as f32;
        let center = start + reach * t.sqrt() * (turn + t * bend).sin();
        let w = (1. + opening * t * t) * (1. + r.random_range(-0.11..0.11));
        let left = (center - w).round() as i32;
        let count = (w * 2.).round() as i32;
        let fill = mix(far, near, t);
        let water = mix(reflection, fill, r.random_range(0.0..0.42));
        c.rect(left, y, count, 1, water);
        if count >= 8 && r.random_bool(0.44) {
            let length = r.random_range(3..count);
            let x = left + r.random_range(0..=count - length);
            c.rect(x, y, length, 1, mix(sun, paper, t));
        }
    }
}
