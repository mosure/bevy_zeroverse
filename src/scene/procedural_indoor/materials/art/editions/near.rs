//! Foreground boughs are cut from the darkest plate. Shorter twigs
//! branch from the visible wood, carrying spring blossom or broad leaves.
use super::*;

pub(super) fn bough(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [ink, deep, air, spot, light] = p.composition.palette;
    let twig = if r.random_bool(0.22) {
        mix(ink, light, 0.78)
    } else {
        ink
    };
    let spring = r.random_bool(0.49);
    let bright = if spring || r.random_bool(0.33) {
        spot
    } else {
        deep
    };
    let side = if r.random_bool(0.5) { 1. } else { -1. };
    let up = if r.random_bool(0.51) { 1. } else { -1. };
    let mut from = Vec2::new(128. - side * 150., 128. - up * r.random_range(35.0..115.));
    let angle = Vec2::new(side, up * r.random_range(0.21..1.55)).normalize();
    let lean = r.random_range(-0.41..0.34);
    let nodes = r.random_range(5..=11);
    let reach = r.random_range(130.0..265.) / nodes as f32;
    let fall = r.random_bool(0.41);
    let width = r.random_range(0.65..1.64);
    for i in 0..nodes {
        let t = i as f32 / nodes as f32;
        let dir = angle.rotate(Vec2::from_angle(lean * t + r.random_range(-0.34..0.29)));
        let bend = from + reach * dir;
        stroke(c, from, bend, (width * (9. - 7.8 * t)).ceil() as i32, twig);
        let mut start = bend;
        let sign = if i % 2 == 0 { -1. } else { 1. };
        let mut stem = dir.rotate(Vec2::from_angle(sign * r.random_range(0.4..1.46)));
        for k in 0..r.random_range(2..=6) {
            let end = start + stem * r.random_range(11.0..25.);
            stroke(c, start, end, if k < 2 { 3 } else { 1 }, twig);
            let n = if spring {
                r.random_range(2..=6)
            } else {
                r.random_range(1..4)
            };
            for j in 0..n {
                let x = start.lerp(end, r.random_range(0.14..1.));
                let v = if spring {
                    r.random_range(0.0..TAU)
                } else {
                    (if j % 2 == 0 { -1. } else { 1. }) * r.random_range(0.37..1.43)
                };
                let u = stem.rotate(Vec2::from_angle(v));
                let tint = if fall && r.random_bool(0.6) {
                    spot
                } else {
                    air
                };
                let paint = mix(bright, tint, r.random_range(0.13..0.94));
                if spring {
                    let at = x + unit * u * r.random_range(2.0..8.);
                    let size = r.random_range(2.9..8.4);
                    let shade = mix(paint, light, r.random_range(0.05..0.89));
                    c.ellipse(at.to_array(), (unit * size).to_array(), shade);
                    c.ellipse(at.to_array(), (unit * size * 0.31).to_array(), deep);
                } else {
                    let a = u * unit * r.random_range(11.0..33.);
                    let b = u.perp() * unit * r.random_range(2.0..9.);
                    let m = x + a * 0.47;
                    path(c, [x, m + b, x + a, m - b], paint);
                    path(c, [x, m - b, x + a], mix(paint, ink, 0.41));
                }
            }
            start = end;
            stem = stem.rotate(Vec2::from_angle(r.random_range(-0.49..0.33)));
        }
        from = bend;
    }
}
