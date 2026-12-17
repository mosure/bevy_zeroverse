//! Shorebird prints. A flock shares a heading but changes wing phase,
//! scale and value with distance. The foreground can overlap the sun.
use super::*;
mod shore;

pub(super) fn paint(
    c: &mut Drawing<'_>,
    p: &ArtProgram,
    unit: Vec2,
    r: &mut rand_chacha::ChaCha8Rng,
) {
    let [ink, deep, air, red, paper] = p.composition.palette;
    let dusk = r.random_bool(0.36);
    let paper_sky = r.random_bool(0.47);
    let high = if dusk {
        ink
    } else if paper_sky {
        paper
    } else {
        air
    };
    let low = if dusk {
        air
    } else {
        mix(paper, red, r.random_range(0.12..0.66))
    };
    let sky_only = r.random_bool(0.33);
    let horizon = if sky_only {
        N
    } else {
        (72. + p.horizon * 206.) as i32
    };
    wash(c, 0, horizon, high, low);
    let sun = Vec2::new(256. * p.sun[0], 29. + p.sun[1] * 311.);
    let radius = r.random_range(31.0..104.);
    let disc = if dusk || !paper_sky && r.random_bool(0.75) {
        paper
    } else {
        red
    };
    let clear = r.random_bool(if dusk { 0.83 } else { 0.56 });
    if clear {
        c.ellipse_clipped(
            sun.to_array(),
            (radius * unit).to_array(),
            disc,
            [0, 0, N, horizon],
        );
    }
    for _ in 0..r.random_range(4..=21) {
        let u = r.random_range(0..N);
        let y = r.random_range(12..horizon);
        let tone = mix(low, high, r.random_range(0.02..0.98));
        let span = r.random_range(12.0..116.);
        let slope = r.random_range(-0.03..0.03);
        let point = |x: f32, dy| Vec2::new(u as f32 + span * x, y as f32 + dy + slope * x * span);
        path(
            c,
            [
                point(-0.61, 0.),
                point(0., -r.random_range(0.7..5.)),
                point(0.7, 0.),
                point(-0.1, 1.),
            ],
            tone,
        );
    }
    let coast = !sky_only && r.random_bool(0.62);
    let dark = if dusk { deep } else { ink };
    wash(c, horizon, N, if coast { air } else { deep }, dark);
    if coast {
        for _ in 0..r.random_range(52..=160) {
            let x = r.random_range(-21..N);
            let y = r.random_range(horizon..N);
            let width = r.random_range(3..=31);
            let glint = (x as f32 + 0.5 * width as f32 - sun.x).abs()
                < radius * unit.x * r.random_range(0.22..0.86);
            c.rect(
                x,
                y,
                width,
                r.random_range(1..=3),
                if glint && clear {
                    disc
                } else {
                    mix(ink, paper, r.random_range(0.14..0.62))
                },
            );
        }
    }
    if coast && r.random_bool(0.68) {
        shore::headland(c, p, horizon, r);
    } else if !sky_only && !coast && r.random_bool(0.85) {
        shore::channel(c, p, horizon, r);
    }
    // Marsh grass up one or both sides.
    let bank = if p.viewpoint > 0.5 { 1. } else { -1. };
    let banks = if sky_only || coast && r.random_bool(0.39) {
        0
    } else {
        r.random_range(1..=6)
    };
    for i in 0..banks {
        let side = if i == 0 || r.random_bool(0.65) {
            bank
        } else {
            -bank
        };
        let center = 128. + side * r.random_range(44.0..149.);
        let h = r.random_range(21.0..125.);
        let tone = if i % 2 == 0 {
            ink
        } else {
            mix(ink, air, r.random_range(0.08..0.48))
        };
        for _ in 0..r.random_range(7..=25) {
            let from = Vec2::new(center + r.random_range(-16.0..16.), 258.);
            let to = from + Vec2::new(r.random_range(-47.0..47.), -h * r.random_range(0.32..1.17));
            let bend = from.lerp(to, 0.62) + Vec2::X * r.random_range(-8.0..8.);
            let off = Vec2::X * r.random_range(1.0..4.);
            path(
                c,
                [
                    from - off,
                    bend - off * 0.52,
                    to,
                    bend + off * 0.43,
                    from + off,
                ],
                tone,
            );
            if r.random_bool(0.31) {
                let tip = to + (to - bend) * 0.54;
                stroke(c, to, tip, r.random_range(2..=5), tone);
            }
        }
    }
    if r.random_bool(if sky_only { 0.87 } else { 0.35 }) {
        near::bough(c, p, unit, r);
    }
    let east = if r.random_bool(0.5) { 1. } else { -1. };
    let focal = Vec2::new(
        25. + p.viewpoint * 206.,
        horizon as f32 * r.random_range(0.29..0.88),
    );
    let turn = r.random_range(-0.57..0.51);
    let route = Vec2::from_angle(turn);
    let swift = r.random_bool(0.46);
    let count = r.random_range(2..=21);
    let formation = r.random_bool(0.34);
    let reach = r.random_range(0.23..0.68);
    let mut flock = |at: Vec2, span: f32, alpha: f32, r: &mut rand_chacha::ChaCha8Rng| {
        let roll: f32 = r.random_range(-0.28..0.28);
        let forward = route.rotate(Vec2::from_angle(roll));
        // A headland or the printed disc can be a different value from the
        // surrounding sky. Read the actual plate under the bird, including
        // foreground foliage. The palette provides a light and a dark ink.
        let [a, b, d] = c.color_at(at.x.clamp(0., 255.) as i32, at.y.clamp(0., 255.) as i32);
        let light = (u32::from(a) + 2 * u32::from(b) + u32::from(d)) < 468;
        let shade = if light { paper } else { ink };
        let body = mix(shade, low, alpha);
        let back = mix(
            body,
            if light { deep } else { air },
            r.random_range(0.11..0.64),
        );
        let wing = r.random_range(0.48..1.32);
        let sweep = r.random_range(0.14..0.62);
        let q = |x: f32, y: f32| at + unit * forward.rotate(Vec2::new(east * x, y)) * span;
        if swift {
            path(
                c,
                [
                    q(-0.29, 0.),
                    q(-0.87, -0.20),
                    q(-0.52, 0.01),
                    q(-0.88, 0.23),
                    q(-0.15, 0.04),
                ],
                body,
            );
        } else {
            path(
                c,
                [
                    q(-0.27, -0.02),
                    q(-0.6, -0.15),
                    q(-0.63, 0.02),
                    q(-0.58, 0.17),
                    q(-0.15, 0.05),
                ],
                body,
            );
        }
        path(
            c,
            [
                q(-0.23, 0.04),
                q(-0.34, -0.41 * wing),
                q(-sweep - 0.29, -wing),
                q(-sweep * 0.22, -0.69 * wing),
                q(0.16, -0.03),
            ],
            back,
        );
        path(
            c,
            [
                q(-0.42, 0.),
                q(0.02, -0.12),
                q(0.31, -0.10),
                q(0.38, -0.05),
                q(0.65, 0.),
                q(0.35, 0.03),
                q(0.02, 0.15),
            ],
            body,
        );
        let level = if r.random_bool(0.65) { -1. } else { 1. };
        let wing = r.random_range(0.33..1.16) * level;
        let sweep = if swift { sweep + 0.21 } else { sweep };
        path(
            c,
            [
                q(0.11, 0.),
                q(0.19, 0.38 * wing),
                q(-sweep * 0.31, 0.71 * wing),
                q(-sweep, wing),
                q(-0.18, 0.54 * wing),
                q(-0.22, 0.24 * wing),
                q(-0.27, 0.02),
            ],
            body,
        );
    };
    for i in 0..count {
        let (travel, delta) = if formation {
            let t = (1 + i / 2) as f32;
            let side = if i % 2 == 0 { 1. } else { -1. };
            let distance = 33. + t * 21.;
            (
                -east * distance + r.random_range(-7.0..7.),
                side * distance * reach + r.random_range(-8.0..8.),
            )
        } else {
            (r.random_range(-188.0..188.), r.random_range(-59.0..53.))
        };
        let at = focal + route * travel + route.perp() * delta;
        if (at - focal).length() > 41. {
            flock(at, r.random_range(7.0..29.), r.random_range(0.06..0.37), r);
        }
    }
    flock(focal, r.random_range(39.0..91.), 0., r);
}
