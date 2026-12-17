//! Botanical woodcuts and still life. Stems, leaf midribs and flowers
//! share nodes. A cut arrangement may be tied to a turned vessel.
use super::*;

pub(super) fn paint(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let vase = p.subject == FIRST + 3;
    let [ink, deep, air, red, paper] = p.composition.palette;
    let dark = r.random_bool(0.44);
    let (ground, light) = if dark { (ink, paper) } else { (paper, ink) };
    let table = r.random_range(126..236);
    let backdrop = mix(ground, air, r.random_range(0.04..0.51));
    wash(c, 0, N, ground, backdrop);
    let center = 22. + 212. * p.viewpoint;
    let foot = (table as f32 + r.random_range(10.0..61.)).min(251.);
    let head = (foot - r.random_range(55.0..112.) * unit.y).max(63.);
    let width = r.random_range(22.0..66.) * unit.x;
    let neck = width * r.random_range(0.28..0.94);
    if r.random_bool(0.54) {
        c.ellipse(
            [p.sun[0] * 256., p.sun[1] * 344.],
            (unit * r.random_range(47.0..130.)).to_array(),
            mix(ground, red, r.random_range(0.13..0.75)),
        );
    }
    if vase {
        // A curtain or a patch of light from a side window behind the
        // flowers. Lay the table over the field so the shadow stays on it.
        if r.random_bool(0.74) {
            let dx = r.random_range(-118..189);
            let frame = r.random_range(59..201);
            let top = r.random_range(-120..56);
            let height = r.random_range(105..248);
            let pane = mix(
                ground,
                if dark { air } else { deep },
                r.random_range(0.15..0.82),
            );
            c.rect(dx, top, frame, height, pane);
            let divisions = r.random_range(1..=5);
            for i in 1..divisions {
                c.rect(
                    dx + frame * i / divisions,
                    top,
                    r.random_range(2..11),
                    height,
                    ground,
                );
            }
        }
        let top = mix(
            deep,
            if dark { red } else { ground },
            r.random_range(0.16..0.9),
        );
        let a = Vec2::new(0., table as f32);
        let b = Vec2::new(
            256.,
            table as f32 - f32::min(foot - table as f32 - 2., r.random_range(-9.0..48.)),
        );
        path(c, [a, b, Vec2::splat(256.), Vec2::new(0., 256.)], top);
        if r.random_bool(0.49) {
            let x = r.random_range(0.16..0.84);
            let start = a.lerp(b, x);
            let end = Vec2::new(start.x + r.random_range(-124.0..133.), 256.);
            let w = Vec2::X * r.random_range(14.0..75.);
            path(
                c,
                [start - w, start + w, end + w * 1.7, end - w * 1.7],
                mix(paper, air, 0.39),
            );
            stroke(c, start - w * 0.8, end - w * 1.36, 2, top);
        }
        c.ellipse(
            [center + width * 0.42, foot + 1.],
            [width * 1.28, 6.],
            mix(top, ink, 0.51),
        );
    }
    let k = if vase {
        r.random_range(5..=13)
    } else {
        r.random_range(6..=14)
    };
    let fern = r.random_bool(0.36);
    let bloom = r.random_range(0.16..0.87);
    let side = if r.random_bool(0.5) { -1. } else { 1. };
    for j in 0..k {
        let rank = j as f32 / k as f32;
        let x = if vase {
            center + neck * r.random_range(-0.64..0.64)
        } else {
            r.random_range(-28.0..278.)
        };
        let base = if vase { head + 8. } else { 278. };
        let y = if vase {
            r.random_range(8.0..head - 12.)
        } else {
            r.random_range(-64.0..153.)
        };
        let from = Vec2::new(x, base);
        let drift = if vase {
            r.random_range(18.0..248.) - x
        } else {
            r.random_range(-173.0..137.)
        };
        let size = if vase {
            r.random_range(7.0..29.)
        } else {
            r.random_range(24.0..64.)
        };
        let to = Vec2::new(x + drift, y);
        let arch = r.random_range(0.04..0.41);
        let point = |t: f32| {
            let offset = Vec2::new(0.40 * drift + side * 29., 0.25 * (y - base));
            from.lerp(to, t) + offset * (arch * 4. * t * (1. - t))
        };
        let trim = if r.random_bool(0.6) { light } else { red };
        let accent = if r.random_bool(0.79) { deep } else { trim };
        let stock = mix(mix(air, accent, rank), ground, r.random_range(0.07..0.48));
        let end = if dark {
            mix(stock, paper, 0.62)
        } else {
            mix(stock, ink, 0.31)
        };
        let count: usize = if fern {
            r.random_range(12..=21)
        } else {
            r.random_range(4..=10)
        };
        let w = if fern {
            r.random_range(0.07..0.20)
        } else {
            r.random_range(0.19..0.46)
        };
        let mut start = from;
        let lean = r.random_range(0.20..0.81);
        for i in 1..=count {
            let t = i as f32 / count as f32;
            let node = point(t);
            let tangent = ((node - start) / unit).normalize_or(Vec2::NEG_Y);
            stroke(c, start, node, if !vase && t < 0.62 { 2 } else { 1 }, end);
            start = node;
            let signs = if fern { 2 } else { 1 };
            for hand in 0..signs {
                let dir = if (i + hand) % 2 == 0 { 1. } else { -1. };
                let length = size * (1.14 - t * t * 0.56) * r.random_range(0.62..1.28);
                let along =
                    (tangent * lean + dir * tangent.perp() * (1. - t * 0.61)).normalize() * length;
                let v = along * unit;
                let center = node + v * 0.46;
                let edge = along.perp() * w * unit;
                let tint = mix(stock, air, r.random_range(0.03..0.64));
                let bent = node + v + edge * r.random_range(-0.91..0.62);
                for (sign, ink) in [(1., stock), (-1., tint)] {
                    let a = edge * sign;
                    path(
                        c,
                        [
                            node,
                            node + 0.14 * v + 0.69 * a,
                            center + a,
                            center + 0.30 * v + 0.61 * a,
                            bent,
                            center,
                        ],
                        ink,
                    );
                }
                stroke(c, node, center, 1, end);
                if length * w > 7. {
                    for m in 1..=3 {
                        let begin = node + v * (m as f32 * 0.15);
                        for s in [-1., 1.] {
                            stroke(
                                c,
                                begin,
                                begin + v * 0.17 + edge * s * 0.71,
                                1,
                                mix(tint, end, 0.56),
                            );
                        }
                    }
                }
            }
        }
        if r.random_bool(bloom) {
            let diameter = r.random_range(14.0..45.);
            let pigment = if r.random_bool(0.68) { red } else { light };
            petals(c, to, unit * (diameter * 0.5), pigment, ground, r);
        }
    }
    if vase {
        let body = if r.random_bool(0.63) { red } else { air };
        let belly = r.random_range(0.28..0.78);
        let angular = r.random_range(0.22..1.47);
        let period = r.random_range(8..32);
        let draw = r.random_bool(0.62);
        let mark = if dark { paper } else { ink };
        let y0 = head as i32;
        for y in y0..foot as i32 {
            let t = (y - y0) as f32 / (foot - y0 as f32);
            let z = if t < belly {
                t / belly
            } else {
                (1. - t) / (1. - belly)
            };
            let a = if t < belly { neck } else { width * 0.68 };
            let w = (a + (width - a) * (z * PI * 0.5).sin().powf(angular)) as i32;
            let tone = if draw && (y - y0) % period < 3 {
                mark
            } else {
                body
            };
            let edge = if side < 0. { 0 } else { w * 3 / 2 };
            c.rect(center as i32 - w, y, w * 2, 1, tone);
            c.rect(center as i32 - w + edge, y, w / 2, 1, mix(tone, ink, 0.39));
        }
        c.rect((center - neck) as i32, y0, (2. * neck) as i32, 3, mark);
        if r.random_bool(0.57) {
            // Fruit of different sizes sits on the same cloth. Use a
            // little overlap and a row of shadows rather than a grid.
            let sign = if center < 128. { 1. } else { -1. };
            let mut x = center + sign * width * 0.82;
            let n = r.random_range(1..5);
            for i in 0..n {
                let size = r.random_range(10.0..35.);
                let radius = unit * size;
                x += sign * radius.x * r.random_range(0.57..1.86);
                let v = Vec2::new(x, (foot + (i as f32 + 1.) * 7.).min(260.) - radius.y);
                let tone = mix(red, paper, r.random_range(0.05..0.56));
                c.ellipse(
                    [x + radius.x * 0.53, v.y + radius.y],
                    [radius.x * 1.34, 3.],
                    deep,
                );
                c.ellipse(v.to_array(), radius.to_array(), mix(ink, tone, 0.51));
                c.ellipse(
                    (v - radius * 0.125).to_array(),
                    (radius * 0.86).to_array(),
                    tone,
                );
                let stalk = v - Vec2::Y * radius.y;
                stroke(c, stalk + Vec2::Y * 2., stalk - radius * 0.39, 2, ink);
            }
        }
    }
}

fn petals(
    c: &mut Drawing<'_>,
    at: Vec2,
    radius: Vec2,
    pigment: Ink,
    ground: Ink,
    r: &mut impl Rng,
) {
    let count = r.random_range(4..=13);
    let phase = r.random_range(-PI..PI);
    for i in 0..count {
        let u = Vec2::from_angle(phase + i as f32 * TAU / count as f32);
        let along = u * r.random_range(0.69..1.12);
        let a = along * radius;
        let b = along.perp() * (1.74 / count as f32) * radius;
        let tone = mix(pigment, ground, r.random_range(0.05..0.42));
        path(
            c,
            [
                at,
                at + 0.56 * a - b,
                at + a - b * 0.73,
                at + a * 1.15,
                at + a + b * 0.51,
                at + a * 0.61 + b,
            ],
            tone,
        );
    }
    c.ellipse(at.to_array(), (radius * 0.28).to_array(), ground);
    c.ellipse(at.to_array(), (radius * 0.14).to_array(), pigment);
}
