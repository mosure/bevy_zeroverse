//! Cut-paper assemblages. Interleaving curved bands and fragments of
//! architectural elevations leave the ground visible through the print.
use super::*;

pub(super) fn paint(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let mut inks = p.composition.palette;
    if r.random_bool(0.36) {
        inks.swap(0, 4);
    }
    let [dark, deep, air, spot, light] = inks;
    wash(c, 0, N, light, mix(air, light, r.random_range(0.53..0.97)));
    if p.subject == FIRST + 4 {
        let center = Vec2::from_array(p.composition.focal) * 156. + Vec2::splat(50.);
        let rot = Vec2::from_angle(p.composition.rotation);
        let mut pos = center - rot * 127.;
        let n = r.random_range(2..=7);
        for layer in 0..n {
            let width = r.random_range(18.0..118.);
            let radius = r.random_range(37.0..176.);
            let mut pivot = pos + rot.perp() * r.random_range(-122.0..126.);
            let phase = r.random_range(-PI..PI);
            let turn = r.random_range(0.25..1.75) * PI;
            let colors = [dark, spot, deep, light, air];
            let base = r.random_range(0..5);
            let count = if layer == 0 { 1 } else { r.random_range(1..=5) };
            let band = width / count as f32;
            for i in 0..count {
                let outer = radius + width - i as f32 * band;
                let inner = outer - band * r.random_range(0.68..1.);
                let point = |j: usize, d: f32| {
                    pivot + Vec2::from_angle(phase + turn * (j as f32 / 34.)) * d * unit
                };
                let strip: [Vec2; 70] = std::array::from_fn(|j| {
                    if j < 35 {
                        point(j, outer)
                    } else {
                        point(69 - j, inner)
                    }
                });
                path(c, strip, colors[(base + i) % 5]);
            }
            if r.random_bool(0.68) {
                pivot += rot * 0.41 * radius;
                c.ellipse(
                    pivot.to_array(),
                    (unit * radius * r.random_range(0.12..0.72)).to_array(),
                    colors[(base + 2) % 5],
                );
            }
            pos += rot * (256. / n as f32);
        }
        // Fine linework is drawn across cuts like a second pass through
        // a press. Avoid subpixel stripe frequencies.
        let phase = r.random_range(-PI..PI);
        let step = r.random_range(4.0..14.);
        let twist = PI * r.random_range(0.73..2.71);
        let bow = rot.perp() * r.random_range(19.0..85.);
        let mark = if r.random_bool(0.68) { dark } else { spot };
        for j in 0..r.random_range(2..=12) {
            let at = |i: usize| {
                let t = i as f32 / 36.;
                center
                    + rot * (t * 374. - 187.)
                    + rot.perp() * (j as f32 - 4.) * step
                    + bow * (t * twist + phase).sin()
            };
            for i in 0..36 {
                stroke(c, at(i), at(i + 1), 1, mark);
            }
        }
    } else {
        let vanishing = Vec2::new(92. + p.viewpoint * 113., 88. + p.horizon * 91.);
        let right = r.random_bool(0.5);
        let wall = mix(air, light, 0.57);
        c.rect(0, vanishing.y as i32, N, N, wall);
        let sun = r.random_range(13.0..61.);
        c.ellipse(
            [p.sun[0] * 256., p.sun[1] * 301.],
            (unit * sun).to_array(),
            spot,
        );
        for i in 0..r.random_range(3..=15) {
            let x = r.random_range(-60.0..278.);
            let width = r.random_range(10.0..80.) * unit.x;
            let top = vanishing.y - r.random_range(5.0..69.);
            let height = vanishing.y - top + 3.;
            let tone = if i % 2 == 0 { air } else { deep };
            c.rect(x as i32, top as i32, width as i32, height as i32, tone);
            if r.random_bool(0.47) {
                c.ellipse(
                    [x + width * 0.5, top],
                    [width * 0.5, width * 0.43 * unit.y / unit.x],
                    tone,
                );
            }
        }
        // Long sheets also carry a row of arches rather than a single
        // nested arch. All openings in a colonnade share pitch and sunlight.
        let mut arcade = stream(
            p.composition.regions.regions[0].seed,
            u64::from_le_bytes(*b"Arcadias"),
        );
        let row = arcade.random_bool(if unit.y > unit.x { 0.48 } else { 0.23 });
        let receding = if row {
            (arcade.random_range(1.9..3.9) * unit.y / unit.x)
                .round()
                .clamp(2., 9.) as usize
        } else {
            r.random_range(1..=4_usize)
        };
        let pitch = 256. / receding as f32;
        let offset = arcade.random_range(-0.39..0.39);
        let opening = arcade.random_range(0.32..0.47);
        let floor = vanishing.y + arcade.random_range(10.0..57.);
        let upright = arcade.random_range(0.08..0.50);
        for i in 0..receding {
            let k = i as f32 / receding as f32;
            let (radius, center) = if row {
                (
                    pitch * opening,
                    Vec2::new(
                        (i as f32 + 0.5 + offset) * pitch,
                        vanishing.y - 82. * upright,
                    ),
                )
            } else {
                (
                    (59. + 53. * k) * r.random_range(0.73..1.13) * unit.x,
                    vanishing.lerp(Vec2::new(125., 116.), k),
                )
            };
            let base = if i % 2 == 0 {
                mix(spot, light, r.random_range(0.02..0.62))
            } else {
                deep
            };
            let border = if row {
                pitch * 0.5 - radius
            } else {
                r.random_range(0.12..0.67) * radius
            };
            let side = if right { 1. } else { -1. };
            let shift = Vec2::X * side * border * 0.43;
            let d = if row {
                floor
            } else {
                center.y + r.random_range(7.0..55.) + 22. * k
            };
            let arch = |rad: f32, origin: Vec2, j: usize| {
                let theta = PI * j as f32 / 40.;
                let (s, b) = theta.sin_cos();
                origin + Vec2::new(rad * b, -rad * s * unit.y / unit.x)
            };
            let ring = |rad: f32, w: f32, at: Vec2| {
                let span: [Vec2; 82] = std::array::from_fn(|j| {
                    if j <= 40 {
                        arch(rad + w, at, j)
                    } else {
                        arch(rad, at, 81 - j)
                    }
                });
                span
            };
            path(
                c,
                ring(radius, border, center + shift),
                mix(base, dark, 0.44),
            );
            for dir in [-1., 1.] {
                let a = center + shift + Vec2::X * dir * radius;
                let b = a + Vec2::X * dir * border;
                path(
                    c,
                    [a, b, Vec2::new(b.x, d), Vec2::new(a.x, d)],
                    mix(base, dark, 0.44),
                );
                let a = a - shift;
                let b = b - shift;
                path(c, [a, b, Vec2::new(b.x, d), Vec2::new(a.x, d)], base);
                let low = Vec2::new(a.x, d);
                let cast = Vec2::new(-side * 75., 67.);
                path(
                    c,
                    [low, low + b - a, low + b - a + cast, low + cast],
                    mix(wall, dark, r.random_range(0.13..0.62)),
                );
            }
            path(c, ring(radius, border, center), base);
        }
        if arcade.random_bool(0.32) {
            return;
        }
        let steps = r.random_range(4..=14);
        let span = r.random_range(56..168);
        let h = r.random_range(3..11);
        let start = if right { 0 } else { N - span };
        let shift = r.random_range(2..9);
        for i in 0..steps {
            let y = N - (steps - i) * h;
            let x = if right {
                start - i * shift
            } else {
                start + i * shift
            };
            c.rect(x, y, span, h, deep);
            c.rect(x, y, span, 2, air);
        }
    }
}
