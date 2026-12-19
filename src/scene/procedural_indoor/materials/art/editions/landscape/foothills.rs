//! Layered countryside. Place the buildings and trees at the heights of
//! the ridges that support them. Grooves follow the land into the valley.
use super::*;

pub(super) fn paint(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng, shore: i32) {
    let [ink, deep, air, hot, light] = p.composition.palette;
    let village = p.subject == FIRST + 1;
    let count = r.random_range(4..=7);
    let start = shore as f32 * r.random_range(0.44..0.82);
    let sun = p.sun[0] * 256.;
    let wind = r.random_range(-0.20..0.20) * unit.x / unit.y;
    let crop = if r.random_bool(0.5) { hot } else { air };
    let avenue = r.random_bool(0.47);
    for layer in 0..count {
        let u = layer as f32 / (count - 1) as f32;
        let a = r.random_range(10.0..34.);
        let f = r.random_range(0.009..0.033);
        let phase = r.random_range(-PI..PI);
        let tilt = r.random_range(-0.18..0.18);
        let near = start + (229. - start) * u;
        let rise = |x: f32| near + a * (x * f + phase).sin() + tilt * (x - 127.);
        let dark = mix(deep, ink, 0.11 + 0.85 * u);
        let field = mix(
            if layer % 2 == 0 { crop } else { dark },
            light,
            r.random_range(0.03..0.52) * (1. - u),
        );
        let groove = mix(
            field,
            if layer % 2 == 0 { deep } else { light },
            r.random_range(0.11..0.49),
        );
        let hedge = mix(ink, deep, 0.6 * (1. - u));
        let ridge = |i: usize, dy: f32| Vec2::new(i as f32 * 8., rise(i as f32 * 8.) + dy);
        let mut fill = [Vec2::ZERO; 35];
        for (i, k) in fill[..33].iter_mut().enumerate() {
            *k = ridge(i, 0.);
        }
        fill[33] = Vec2::new(256., 300.);
        fill[34] = Vec2::new(0., 300.);
        path(c, fill, field);
        if r.random_bool(0.65) {
            let spacing = r.random_range(3.0..11.);
            for j in 1..=r.random_range(2..=8) {
                let y = j as f32 * spacing;
                let band = std::array::from_fn::<_, 66, _>(|i| {
                    if i < 33 {
                        ridge(i, y)
                    } else {
                        ridge(65 - i, y + spacing * 0.33)
                    }
                });
                path(c, band, groove);
            }
        }
        let focus = if avenue {
            48. + 158. * p.viewpoint
        } else {
            r.random_range(20.0..236.)
        };
        let k = (0.35 + u * 0.79) * unit;
        if village && layer > 0 && layer < count - 1 {
            for _ in 0..r.random_range(1..=5) {
                let x = focus + r.random_range(-42.0..42.);
                let y = rise(x) + 2.;
                let width = r.random_range(8.0..22.);
                let h = r.random_range(10.0..37.);
                let q = |s: f32, t: f32| Vec2::new(x, y) + k * Vec2::new(s * width, t);
                let wall = mix(light, hot, r.random_range(0.04..0.36));
                let shadow = mix(wall, deep, r.random_range(0.29..0.69));
                let lit = sun < x;
                path(
                    c,
                    [q(-1., 1.), q(-1., -h), q(1., -h), q(1., 1.)],
                    if lit { wall } else { shadow },
                );
                path(
                    c,
                    [
                        q(0.23, 1.),
                        q(0.23, -h),
                        q(0.61, -h - 7.),
                        q(1., -h),
                        q(1., 1.),
                    ],
                    if lit { shadow } else { wall },
                );
                path(
                    c,
                    [
                        q(-1.1, -h),
                        q(-0.69, -h - 7.),
                        q(0.61, -h - 7.),
                        q(0.23, -h),
                    ],
                    if r.random_bool(0.51) { hot } else { hedge },
                );
                for s in [-0.78, -0.32, 0.53] {
                    path(
                        c,
                        [
                            q(s, -h + 3.),
                            q(s + 0.14, -h + 3.),
                            q(s + 0.14, -h + 7.),
                            q(s, -h + 7.),
                        ],
                        dark,
                    );
                }
            }
        }
        let n = r.random_range(2..=12);
        let spacing = r.random_range(8.0..30.);
        let slender = r.random_bool(0.65);
        for j in 0..n {
            let x = focus + (j as f32 - n as f32 * 0.5) * spacing * k.x + r.random_range(-6.0..6.);
            let y = rise(x) + 2.;
            let h = r.random_range(18.0..85.) * k.y;
            let width = if slender {
                r.random_range(2.0..8.)
            } else {
                r.random_range(9.0..22.)
            } * k.x;
            let at = |a: f32, b: f32| Vec2::new(x + width * a + wind * b * h, y - h * b);
            let lift = if slender { 0.08 } else { 0.29 };
            path(c, [at(-0.12, 0.), at(-0.05, 0.91), at(0.15, 0.)], hedge);
            path(
                c,
                [
                    at(0., lift),
                    at(-1., 0.42),
                    at(-0.63, 0.81),
                    at(-0.05, 1.),
                    at(0.76, 0.87),
                    at(0.98, 0.45),
                ],
                hedge,
            );
            let side = if sun < x { -1. } else { 1. };
            path(
                c,
                [at(0., lift), at(0.83 * side, 0.45), at(0., 0.95)],
                mix(hedge, crop, r.random_range(0.11..0.48)),
            );
        }
    }
}
