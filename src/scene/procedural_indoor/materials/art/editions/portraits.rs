//! Figurative cut-outs. Busts are constructed in a rotated head frame so
//! that the features, hair and neck move together. Background blocking,
//! overlap, dress and ink registration vary independently.
use super::*;

pub(super) fn paint(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [ink, deep, middle, spot, paper] = p.composition.palette;
    let night = r.random_bool(0.35);
    let (ground, disc) = if night { (deep, paper) } else { (paper, spot) };
    wash(
        c,
        0,
        N,
        ground,
        mix(ground, middle, r.random_range(0.1..0.62)),
    );
    for _ in 0..r.random_range(1..=6) {
        let x = r.random_range(-52..N);
        c.rect(
            x,
            r.random_range(-86..N),
            r.random_range(20..=95),
            r.random_range(65..=305),
            mix(
                ground,
                if r.random_bool(0.5) { spot } else { ink },
                r.random_range(0.13..0.68),
            ),
        );
    }
    let cx = p.sun[0] * 256.;
    let cy = r.random_range(30.0..147.);
    let d = r.random_range(32.0..111.);
    if r.random_bool(0.52) {
        c.ellipse([cx, cy], (unit * d).to_array(), disc);
    }
    // Use a generous single bust in a tall aperture. Make a conversation
    // or procession across a particularly wide sheet.
    let count = ((unit.y / unit.x) * r.random_range(0.71..1.84))
        .round()
        .clamp(1., 5.) as usize;
    let shift = r.random_range(-0.14..0.14);
    let spacing = 256. / count as f32;
    let first = if r.random_bool(0.5) { 1. } else { -1. };
    let opposite = r.random_bool(0.68);
    for i in 0..count {
        let x = (i as f32 + 0.5 + shift) * spacing;
        let y = r.random_range(81.0..153.);
        let k = (1.14 * spacing / (unit.x * 152.)).min(1.43);
        let scale = unit * k * r.random_range(0.63..1.04);
        let turn = if opposite && i % 2 == 1 {
            -first
        } else {
            first
        };
        let angle = Vec2::from_angle(r.random_range(-0.31..0.22));
        let at = |u: f32, v: f32| Vec2::new(x, y) + scale * angle.rotate(Vec2::new(u * turn, v));
        let oval = |x: f32, y: f32, rx: f32, ry: f32| {
            std::array::from_fn::<_, 32, _>(|i| {
                let (s, c) = (TAU * i as f32 / 32.).sin_cos();
                at(x + rx * c, y + ry * s)
            })
        };
        let hair = if night && r.random_bool(0.38) {
            middle
        } else {
            ink
        };
        let skin = if hair == ink && r.random_bool(0.55) {
            mix(paper, spot, r.random_range(0.07..0.4))
        } else {
            mix(spot, deep, r.random_range(0.05..0.44))
        };
        let cloth = if r.random_bool(0.61) { deep } else { middle };
        let accent = if r.random_bool(0.52) { spot } else { paper };
        let shadow = mix(skin, ink, r.random_range(0.43..0.81));
        let rx = r.random_range(35.0..50.);
        let edge = r.random_range(23.0..36.);
        let back = if r.random_bool(0.47) { -42. } else { -24. };
        let style = r.random_range(0..5);
        if style == 0 || style == 1 {
            path(
                c,
                oval(
                    back,
                    -9.,
                    r.random_range(23.0..49.),
                    r.random_range(53.0..112.),
                ),
                hair,
            );
        }
        if style == 1 || style == 3 {
            let a = if style == 1 { -18. } else { back };
            let radius = r.random_range(17.0..36.);
            path(c, oval(a, -60., radius, radius), hair);
        }
        let neckline = at(-16., 68.);
        let shoulder = r.random_range(62.0..98.);
        let hem = |side| Vec2::new(x + scale.x * turn * side * shoulder, 269.);
        path(
            c,
            [at(-37., 4.), at(7., 16.), at(12., 92.), at(-48., 91.)],
            shadow,
        );
        let left = at(-0.92 * shoulder, 91.);
        let right = at(shoulder * 0.54, 87.);
        path(
            c,
            [
                hem(-1.),
                left,
                at(-37., 64.),
                neckline,
                at(10., 58.),
                right,
                hem(1.),
            ],
            cloth,
        );
        path(
            c,
            [hem(1.), right, at(9., 58.), at(-29., 118.), hem(-0.37)],
            mix(ink, cloth, 0.63),
        );
        if r.random_bool(0.73) {
            path(
                c,
                [at(-40., 60.), neckline, at(10., 58.), at(-14., 91.)],
                accent,
            );
        }
        let brow = at(edge, -21.);
        let bridge = at(edge - 1., -7.);
        let nose = at(edge + r.random_range(7.0..15.), 10.);
        let mouth = at(edge - 1., 21.);
        let chin = at(edge - r.random_range(5.0..11.), r.random_range(35.0..41.));
        // The forehead, nose and lips are part of the outer silhouette.
        path(
            c,
            [
                at(-rx, -24.),
                at(-17., -49.),
                at(edge - 6., -38.),
                brow,
                bridge,
                nose,
                at(edge - 1., 13.),
                mouth,
                at(edge + 1., 26.),
                at(edge - 5., 28.),
                chin,
                at(6., 42.),
                at(-24., 28.),
                at(-rx, 2.),
            ],
            skin,
        );
        path(
            c,
            [
                at(-rx, -22.),
                at(1., -14.),
                at(-8., 4.),
                at(8., 40.),
                at(-24., 28.),
                at(-rx, 2.),
            ],
            mix(skin, shadow, 0.58),
        );
        path(c, [bridge, nose, at(edge - 12., 12.)], shadow);
        let lip = if r.random_bool(0.5) {
            ink
        } else {
            mix(spot, ink, 0.34)
        };
        path(
            c,
            [
                at(edge - 18., 22.),
                mouth,
                at(edge + 1., 26.),
                at(edge - 10., 26.),
            ],
            lip,
        );
        let corner = at(edge - 24., -8.);
        let upper = at(edge - 11., -12.);
        let outer = at(edge - 5., -7.);
        path(c, [corner, upper, outer, at(edge - 12., -4.)], paper);
        stroke(c, corner, upper, 2, ink);
        stroke(c, upper, outer, 2, ink);
        path(c, oval(edge - 11., -8., 2.7, 3.1), ink);
        stroke(c, at(edge - 28., -16.), at(edge - 9., -21.), 3, ink);
        path(
            c,
            [
                at(-rx - 4., 6.),
                at(-rx - 9., -26.),
                at(-31., -50.),
                at(-4., -60.),
                at(edge, -45.),
                at(edge + 3., -24.),
                at(1., -29.),
                at(-22., 6.),
                at(-32., 13.),
            ],
            hair,
        );
        if style >= 3 {
            let curls = r.random_range(7..=14);
            for j in 0..curls {
                let angle = PI * (0.19 + 0.94 * j as f32 / (curls - 1) as f32);
                let size = r.random_range(8.0..17.);
                path(
                    c,
                    oval(
                        -11. + rx * angle.cos(),
                        -10. - 45. * angle.sin(),
                        size,
                        size,
                    ),
                    hair,
                );
            }
        }
        path(c, oval(-27., 5., 7.5, 10.), skin);
        if r.random_bool(0.64) {
            path(c, oval(-28., 18., 4., r.random_range(5.0..13.)), accent);
        }
    }
}
