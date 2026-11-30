//! Centimetre-scale, opaque geometry for discarded sheet stock and drawn metal.
use super::*;
use crate::scene::procedural_indoor::envelope::construction::triangle;

fn strip<const N: usize>(
    g: &mut Geometry,
    low: &[Vec3; N],
    high: &[Vec3; N],
    center: Vec3,
    facing: f32,
) {
    for i in 0..N {
        let j = (i + 1) % N;
        let out = ((low[i] + low[j] + high[i] + high[j]) * 0.25 - center).with_y(0.) * facing;
        triangle(g, [low[i], high[i], low[j]], out);
        triangle(g, [low[j], high[i], high[j]], out);
    }
}

pub(super) fn crumpled(g: &mut Geometry, item: &Discard, tf: Transform) {
    let s = item.size_m;
    let mut r = stream(item.shape_seed, 0x4352554d504c45);
    let mut ring = |radius: f32, low: f32, high: f32, turn: f32| -> [Vec3; 9] {
        std::array::from_fn(|i| {
            let a = TAU * (i as f32 + turn + r.random_range(-0.16..0.16)) / 9.;
            let (sin, cos) = a.sin_cos();
            let d = radius * r.random_range(0.66..1.);
            let y = if low == high {
                low
            } else {
                r.random_range(low..high)
            };
            tf.transform_point(s * Vec3::new(d * cos, y, d * sin))
        })
    };
    let base = ring(0.21, 0., 0., 0.);
    let belly = ring(0.50, 0.22, 0.57, 0.31);
    let crown = ring(0.36, 0.62, 0.96, -0.09);
    strip(g, &base, &belly, tf.translation, 1.);
    strip(g, &belly, &crown, tf.translation, 1.);
    let tip = tf.transform_point(
        s * Vec3::new(
            r.random_range(-0.10..0.10),
            0.68,
            r.random_range(-0.10..0.10),
        ),
    );
    for i in 0..base.len() {
        let j = (i + 1) % base.len();
        triangle(g, [base[i], base[j], tf.translation], Vec3::NEG_Y);
        triangle(g, [crown[i], crown[j], tip], Vec3::Y);
    }
    // Two loose corners fold back over the compressed core. Their undersides
    // are visible along the lifted, torn edges while the roots meet a crease.
    for i in [1, 5] {
        let a = crown[i];
        let b = crown[i + 1];
        let y = Vec3::Y * s.y;
        let c = b.lerp(tip, 0.92) + y * 0.28;
        let d = a.lerp(tip, 0.65) + y * 0.14;
        let thin = Vec3::Y * 0.00042;
        triangle(g, [a, b, c], Vec3::Y);
        triangle(g, [a, c, d], Vec3::Y);
        triangle(g, [a, b, c - thin], Vec3::NEG_Y);
        triangle(g, [a, c - thin, d - thin], Vec3::NEG_Y);
        g.metric_quad([d, c, c - thin, d - thin], (tip - (a + b) * 0.5).with_y(0.));
        triangle(g, [b, c, c - thin], b - a);
        triangle(g, [a, d, d - thin], a - b);
    }
}

pub(super) fn folded(g: &mut Geometry, item: &Discard, tf: Transform) {
    let mut r = stream(item.shape_seed, 0x5041504552464f4c);
    let span = item.size_m.x;
    let depth = item.size_m.z;
    let height = item.size_m.y;
    let gauge = r.random_range(0.00045..0.0011);
    let mut prev: Option<[Vec3; 2]> = None;
    let dx = tf.rotation * Vec3::X;
    let dz = tf.rotation * Vec3::Z;
    let up = Vec3::Y * gauge;
    // Two unequal folds of one continuous sheet with a bottom, top and cut edges.
    for (i, (u, v)) in [
        (-0.5, 0.),
        (r.random_range(-0.37..-0.16), 0.87),
        (r.random_range(-0.10..0.12), 0.),
        (r.random_range(0.21..0.36), 0.53),
        (0.5, 0.),
    ]
    .into_iter()
    .enumerate()
    {
        let row = [-1., 1.].map(|sign| {
            tf.transform_point(Vec3::new(
                u * span,
                v * (height - gauge),
                sign * depth * r.random_range(0.33..0.5),
            ))
        });
        let [l, h] = row;
        if let Some([a, b]) = prev {
            g.metric_quad([a + up, b + up, h + up, l + up], Vec3::Y);
            g.metric_quad([a, b, h, l], Vec3::NEG_Y);
            g.metric_quad([a, l, l + up, a + up], -dz);
            g.metric_quad([b, h, h + up, b + up], dz);
        }
        if i == 0 || i == 4 {
            g.metric_quad([l, h, h + up, l + up], if i == 0 { -dx } else { dx });
        }
        prev = Some(row);
    }
}

pub(super) fn can(body: &mut Geometry, ends: &mut Geometry, item: &Discard, tf: Transform) {
    let s = item.size_m;
    let mut r = stream(item.shape_seed, 0x464f4c4443414e);
    let phase = r.random_range(0.0..TAU);
    let dents = r.random_range(2..=4) as f32;
    let ring = |radius: f32, y: f32, pinch: f32, shift: Vec2, aspect: Vec2| -> [Vec3; 16] {
        std::array::from_fn(|i| {
            let a = TAU * i as f32 / 16.;
            let (sin, cos) = a.sin_cos();
            let crease = 0.5 + 0.5 * (dents * a + phase).cos();
            let d = radius * (1. - pinch * crease);
            let q = shift + aspect * Vec2::new(cos, sin) * d;
            tf.transform_point(s * Vec3::new(q.x, y + 0.13 * pinch * (a + phase).sin(), q.y))
        })
    };
    let centered = |radius, y, pinch| ring(radius, y, pinch, Vec2::ZERO, Vec2::ONE);
    let foot = centered(0.38, 0., 0.);
    let heel = centered(0.49, 0.16, 0.06);
    let fold = centered(0.48, 0.45, r.random_range(0.30..0.58));
    let shoulder = centered(0.49, 0.74, 0.13);
    let lip = centered(0.39, 1., 0.);
    strip(ends, &foot, &heel, tf.translation, 1.);
    strip(body, &heel, &fold, tf.translation, 1.);
    strip(body, &fold, &shoulder, tf.translation, 1.);
    strip(ends, &shoulder, &lip, tf.translation, 1.);
    let deck_y = 1. - (0.06 * s.y).max(0.00215) / s.y;
    let deck = centered(0.355, deck_y, 0.);
    let mouth = ring(0.14, deck_y, 0., Vec2::new(0., 0.115), Vec2::new(0.77, 1.));
    let inner = ring(
        0.14,
        deck_y - 0.07,
        0.,
        Vec2::new(0., 0.115),
        Vec2::new(0.77, 1.),
    );
    // Give the crushed wall a metal inner skin, visible through the open port.
    let gauge = 0.0004;
    let inside = |v: Vec3| v - (v - tf.translation).with_y(0.).normalize() * gauge;
    let lining = [
        foot.map(|v| inside(v) + Vec3::Y * gauge),
        heel.map(inside),
        fold.map(inside),
        shoulder.map(inside),
        deck.map(|v| inside(v) - Vec3::Y * gauge),
    ];
    for pair in lining.windows(2) {
        strip(ends, &pair[0], &pair[1], tf.translation, -1.);
    }
    for i in 0..foot.len() {
        let j = (i + 1) % foot.len();
        // Both ends of the pressed can remain metal. The recessed drinking
        // aperture opens into its shell, so the rim catches light at grazing angles.
        triangle(ends, [foot[i], foot[j], tf.translation], Vec3::NEG_Y);
        for (outer, inside) in [(&lip, &deck), (&deck, &mouth)] {
            ends.metric_quad([outer[i], outer[j], inside[j], inside[i]], Vec3::Y);
        }
        let center = tf.transform_point(s * Vec3::new(0., deck_y, 0.115));
        ends.metric_quad([mouth[i], mouth[j], inner[j], inner[i]], center - mouth[i]);
        ends.metric_quad(
            [lining[4][i], lining[4][j], inner[j], inner[i]],
            Vec3::NEG_Y,
        );
        triangle(
            ends,
            [lining[0][i], lining[0][j], tf.translation + Vec3::Y * gauge],
            Vec3::Y,
        );
    }
    pull_tab(ends, s, deck_y * s.y, tf);
}

fn pull_tab(g: &mut Geometry, s: Vec3, top: f32, tf: Transform) {
    // The unopened end is underneath. On top the pull tab is held by its
    // rivet just behind the opening, with a real hole and a raised finger end.
    let gauge = 0.0007;
    let section = |half: Vec2, center_z: f32, dy: f32| -> [Vec3; 10] {
        std::array::from_fn(|i| {
            let (sin, cos) = (TAU * i as f32 / 10.).sin_cos();
            let z = center_z + sin * half.y;
            let lift = (0.06 - z) * 0.0033;
            tf.transform_point(Vec3::new(
                cos * half.x * s.x,
                top + 0.0003 + lift + dy,
                z * s.z,
            ))
        })
    };
    let outside = section(Vec2::new(0.116, 0.145), -0.105, 0.);
    let hole = section(Vec2::new(0.068, 0.062), -0.145, 0.);
    let up = gauge * Vec3::Y;
    for i in 0..outside.len() {
        let j = (i + 1) % outside.len();
        let (a, b, c, d) = (outside[i], outside[j], hole[j], hole[i]);
        g.metric_quad([a + up, b + up, c + up, d + up], Vec3::Y);
        g.metric_quad([a, b, c, d], Vec3::NEG_Y);
        g.metric_quad([a, b, b + up, a + up], a - d);
        g.metric_quad([c, d, d + up, c + up], d - a);
    }
    let rivet = tf * Transform::from_xyz(0., top, -0.017 * s.z);
    g.lathe(
        &[
            (0.0010, 0.),
            (0.0010, 0.00133),
            (0.00165, 0.00145),
            (0.00165, 0.00177),
            (0., 0.00192),
        ],
        8,
        rivet,
    );
}
