//! Savoury servings share the bakery and produce finishes. The ceramic well
//! supports each portion directly, with no additional props or support IDs.
use super::*;
use crate::scene::procedural_indoor::{
    geometry::{ProfileJoints, RevolvedOutline},
    materials::baking::Finish,
};

const TOMATO: &str = "food#finish100";
const GREENS: &str = "food#finish101";
const CHEESE: &str = "food#finish102";

pub(super) fn sandwich(
    a: &mut Assembly,
    flat: f32,
    floor: f32,
    ceiling: f32,
    r: &mut impl Rng,
    version: u32,
) {
    // Two halves of one diagonal cut. The bevels, filling and crumb are
    // consecutive rings on a single skin, without any hidden internal caps.
    let yaw = r.random_range(-PI..PI);
    let width = flat * r.random_range(0.86..1.);
    let h = (width * r.random_range(0.47..0.71)).min((ceiling - floor) * 0.95);
    let cut = r.random_range(0.065..0.18);
    let center = Vec2::splat(-0.23);
    let outline = [
        Vec2::new(-0.57, -0.64),
        Vec2::new(0.64 - cut, -0.64),
        Vec2::new(-0.64, 0.64 - cut),
        Vec2::new(-0.64, -0.47),
        Vec2::new(-0.62, -0.57),
    ]
    .map(|v| (v - center) * width);
    let crust = (Surface::Terracotta, Finish::Crust.label(version));
    let crumb = (Surface::Paper, Finish::Crumb.label(version));
    let filling = if r.random_bool(0.57) { TOMATO } else { CHEESE };
    let lower = r.random_range(0.25..0.36);
    let upper = r.random_range(0.62..0.74);
    let mid = lower + (upper - lower) * r.random_range(0.34..0.67);
    let paired = r.random_bool(0.78);
    for side in 0..=usize::from(paired) {
        let rotation = Quat::from_rotation_y(yaw + side as f32 * PI);
        let origin = if paired { center * width } else { Vec2::ZERO };
        let tf = Transform::from_translation(
            Vec3::Y * (floor + h * 0.5) + rotation * Vec3::new(origin.x, 0., origin.y),
        )
        .with_rotation(rotation);
        let cap = a.part(crumb.0, crumb.1);
        for y in [-0.5 * h, 0.5 * h] {
            cap.slab_cap(&outline, 0.94, Vec2::ZERO, y, &tf, |p| p);
        }
        let ring = |y: f32, scale: f32| {
            outline.map(|v| tf.transform_point(Vec3::new(v.x * scale, (y - 0.5) * h, v.y * scale)))
        };
        let mut start = ring(0., 0.94);
        for (height, scale, finish) in [
            (0.06, 1., crust),
            (lower - 0.04, 0.99, crust),
            (lower, 0.92, crust),
            (
                mid,
                r.random_range(0.91..1.035),
                (Surface::Ceramic, filling),
            ),
            (
                upper,
                r.random_range(0.86..0.97),
                (Surface::Ceramic, GREENS),
            ),
            (upper + 0.05, 1., crust),
            (0.94, 1., crust),
            (1., 0.94, crust),
        ] {
            let end = ring(height, scale);
            let edge = |part: &mut Geometry, i: usize| {
                let j = (i + 1) % outline.len();
                let (p, q) = (outline[i], outline[j]);
                let outside = rotation * Vec3::new(q.y - p.y, 0., p.x - q.x);
                part.metric_quad([start[i], end[i], end[j], start[j]], outside);
            };
            let band = a.part(finish.0, finish.1);
            for i in 0..outline.len() {
                if i != 1 || finish != crust {
                    edge(band, i);
                }
            }
            if finish == crust {
                edge(a.part(crumb.0, crumb.1), 1); // exposed diagonal cut
            }
            start = end;
        }
    }
}

pub(super) fn flatbread(
    a: &mut Assembly,
    flat: f32,
    floor: f32,
    ceiling: f32,
    r: &mut impl Rng,
    version: u32,
) {
    let radius = flat * r.random_range(0.82..0.99);
    let rise = (radius * r.random_range(0.16..0.28)).min((ceiling - floor) * 0.82);
    let rim = radius * r.random_range(0.69..0.83);
    let surface = rise * r.random_range(0.52..0.74);
    let red = r.random_bool(0.67);
    let tf = Transform::from_xyz(0., floor, 0.)
        .with_rotation(Quat::from_rotation_y(r.random_range(-PI..PI)))
        .with_scale(Vec3::new(1., 1., r.random_range(0.79..1.)));
    // The uneven, hand-stretched edge and its topping meet at one ring.
    let dough = RevolvedOutline::round(
        r.random_range(18..=26),
        r.random_range(0.022..0.072),
        r.random_range(2..=5),
    );
    let profile = [
        (0., 0.),
        (0.88 * radius, 0.),
        (0.96 * radius, 0.17 * rise),
        (radius, 0.62 * rise),
        (0.95 * radius, 0.94 * rise),
        (0.89 * radius, rise),
        (rim, surface),
        (0., surface),
    ];
    dough.sweep_range(
        a.part(Surface::Terracotta, Finish::Crust.label(version)),
        &profile,
        0..6,
        ProfileJoints::Smooth,
        tf,
    );
    dough.sweep_range(
        a.part(Surface::Ceramic, if red { TOMATO } else { CHEESE }),
        &profile,
        6..7,
        ProfileJoints::Creased,
        tf,
    );
    // Scatter tomato, slivers of greens and soft cheese across the baked
    // surface. Sink the base into the sauce and separate the actual toppings.
    let count = r.random_range(6..=13);
    let mut spots = Vec::<(Vec2, f32)>::with_capacity(count);
    for i in 0..count {
        let herb = i % 3 == 2;
        let size = rim
            * if herb {
                r.random_range(0.07..0.14)
            } else {
                r.random_range(0.13..0.24)
            };
        let Some(center) = (0..6).find_map(|_| {
            let p = Vec2::from_angle(r.random_range(-PI..PI))
                * (0.91 * rim - size)
                * r.random::<f32>().sqrt();
            spots
                .iter()
                .all(|(c, d)| p.distance_squared(*c) > (size + d).powi(2))
                .then_some(p)
        }) else {
            continue;
        };
        spots.push((center, size));
        let part = if herb {
            a.part(Surface::Ceramic, GREENS)
        } else if red && r.random_bool(0.69) {
            a.part(Surface::Paper, Finish::Crumb.label(version))
        } else {
            a.part(Surface::Ceramic, if red { CHEESE } else { TOMATO })
        };
        let height = (size * r.random_range(0.21..0.48)).min(rise * 0.37);
        // Fit a circle using the short axis of the stretched dough so that
        // each piece can rotate freely without overlapping its neighbours.
        let aspect = if herb {
            0.46
        } else {
            r.random_range(0.68..0.99)
        };
        let piece =
            Transform::from_translation(tf.transform_point(Vec3::new(center.x, surface, center.y)))
                .with_rotation(Quat::from_rotation_y(r.random_range(-PI..PI)))
                .with_scale(Vec3::new(tf.scale.z, 1., tf.scale.z * aspect));
        part.lathe(
            &[
                (size, -height * 0.38),
                (size * 0.90, height * 0.47),
                (size * 0.67, height),
                (0., height),
            ],
            r.random_range(6..=9),
            piece,
        );
    }
}
