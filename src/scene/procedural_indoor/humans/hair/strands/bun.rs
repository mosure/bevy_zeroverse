//! A gathered cushion and one continuous lock. The free lock leaves the tied
//! root, covers the cushion and tucks back under it. Its V coordinate is
//! travelled distance along the lock, including where it crosses itself.
use super::super::{cut::smooth, BunPattern, BunShape};
use super::{gather::lateral, sweep, Geometry, Groom, Root};
use bevy::prelude::*;
use std::f32::consts::{PI, TAU};

fn wound(t: f32, turns: f32) -> Vec3 {
    let travel = t * TAU * turns;
    let open = smooth(t / 0.16);
    let tuck = smooth((t - 0.79) / 0.21);
    let radius = (0.10 + 0.71 * open) * (1. - 0.72 * smooth((t - 0.36) / 0.60));
    let (s, c) = (travel + 0.09 * (travel - 0.4).sin()).sin_cos();
    Vec3::new(
        radius * c + 0.12 * t,
        radius * s - 0.08 * t,
        -0.19 + 0.51 * open + 0.67 * smooth((t - 0.25) / 0.53) - 0.64 * tuck,
    )
}

fn folded(t: f32, crossover: f32) -> Vec3 {
    // The tail folds over the incoming lock, then disappears underneath it.
    // Endpoint duplication supplies one-sided tangents at both buried ends.
    let guides = [
        Vec3::new(-0.11, -0.10, -0.19),
        Vec3::new(0.42, -0.33, 0.06),
        Vec3::new(0.72, -0.12, 0.31),
        Vec3::new(0.62, 0.23, 0.57),
        Vec3::new(0.32, 0.37, 0.73),
        Vec3::new(crossover, 0.16, 0.86),
        Vec3::new(-0.43, -0.10, 0.78),
        Vec3::new(-0.71, -0.04, 0.61),
        Vec3::new(-0.69, 0.25, 0.41),
        Vec3::new(-0.43, 0.42, 0.36),
        Vec3::new(-0.12, 0.32, 0.43),
        Vec3::new(0.10, -0.14, 0.34),
    ];
    let end = guides.len() - 1;
    let progress = t * end as f32;
    let i = (progress as usize).min(end - 1);
    let u = progress - i as f32;
    let (a, b) = (guides[i], guides[i + 1]);
    let start_tangent = 0.5 * (b - guides[i.saturating_sub(1)]);
    let end_tangent = 0.5 * (guides[(i + 2).min(end)] - a);
    a.lerp(b, u * u * (3. - 2. * u)) + u * (1. - u) * ((1. - u) * start_tangent - u * end_tangent)
}

pub(super) fn append(g: &mut Geometry, groom: &Groom, root: &Root, width: f32, cut: BunPattern) {
    let axis = root.normal.lerp(Vec3::Z, 0.25).normalize_or(Vec3::Z);
    let wide = Quat::from_axis_angle(axis, cut.tilt_rad) * lateral(axis);
    let high = axis.cross(wide);
    let span = width * (1.34 + groom.program.drop_m * 0.93) * cut.fullness;
    let stretch = cut.aspect.sqrt();
    let depth = 0.95 + 0.14 * groom.program.layers;
    // The cushion reaches below the fitted scalp. Fibres travel across its
    // long dimension, which avoids a radial texture pole on the exposed back.
    let cushion = (0..11).map(|i| {
        let theta = 0.05 + (PI - 0.10) * i as f32 / 10.;
        (
            root.point + span * (wide * (-0.70 * stretch * theta.cos()) + axis * 0.27 * depth),
            wide,
        )
    });
    sweep(
        g,
        cushion,
        12,
        span * Vec2::new(0.69 / stretch, 0.55 * depth),
        |_, _| high,
        |_, t| (0.05 + (PI - 0.10) * t).sin(),
        0.,
    );

    let hand = if cut.reverse { -1. } else { 1. };
    const ROWS: usize = 36;
    let cushion_axes = Vec3::new(0.70, 0.69, 0.55);
    let cushion_centre = Vec3::new(0., 0., 0.27);
    let path: [Vec3; ROWS + 1] = std::array::from_fn(|i| {
        let t = i as f32 / ROWS as f32;
        let p = match cut.shape {
            BunShape::Wound { turns } => wound(t, turns),
            BunShape::Folded { crossover } => folded(t, crossover),
        };
        // Lay the lock onto the cushion. A free helix can leave daylight
        // beneath an apparently solid bun when the wearer turns in profile.
        let radial = (p - cushion_centre) / cushion_axes;
        let r = radial.length();
        // This inner ellipsoid also fits between the polygonal support rings.
        const CONTACT_RADIUS: f32 = 0.94;
        const BLEND: f32 = 0.10;
        let excess = r - (CONTACT_RADIUS - BLEND);
        let p = if excess > 0. {
            let fitted = CONTACT_RADIUS - BLEND * BLEND / (BLEND + excess);
            cushion_centre + cushion_axes * radial * (fitted / r)
        } else {
            p
        };
        root.point
            + span * (wide * (p.x * stretch * hand) + high * (p.y / stretch) + axis * (p.z * depth))
    });
    // A thick lock must flatten on a tight return. Otherwise the section on
    // the inside of the bend runs backwards and its lit triangles turn over.
    let chords: [Vec3; ROWS] = std::array::from_fn(|i| path[i + 1] - path[i]);
    let lengths = chords.map(Vec3::length);
    let guides: [Vec3; ROWS] = std::array::from_fn(|i| chords[i] / lengths[i]);
    let samples = path.iter().enumerate().map(|(i, &p)| {
        let tangent = (guides[i.saturating_sub(1)] + guides[i.min(ROWS - 1)]).normalize_or(wide);
        (p, tangent)
    });
    let section_limit: [f32; ROWS + 1] = std::array::from_fn(|i| {
        if i == 0 || i == ROWS {
            return 1.1;
        }
        let turn = guides[i - 1].distance(guides[i]).max(0.001);
        let bend_radius = lengths[i - 1].min(lengths[i]) / turn;
        0.68 * bend_radius / (span * 0.39)
    });
    let centre = root.point + axis * (span * depth * cushion_centre.z);
    let radii = cushion_axes * Vec3::new(stretch, stretch.recip(), depth);
    let inverse_radii_sq = (radii * radii).recip();
    let mut previous = guides[0];
    let mut across = axis.cross(previous).normalize_or(high);
    let start = g.positions.len();
    const SIDES: u32 = 12;
    sweep(
        g,
        samples,
        SIDES,
        span * Vec2::new(0.39, 0.18 * depth),
        |p, tangent| {
            // Transport the broad side through the tuck. Projecting an
            // independent frame at every row can flip it when the lock dives.
            across = Quat::from_rotation_arc(previous, tangent) * across;
            previous = tangent;
            let d = p - centre;
            let normal = wide * (d.dot(wide) * inverse_radii_sq.x)
                + high * (d.dot(high) * inverse_radii_sq.y)
                + axis * (d.dot(axis) * inverse_radii_sq.z);
            let plane = normal.normalize_or(axis).cross(tangent);
            let mut preferred = plane.normalize_or(across);
            if preferred.dot(across) < 0. {
                preferred = -preferred;
            }
            across = across
                .lerp(preferred, 0.65 * plane.length_squared())
                .normalize_or(across);
            across
        },
        |i, t| {
            let thick = (0.94 + 0.06 * (TAU * t).sin()) * (1. - 0.16 * t);
            let taper = 0.10 + thick * smooth(t / 0.13) * smooth((1. - t) / 0.19);
            // Ease into the flatter section over the adjacent chord as well.
            let incoming = i.saturating_sub(1);
            let outgoing = i.min(ROWS - 1);
            taper
                .min(section_limit[i])
                .min(section_limit[incoming] + lengths[incoming] / span)
                .min(section_limit[outgoing + 1] + lengths[outgoing] / span)
        },
        0.017,
    );
    // Broader ridges follow the lock. Fine fibres come from its existing
    // hair material. The two coincident seam samples receive identical relief.
    let (rings, _) = g.positions[start..].as_chunks_mut::<{ SIDES as usize + 1 }>();
    for (i, ring) in rings.iter_mut().enumerate() {
        let t = i as f32 / ROWS as f32;
        for (j, p) in ring.iter_mut().enumerate() {
            let a = TAU * (j as u32 % SIDES) as f32 / SIDES as f32;
            let relief = 1. + 0.064 * (3. * a + 1.6 * t).cos() + 0.027 * (5. * a - 2. * t).sin();
            *p = (path[i] + (Vec3::from_array(*p) - path[i]) * relief).to_array();
        }
    }
}

#[cfg(test)]
mod tests;
