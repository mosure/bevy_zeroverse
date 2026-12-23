//! A planted border has connected foliage below its individual shoots.
//! Sample the outline along the bed so that neighbouring shrubs can merge
//! and their irregular edges still have a solid silhouette at a distance.
use super::*;
use crate::scene::procedural_indoor::materials::exterior::foliage::LABEL;

struct Section {
    p: [Vec3; 8],
    n: [Vec3; 8],
    u: f32,
}

// Lateral reach and height. Both ends of the section are buried in soil.
const PROFILE: [(f32, f32); 8] = [
    (-0.74, 0.),
    (-1., 0.36),
    (-0.72, 0.78),
    (-0.25, 0.97),
    (0.22, 1.),
    (0.79, 0.73),
    (1., 0.33),
    (0.71, 0.),
];

impl Section {
    fn join(&self, left: &Self, a: &mut Assembly) {
        let g = a.part(Surface::Leaf, LABEL);
        for j in 0..7 {
            let v = j as f32 * 0.32;
            let p = [left.p[j], self.p[j], self.p[j + 1], left.p[j + 1]];
            let mut normals = [left.n[j], self.n[j], self.n[j + 1], left.n[j + 1]];
            // A narrow valley can rise faster than the smooth height wave.
            // At those creases, shade along the two actual faces' bisector.
            let diagonal = p[2] - p[0];
            let first = (p[1] - p[0]).cross(diagonal);
            let second = diagonal.cross(p[3] - p[0]);
            if [0, 1, 2].iter().any(|&i| first.dot(normals[i]) <= 0.)
                || [0, 2, 3].iter().any(|&i| second.dot(normals[i]) <= 0.)
            {
                normals.fill((first.normalize() + second.normalize()).normalize());
            }
            g.vertex_quad(
                p,
                normals,
                [
                    [left.u, v],
                    [self.u, v],
                    [self.u, v + 0.32],
                    [left.u, v + 0.32],
                ],
            );
        }
    }

    fn end(&self, a: &mut Assembly, axis: Vec3, start: bool) {
        let g = a.part(Surface::Leaf, LABEL);
        let outward = if start { -axis } else { axis };
        // The crown can dip at point 3. Connect it to point 5 to keep
        // the diagonal inside the profile even at maximum jitter.
        // Swap the two off-diagonal corners at the opposite end.
        for corners in [[0, 1, 6, 7], [1, 2, 5, 6], [3, 4, 5, 2]] {
            let mut p = corners.map(|k| self.p[k]);
            if !start {
                p.swap(1, 3);
            }
            g.metric_quad(p, outward);
        }
    }
}

pub(super) fn build(a: &mut Assembly, soil: &Face, half: f32, depth: f32, r: &mut impl Rng) {
    let n = (2. * half / r.random_range(0.28..0.51))
        .round()
        .clamp(8., 22.) as usize;
    let top = r.random_range(0.42_f32..1.15);
    let phase = r.random_range(0.0..TAU);
    let rate = TAU / r.random_range(1.35..3.75);
    let relief = r.random_range(0.13..0.41);
    let light = r.random_range(0.18..0.57);
    let mut last = None;
    for i in 0..=n {
        let end = i == 0 || i == n;
        let t = (i as f32 + if end { 0. } else { r.random_range(-0.30..0.30) }) / n as f32;
        let x = (2. * half - 0.072) * (t - 0.5);
        let (wave, slope) = (phase + rate * x).sin_cos();
        let fullness = (1. - relief * (1. - wave)) * r.random_range(0.78..1.);
        let h = top * fullness * if end { 0.35 } else { 1. };
        let radius = (depth - 0.16) * r.random_range(0.22..0.39) * (0.62 + 0.38 * fullness);
        let z = 0.16 + radius + r.random_range(0.01..0.44) * (depth - 0.16 - 2. * radius);
        let p = PROFILE.map(|(side, y)| {
            soil.point(
                Vec2::new(
                    x,
                    if y == 0. {
                        -0.014
                    } else {
                        h * y * r.random_range(0.9..1.)
                    },
                ),
                z + side * radius,
            )
        });
        let nrm = PROFILE.map(|(side, y)| {
            (Vec3::Y * (y - 0.31) - side * soil.normal - soil.axis * (relief * slope * y))
                .normalize()
        });
        let section = Section { p, n: nrm, u: x };
        if let Some(prev) = &last {
            section.join(prev, a);
        }
        if end {
            section.end(a, soil.axis, i == 0);
        } else {
            // Place whorls on the outer surface, including on the shoulders.
            // Both their reach and their width stay in the planted strip.
            for _ in 0..4 {
                let j = r.random_range(1..=5);
                let start = p[j].lerp(p[j + 1], r.random());
                let room = (half - x.abs()).min(0.26);
                let distance = (soil.origin - start).dot(soil.normal);
                let reach = (distance - 0.16).min(depth - distance).max(0.);
                let outward = (-0.74 * radius * PROFILE[j].0).clamp(-reach, reach);
                let dir = soil.axis * r.random_range(-0.62..0.62) * room
                    + Vec3::Y * r.random_range(0.06..0.25)
                    + soil.normal * r.random_range(0.06..0.30) * outward;
                let side = soil.axis * room * r.random_range(0.28..0.73);
                let tone = if r.random_bool(light) {
                    Surface::LeafLight
                } else {
                    Surface::Leaf
                };
                canopy::spray(a.part(tone, LABEL), start - Vec3::Y * 0.012, dir, side);
            }
        }
        last = Some(section);
    }
}
