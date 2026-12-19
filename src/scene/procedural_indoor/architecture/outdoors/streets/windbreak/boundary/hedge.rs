//! Connected hedge profile with a clipped shoulder and scattered new growth.
//! Share every shoulder vertex along a run, including on splayed end cuts.
use super::*;

pub(super) fn build(a: &mut Assembly, run: Segment, r: &mut impl Rng) {
    let Segment {
        center,
        size,
        yaw,
        height,
        ..
    } = run;
    let frame = ground::Frame::new(center, yaw);
    let root = r.random_range(0.08..0.17);
    let pt = |x, y, z| frame.point(Vec2::new(x, z), ground::GRADE + y);
    let rotation = Quat::from_rotation_y(yaw);
    let along = rotation * Vec3::X;
    let across = rotation * Vec3::Z;
    let depth = size.y * 0.5;
    a.part(Surface::Soil, "plant").cuboid(
        Vec3::new(size.x, root + 0.015, size.y),
        0.,
        Transform::from_translation(pt(0., (root - 0.015) * 0.5, 0.)).with_rotation(rotation),
    );
    let n = (size.x / r.random_range(0.61..1.16)).round().clamp(5., 18.) as usize;
    let roughness = r.random_range(0.028..0.13);
    let crown = r.random_range(0.33..0.65);
    let mut last = [Vec3::ZERO; 6];
    let leaf = Surface::Leaf;
    for i in 0..=n {
        let mut t = i as f32 / n as f32;
        if i > 0 && i < n {
            t += r.random_range(-0.22..0.22) / n as f32;
        }
        let x = (size.x - 0.12) * (t - 0.5);
        let top = height * (0.92 - r.random_range(0.0..roughness));
        let shoulder = top * r.random_range(0.72..0.94);
        let z = depth * r.random_range(0.69..0.9);
        let row = [
            pt(x, root - 0.012, -depth * 0.94),
            pt(x, shoulder, -z),
            pt(x, top, -z * crown),
            pt(x, top, z * crown),
            pt(x, shoulder, z),
            pt(x, root - 0.012, depth * 0.94),
        ];
        let g = a.part(leaf, exterior::foliage::LABEL);
        if i == 0 || i == n {
            let out = if i == 0 { -along } else { along };
            g.metric_quad([row[0], row[1], row[4], row[5]], out);
            g.metric_quad([row[1], row[2], row[3], row[4]], out);
        }
        if i > 0 {
            for (j, outside) in [
                -across,
                -across + Vec3::Y,
                Vec3::Y,
                across + Vec3::Y,
                across,
            ]
            .into_iter()
            .enumerate()
            {
                g.metric_quad([last[j], row[j], row[j + 1], last[j + 1]], outside);
            }
        }
        last = row;
        if i == 0 || i == n {
            continue;
        }
        for _ in 0..4 {
            let start = pt(x, top - 0.09, 0.);
            let dir = Vec3::Y * (0.09 + r.random_range(0.01..0.08) * height)
                + across * r.random_range(-0.98..0.98) * depth
                + along * r.random_range(-0.21..0.21);
            let width = along * r.random_range(0.11..0.24);
            let tone = if r.random_bool(0.33) {
                Surface::LeafLight
            } else {
                leaf
            };
            canopy::spray(a.part(tone, exterior::foliage::LABEL), start, dir, width);
        }
    }
}
