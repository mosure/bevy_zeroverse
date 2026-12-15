//! Common bearing geometry for manufactured table and chair frames.
use super::*;

/// Flat cuts on a raked post keep both ends seated. Apply the inverse
/// transpose to the normals, including on the tapered sides.
pub(super) fn post(
    g: &mut Geometry,
    foot: Vec3,
    top: Vec3,
    lower: Vec2,
    upper: Vec2,
    square: bool,
) {
    shaped_post(g, foot, top, lower, upper, square, 1.);
}
pub(super) fn shaped_post(
    g: &mut Geometry,
    foot: Vec3,
    top: Vec3,
    lower: Vec2,
    upper: Vec2,
    square: bool,
    aspect: f32,
) {
    let first = g.positions.len();
    let tf = Transform::from_translation(foot.with_y(0.));
    if square {
        stock(g, &[(foot.y, lower), (top.y, upper)], tf);
    } else {
        g.lathe(
            &[
                (0., foot.y),
                (lower.x, foot.y),
                (upper.x, top.y),
                (0., top.y),
            ],
            12,
            tf.with_scale(Vec3::new(aspect, 1., 1.)),
        );
    }
    let slope = (top - foot).with_y(0.) / (top.y - foot.y);
    for (v, n) in g.positions[first..].iter_mut().zip(&mut g.normals[first..]) {
        *v = (Vec3::from_array(*v) + slope * (v[1] - foot.y)).to_array();
        let normal = Vec3::from_array(*n);
        *n = (normal - Vec3::Y * normal.dot(slope))
            .normalize()
            .to_array();
    }
}

// Small radiused rectangular sections, with flat bearing surfaces.
pub(super) fn stock(g: &mut Geometry, rings: &[(f32, Vec2)], tf: Transform) {
    const SECTION: [Vec2; 12] = [
        Vec2::new(1., 0.8),
        Vec2::new(0.94, 0.94),
        Vec2::new(0.8, 1.),
        Vec2::new(-0.8, 1.),
        Vec2::new(-0.94, 0.94),
        Vec2::new(-1., 0.8),
        Vec2::new(-1., -0.8),
        Vec2::new(-0.94, -0.94),
        Vec2::new(-0.8, -1.),
        Vec2::new(0.8, -1.),
        Vec2::new(0.94, -0.94),
        Vec2::new(1., -0.8),
    ];
    g.housing_sections(rings, &SECTION, tf, true, None, |_, _| true);
}

#[cfg(test)]
/// Vertical intersections with the actual triangles in a set of material batches.
pub(crate) fn vertical_intersections<'a>(
    geometry: impl IntoIterator<Item = &'a Geometry>,
    xz: Vec2,
) -> Vec<f32> {
    let mut hits = Vec::new();
    for g in geometry {
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from_array(g.positions[i as usize]));
            let (e, f, q) = (b.xz() - a.xz(), c.xz() - a.xz(), xz - a.xz());
            let det = e.perp_dot(f);
            if det.abs() < 1e-11 {
                continue;
            }
            let (u, v) = (q.perp_dot(f) / det, e.perp_dot(q) / det);
            if u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 {
                hits.push(a.y + u * (b.y - a.y) + v * (c.y - a.y));
            }
        }
    }
    hits.sort_by(f32::total_cmp);
    hits.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
    hits
}

/// Occupied 10 mm cells in a side projection of the bottom 320 mm.
#[cfg(test)]
pub(crate) fn silhouette(a: &Assembly) -> [u64; 32] {
    let mut rows = [0; 32];
    for g in a.parts.values() {
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
            for (i, row) in rows.iter_mut().enumerate() {
                let h = (i as f32 + 0.5) * 0.01;
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    if (u.y < h) != (v.y < h) {
                        let z = u.z + (v.z - u.z) * ((h - u.y) / (v.y - u.y));
                        lo = lo.min(z);
                        hi = hi.max(z);
                    }
                }
                if lo <= hi {
                    for j in ((lo * 100. + 32.5).floor() as usize)
                        ..=((hi * 100. + 31.5).floor() as usize).min(63)
                    {
                        *row |= 1 << j;
                    }
                }
            }
        }
    }
    rows
}
