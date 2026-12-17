//! Test the emitted surfaces and the actual bone palette. This oracle is
//! independent of the conservative boxes used to admit a seated pose.
use super::*;
use crate::scene::procedural_indoor::{envelope::ray_triangle, objects};

pub(in crate::scene::procedural_indoor::humans) fn crosses(
    a: [Vec3; 3],
    b: [Vec3; 3],
    low: f32,
) -> bool {
    (0..3).any(|i| {
        ray_triangle(a[i], a[(i + 1) % 3] - a[i], b)
            .is_some_and(|t| t <= 1. && a[i].lerp(a[(i + 1) % 3], t).y >= low)
    })
}

// A sleeve can go through an arm support without extending beyond its rear
// silhouette. Intersect the actual triangle edges in both directions. This
// ignores coplanar contact and everything within 5 cm of the seat cushion.
pub(in crate::scene::procedural_indoor::humans) fn upper_contact(
    seat: f32,
    chair: &objects::Assembly,
    body: &HumanAssembly,
) -> bool {
    contact_at(seat, chair, body, None)
}

pub(in crate::scene::procedural_indoor::humans) fn contact_at(
    seat: f32,
    chair: &objects::Assembly,
    body: &HumanAssembly,
    frame: Option<&activity::Frame>,
) -> bool {
    let bounds = |[a, b, c]: [Vec3; 3]| (a.min(b).min(c), a.max(b).max(c));
    // Bucket by height. A typical chair has thousands of triangles but
    // most of its hardware sits entirely below the clothing under test.
    let low = seat + 0.05;
    let band = |y: f32| ((y - low) * 32.) as usize;
    let mut rows: Vec<Vec<_>> = Vec::new();
    for g in chair.parts.values() {
        for &indices in g.indices.as_chunks::<3>().0 {
            let p = indices.map(|i| Vec3::from(g.positions[i as usize]));
            let (a, b) = bounds(p);
            if b.y < low {
                continue;
            }
            let end = band(b.y);
            if rows.len() <= end {
                rows.resize_with(end + 1, Vec::new);
            }
            for row in &mut rows[band(a.y)..=end] {
                row.push((a, b, p));
            }
        }
    }
    let applied = frame.map(|f| {
        let rig = body.activity_skin.as_ref().expect("seated skin");
        let palette: Vec<_> = rig.palette.iter().map(|p| p.matrix(f)).collect();
        (rig, palette)
    });
    let mut posed = Vec::new();
    for (&label, g) in &body.parts {
        if !(label.is_cloth() || matches!(label, HumanSurface::Skin | HumanSurface::Hair)) {
            continue;
        }
        let points = if let Some((rig, palette)) = &applied {
            posed.clear();
            assert_eq!(rig.parts[&label].len(), g.positions.len());
            posed.extend(
                g.positions
                    .iter()
                    .zip(&rig.parts[&label])
                    .map(|(&p, &index)| {
                        palette[index as usize]
                            .transform_point3(Vec3::from(p))
                            .to_array()
                    }),
            );
            &posed
        } else {
            &g.positions
        };
        for &indices in g.indices.as_chunks::<3>().0 {
            let q = indices.map(|i| Vec3::from(points[i as usize]));
            let (lo, hi) = bounds(q);
            if hi.y < low || band(lo.y) >= rows.len() {
                continue;
            }
            let end = band(hi.y).min(rows.len() - 1);
            for &(a, b, p) in rows[band(lo.y)..=end].iter().flatten() {
                if hi.cmplt(a).any() || lo.cmpgt(b).any() {
                    continue;
                }
                if crosses(p, q, low) || crosses(q, p, low) {
                    return true;
                }
            }
        }
    }
    false
}
