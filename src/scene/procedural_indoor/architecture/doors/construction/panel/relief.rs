use super::*;
use crate::scene::procedural_indoor::architecture::doors::fields::Member;

/// The blank is charted in leaf metres. Turn only the horizontal pieces
/// between the two stiles, including on a leaf with a finger pocket.
pub(super) fn rail_grain(uvs: &mut [[f32; 2]], hole: Rect) {
    for strip in uvs.as_chunks_mut::<4>().0 {
        if strip.iter().all(|uv| uv[1] <= hole.min.y) || strip.iter().all(|uv| uv[1] >= hole.max.y)
        {
            for [u, v] in strip {
                (*u, *v) = (-*v, *u);
            }
        }
    }
}

impl PanelProfile {
    /// Cumulative distances in units of the sampled shoulder and recess.
    /// The raised field returns towards the face without breaching its plane.
    fn section(self) -> &'static [(f32, f32)] {
        match self {
            Self::Chamfer => &[(1., 1.)],
            Self::Square => &[(0.16, 1.)],
            Self::Stepped => &[(0.18, 0.44), (0.76, 0.44), (1., 1.)],
            Self::Raised => &[(0.28, 1.), (0.62, 1.), (1.72, 0.18)],
        }
    }
}

pub(super) fn build(
    g: &mut Geometry,
    leaf: Leaf,
    hole: Rect,
    stock: PanelStock,
    j: &Joinery,
    p: &DoorProgram,
    index: usize,
) {
    let half = leaf.size.z * 0.5;
    let mut cuts = p.finish.is_cut_timber().then(|| {
        TimberCuts::new(
            Joinery::stock_seed(p),
            u64::from_le_bytes(*b"LeafWood") ^ index as u64,
        )
    });
    let section = stock.profile.section();
    stock.members(hole, |kind, rect| {
        for side in [-1., 1.] {
            // Project in leaf coordinates in the winding pass. A separate
            // tangent chart on every bevel would both restart the grain and
            // do work that this single continuous cut would overwrite.
            let origin = cuts.as_mut().map_or(Vec2::ZERO, TimberCuts::origin);
            let along_rail = kind == Member::Rail && cuts.is_some();
            let mut face = |points, normal| {
                let base = g.positions.len();
                g.planar_quad(points, normal, |p, _| {
                    p.map(|xyz| {
                        let chart = if along_rail {
                            Vec2::new(-xyz.y, xyz.x * side)
                        } else {
                            Vec2::new(xyz.x * side, xyz.y)
                        };
                        (origin + chart).to_array()
                    })
                });
                let n = leaf.transform.rotation * Vec3::from_array(g.normals[base]);
                g.normals[base..].fill(n.to_array());
                for p in &mut g.positions[base..] {
                    *p = leaf
                        .transform
                        .transform_point(Vec3::from_array(*p))
                        .to_array();
                }
            };
            let mut at = (rect, half * side);
            if kind == Member::Field {
                let width = j.shoulder.min(rect.size().min_element() * 0.12);
                for &(distance, depth) in section {
                    let next = (
                        inset(rect, width * distance),
                        (half - j.recess * depth) * side,
                    );
                    ring_faces(at, next, side, true, &mut face);
                    at = next;
                }
            }
            face(corners(at.0, at.1), Vec3::Z * side);
        }
    });
}
