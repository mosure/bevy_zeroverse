//! Exposed ground between buildings. Every adjoining patch shares its
//! endpoints, including the corners of stepped returns. Subdividing only
//! one side of a long edge can expose the sky through a subpixel crack.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::construction::EXTERIOR_APRON_Y, geometry::Geometry,
};

fn corners(r: Rect) -> [Vec2; 4] {
    [
        r.lo,
        Vec2::new(r.lo.x, r.hi.y),
        r.hi,
        Vec2::new(r.hi.x, r.lo.y),
    ]
}

fn top(g: &mut Geometry, p: Vec2) -> u32 {
    let i = g.positions.len() as u32;
    g.positions.push([p.x, GRADE, p.y]);
    g.normals.push(Vec3::Y.to_array());
    g.uvs.push([p.x, -p.y]);
    i
}

pub(super) fn append(
    g: &mut Geometry,
    plots: &[(Rect, Option<Forecourt>)],
    mut foundation: Option<&mut Vec<[Vec3; 2]>>,
) {
    let mut bounds = Rect {
        lo: Vec2::splat(f32::INFINITY),
        hi: Vec2::splat(f32::NEG_INFINITY),
    };
    for &(rect, _) in plots {
        bounds.lo = bounds.lo.min(rect.lo);
        bounds.hi = bounds.hi.max(rect.hi);
    }
    let mut cuts = Vec::with_capacity(6);
    for &(rect, field) in plots {
        let outer = corners(rect);
        let rim = outer.map(|p| top(g, p));
        // Join the four corners of the depression directly to those
        // of its plot. On unbroken ground the four fans share a centre.
        let inner = if let Some(c) = field {
            let ring = corners(c.rect);
            let at = |p: Vec2, depth: f32| Vec3::new(p.x, GRADE - depth, p.y);
            let bottom = ring.map(|p| at(p, c.paving.relief));
            g.vertex_quad(bottom, [Vec3::Y; 4], ring.map(|p| [p.x, -p.y]));
            for i in 0..4 {
                let j = (i + 1) % 4;
                g.metric_quad(
                    [at(ring[i], 0.), at(ring[j], 0.), bottom[j], bottom[i]],
                    [Vec3::X, Vec3::NEG_Z, Vec3::NEG_X, Vec3::Z][i],
                );
            }
            ring.map(|p| top(g, p))
        } else {
            [top(g, rect.lo.midpoint(rect.hi)); 4]
        };
        for i in 0..4 {
            let j = (i + 1) % 4;
            let fixed = i % 2;
            let along = 1 - fixed;
            cuts.clear();
            for &(neighbor, _) in plots {
                if neighbor.lo[fixed] == outer[i][fixed] || neighbor.hi[fixed] == outer[i][fixed] {
                    for t in [neighbor.lo[along], neighbor.hi[along]] {
                        if t > rect.lo[along] && t < rect.hi[along] {
                            cuts.push(t);
                        }
                    }
                }
            }
            cuts.sort_unstable_by(f32::total_cmp);
            cuts.dedup();
            if i >= 2 {
                cuts.reverse();
            }
            let mut prev = rim[i];
            let mut p = outer[i];
            for t in cuts.iter().copied().chain([outer[j][along]]) {
                let mut q = p;
                q[along] = t;
                let next = if q == outer[j] { rim[j] } else { top(g, q) };
                g.indices.extend([prev, next, inner[i]]);
                // Only a building edge needs a return. A raised foundation
                // reuses this exact boundary in the room's coordinates.
                let shared = |(r, _): &(Rect, Option<Forecourt>)| {
                    let facing = if p[fixed] == rect.lo[fixed] {
                        r.hi
                    } else {
                        r.lo
                    };
                    facing[fixed] == p[fixed]
                        && r.lo[along] <= p[along].min(t)
                        && r.hi[along] >= p[along].max(t)
                };
                if p[fixed] != bounds.lo[fixed]
                    && p[fixed] != bounds.hi[fixed]
                    && !plots.iter().any(shared)
                {
                    let a = Vec3::from(g.positions[prev as usize]);
                    let b = Vec3::from(g.positions[next as usize]);
                    if let Some(edges) = &mut foundation {
                        edges.push([a, b]);
                    } else {
                        let foot = |p: Vec3| Vec3::new(p.x, EXTERIOR_APRON_Y, p.z);
                        g.metric_quad([b, a, foot(a), foot(b)], (b - a).cross(Vec3::Y));
                    }
                }
                prev = next;
                p = q;
            }
            if field.is_some() {
                g.indices.extend([rim[j], inner[j], inner[i]]);
            }
        }
    }
}
