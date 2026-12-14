//! Tension across a shirt front. A pointwise offset can leave an undercut
//! even where a single piece of fabric should span neighbouring supports.
//! Work on the sewn surface once, before material splits or skin transfer.
use super::super::{
    garments::{fit::smooth, GarmentCut},
    HumanSurface,
};
use bevy::prelude::*;
use std::sync::OnceLock;

/// Position across the wearer's fitted cross-section. The width for the
/// central pattern piece stops at 85% of the full half-width.
fn across(cut: &GarmentCut, p: Vec3) -> f32 {
    p.x.abs() * 0.85 / cut.fit.front_half_width(p.y).max(0.02)
}

/// Apply the thickness of the fabric along the outside of the garment.
/// Extruding a thick jacket along the anatomical normals can turn adjacent
/// triangles inside out under a breast or where an arm meets the torso.
/// Return the portion still to be applied along the posed skin normal.
pub(super) fn shell(
    cut: &GarmentCut,
    p: Vec3,
    field: f32,
    scale: f32,
    thickness: f32,
    ease: &mut Vec3,
) -> f32 {
    // Preserve the exact evaluation order for garments without a tension
    // program, including their original depth-only suspension.
    let t = (-ease.y / 0.025).clamp(0., 1.);
    let mut forward = thickness * t * t * (3. - 2. * t);
    let mut normal = thickness - forward;
    let height = (p.y - cut.waist) / (cut.chest + 0.03 - cut.waist).max(0.1);
    if cut.program.panel_tension.is_some() && field < 0. && (0.10..1.).contains(&height) {
        let x = across(cut, p);
        let depth = cut.depth_center - p.z;
        let free = smooth(0.015, 0.080, -field);
        let panel = free
            * smooth(0.10, 0.40, height)
            * (1. - smooth(0.83, 1., height))
            * (1. - smooth(0.74, 1.015, x))
            * smooth(-0.020, 0.064, depth);
        if panel > 0. {
            // Turn out toward the side seam and slightly up across the
            // collarbone. Smooth over local folds in the underlying body.
            let lateral = 1.45 * p.x.signum() * smooth(0.28, 1.1, x);
            let tilt = 0.18 * smooth(0.55, 0.88, height);
            let outside = Vec3::new(lateral, tilt, -1.).normalize();
            *ease += outside * (panel * thickness / scale);
            forward *= 1. - panel;
            normal *= 1. - panel;
        }
        // At the armhole the sleeve and body share a vertex ring. Follow the
        // same compressed fold on both sides, independently of bone ownership.
        // A short sleeve can end inside this fold. Apply compression right
        // up to the cuff rather than inflating it near the exposed arm.
        let pinch = smooth(0.71, 0.89, x)
            * (1. - smooth(1.12, 1.36, x))
            * smooth(0.58, 0.72, height)
            * (1. - smooth(0.92, 1., height))
            * (1. - smooth(0.060, 0.120, (depth + 0.020).abs()));
        *ease *= 1. - pinch;
        forward *= 1. - pinch;
        normal *= 1. - pinch;
    }
    ease.z -= forward / scale;
    normal
}

#[derive(Default)]
struct Ring {
    vertex: usize,
    // Warp and weft edges only. A fixed triangulation diagonal would bias
    // the direction of the drape. Keep both triangles for fold protection.
    edges: Vec<usize>,
    faces: Vec<[usize; 2]>,
}

struct Pattern {
    rings: Vec<Ring>,
    vertices: Vec<usize>,
}

fn pattern() -> &'static Pattern {
    static PATTERN: OnceLock<Pattern> = OnceLock::new();
    PATTERN.get_or_init(|| {
        let body = super::reference();
        let (labels, _) = body.bone_hierarchy();
        let bones = super::dominant_bones(body);
        let mut rings = Vec::new();
        let slots: Vec<_> = bones
            .iter()
            .enumerate()
            .map(|(vertex, &b)| {
                let name = &labels[b];
                (name.starts_with("spine") || name.starts_with("breast")).then(|| {
                    rings.push(Ring {
                        vertex,
                        ..default()
                    });
                    rings.len() - 1
                })
            })
            .collect();
        let mut used = vec![false; slots.len()];
        for quad in body.faces_quads().data.as_chunks::<4>().0 {
            let q = quad.map(|i| i as usize);
            for (j, &i) in q.iter().enumerate() {
                if let Some(slot) = slots[i] {
                    let [b, c] = [q[(j + 1) % 4], q[(j + 3) % 4]];
                    used[b] = true;
                    used[c] = true;
                    used[i] = true;
                    rings[slot].edges.extend([b, c]);
                }
            }
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                for (j, &i) in t.iter().enumerate() {
                    if let Some(slot) = slots[i] {
                        rings[slot].faces.push([t[(j + 1) % 3], t[(j + 2) % 3]]);
                    }
                }
            }
        }
        for r in &mut rings {
            r.edges.sort_unstable();
            r.edges.dedup();
        }
        let vertices = (0..used.len()).filter(|&i| used[i]).collect();
        Pattern { rings, vertices }
    })
}

struct Site<'a> {
    ring: &'a Ring,
    base: f32,
    min: f32,
    max: f32,
    rate: f32,
    next: f32,
}

impl Ring {
    fn limits(&self, cloth: &[Vec3], forward: Vec3, gap: f32) -> (f32, f32) {
        let a = cloth[self.vertex];
        // The correction is parallel for all corners. The new area vector
        // is therefore affine in their three displacements. Limit the loss
        // at each corner to 29% so the complete triangle retains at least
        // 13% of its original signed area in its original normal direction.
        let mut min = -(gap - 0.006).clamp(0., 0.017);
        let mut max = 0.017_f32;
        for &[b, c] in &self.faces {
            let n = (cloth[b] - a).cross(cloth[c] - a);
            let change = n.cross(forward).dot(cloth[b] - cloth[c]);
            let budget = 0.29 * n.length_squared();
            if change > 0. {
                min = min.max(-budget / change);
            } else if change < 0. {
                max = max.min(-budget / change);
            }
        }
        (min, max)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn settle(
    cut: &GarmentCut,
    rest: &[Vec3],
    cuts: &[(f32, HumanSurface)],
    skin: &[Vec3],
    cloth: &mut [Vec3],
    forward: Vec3,
    tension: f32,
    depth: &mut [f32],
) {
    let patch = pattern();
    for &i in &patch.vertices {
        depth[i] = forward.dot(cloth[i]);
    }
    let mut sites = Vec::with_capacity(384);
    for r in &patch.rings {
        let i = r.vertex;
        let (distance, surface) = cuts[i];
        if !matches!(surface, HumanSurface::Shirt | HumanSurface::Top) || distance >= -0.015 {
            continue;
        }
        let p = rest[i];
        let front = cut.depth_center - p.z;
        let y = (p.y - cut.waist) / (cut.chest + 0.03 - cut.waist).max(0.1);
        if front <= 0. || !(0.04..0.94).contains(&y) {
            continue;
        }
        let x = across(cut, p);
        let weight = smooth(0.04, 0.23, y)
            * (1. - smooth(0.43, 0.84, y))
            * (1. - smooth(0.56, 0.93, x))
            * smooth(0., 0.045, front)
            * smooth(0.015, 0.080, -distance);
        if weight <= 0. {
            continue;
        }
        let (lo, hi) = r.limits(cloth, forward, (cloth[i] - skin[i]).dot(forward));
        sites.push(Site {
            ring: r,
            base: depth[i],
            min: depth[i] + lo,
            max: depth[i] + hi,
            rate: weight * tension,
            next: depth[i],
        });
    }
    // Synchronous sweeps keep the result independent of vertex traversal.
    for _ in 0..8 {
        for s in &mut sites {
            let mean =
                s.ring.edges.iter().map(|&j| depth[j]).sum::<f32>() / s.ring.edges.len() as f32;
            s.next = depth[s.ring.vertex].lerp(mean, s.rate).clamp(s.min, s.max);
        }
        for s in &sites {
            depth[s.ring.vertex] = s.next;
        }
    }
    for s in sites {
        cloth[s.ring.vertex] += forward * (s.next - s.base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limited_panel_motion_preserves_the_sign_of_every_incident_triangle() {
        let f = Vec3::NEG_Z;
        let mut tested = 0;
        for angle in [-1.50_f32, -1.1, -0.4, 0., 0.2, 0.97, 1.39] {
            let rot = Quat::from_rotation_y(angle);
            for span in [0.0004, 0.003, 0.021, 0.05] {
                let p = [
                    Vec3::ZERO,
                    rot * Vec3::X * span,
                    rot * Vec3::new(span * 0.8, 0.009, -0.005),
                ];
                let n = (p[1] - p[0]).cross(p[2] - p[0]);
                let ranges = [0_usize, 1, 2].map(|i| {
                    Ring {
                        vertex: i,
                        faces: vec![[(i + 1) % 3, (i + 2) % 3]],
                        ..default()
                    }
                    .limits(&p, f, 0.028)
                });
                for bits in 0..8 {
                    let [a, b, c] = [0_usize, 1, 2].map(|i| {
                        p[i] + f * if bits & (1 << i) == 0 {
                            ranges[i].0
                        } else {
                            ranges[i].1
                        }
                    });
                    assert!((b - a).cross(c - a).dot(n) > 0.12 * n.length_squared());
                    tested += 1;
                }
            }
        }
        assert_eq!(tested, 224);
    }
}
