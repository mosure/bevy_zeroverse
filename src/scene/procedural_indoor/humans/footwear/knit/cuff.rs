//! Join a regular shoe last to the actual, irregular shin cut. Retain
//! the rigid foot on the lower edge and the garment weights on the upper.
use super::super::{Geometry, HumanAssembly, HumanSurface, SIDES, TAU};
use crate::scene::procedural_indoor::humans::garments::{GarmentCut, GarmentVertex};
use bevy::prelude::*;

#[derive(Default)]
pub(in super::super::super) struct Cuffs([Cuff; 2]);

#[derive(Default)]
pub(in super::super) struct Cuff {
    rim: Vec<GarmentVertex>,
    pub(super) bottom: Vec<[f32; 3]>,
}

impl Cuffs {
    pub(in super::super::super) fn fit(
        cut: &mut GarmentCut,
        vertices: &[Vec3],
        raise: f32,
    ) -> Self {
        // The ribbing really reaches higher on a taller sock. Avoid slicing
        // through a vertex where a sliver of shin can vanish at the area cutoff.
        let desired = cut.shoe_top + (raise - 0.013) * 0.42;
        let mut levels: Vec<_> = vertices
            .iter()
            .map(|v| v.y)
            .filter(|y| (y - desired).abs() < 0.003)
            .collect();
        levels.sort_unstable_by(f32::total_cmp);
        let mut y = desired;
        for h in levels {
            if (h - y).abs() < 0.00015 {
                y = h + 0.00015;
            }
        }
        cut.shoe_top = y;
        // Keep a turn-up or sock band above the opening around the whole
        // ankle. The planes can tilt inwards on bowed or wide stances.
        let clear = |(p, n): &mut (Vec3, Vec3)| {
            p.y =
                p.y.max(y + 0.010 + 0.08 * n.xz().length() / n.y.abs().max(0.5));
        };
        cut.leg_cuffs.iter_mut().for_each(clear);
        if let Some(tops) = &mut cut.sock_tops {
            tops.iter_mut().for_each(clear);
        }
        Self::default()
    }

    pub(in super::super::super) fn collect(&mut self, legs: &[GarmentVertex], level: f32) {
        for &v in legs {
            if (v.rest.y - level).abs() > 1e-7 {
                continue;
            }
            let rim = &mut self.0[usize::from(v.rest.x > 0.)].rim;
            if !rim.iter().any(|p| p.rest == v.rest) {
                rim.push(v);
            }
        }
    }

    pub(in super::super) fn at(&mut self, ankle: Vec3) -> Option<&mut Cuff> {
        let c = &mut self.0[usize::from(ankle.x > 0.)];
        (c.rim.len() >= 3).then_some(c)
    }
}

impl Cuff {
    pub(in super::super) fn connect(
        &self,
        mesh: &mut HumanAssembly,
        inverse: Mat4,
        transform: Mat4,
    ) {
        // Both contours surround the ankle joint. Use that single pole
        // to avoid pulling the fabric sideways toward a high density
        // of vertices on the shin. Work before skinning and foot yaw.
        // The instep sits forward of the heel pocket. Use the actual
        // side seam as the angular origin on both rings.
        let first = Vec3::from_array(self.bottom[0]);
        let seam = first.z.atan2(first.x);
        let phase = |p: Vec3| (p.z.atan2(p.x) - seam).rem_euclid(TAU);
        let mut rim: Vec<_> = self
            .rim
            .iter()
            .map(|v| {
                let p = inverse.transform_point3(v.rest);
                (phase(p), v)
            })
            .collect();
        rim.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // Start on either side of the UV seam, whichever is closest.
        if TAU - rim.last().unwrap().0 < rim[0].0 {
            rim.rotate_right(1);
            rim[0].0 -= TAU;
        }
        rim.push((rim[0].0 + TAU, rim[0].1));
        let mut g = Geometry::default();
        let mut u = 0.;
        let mut prev = first;
        let bottom: Vec<_> = self
            .bottom
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let p = Vec3::from_array(v);
                u += p.distance(prev);
                prev = p;
                g.positions.push(transform.transform_point3(p).to_array());
                g.uvs.push([u, 0.]);
                if i == SIDES {
                    TAU
                } else {
                    phase(p)
                }
            })
            .collect();
        let base = g.positions.len();
        let y = Vec3::from_array(self.bottom[0]).y;
        for &(angle, p) in &rim {
            g.positions.push(p.position.to_array());
            g.uvs
                .push([u * angle / TAU, inverse.transform_point3(p.rest).y - y]);
        }
        // Zip the two boundaries in order of edge midpoint angle. Neither
        // side needs extra vertices which could split in a deep knee bend.
        let (mut lo, mut hi) = (0, 0);
        while lo < SIDES || hi < self.rim.len() {
            let a = lo as u32;
            let b = (base + hi) as u32;
            if hi == self.rim.len()
                || (lo < SIDES && bottom[lo] + bottom[lo + 1] < rim[hi].0 + rim[hi + 1].0)
            {
                g.indices.extend([a, b, a + 1]);
                lo += 1;
            } else {
                g.indices.extend([a, b, b + 1]);
                hi += 1;
            }
        }
        let mut normals = vec![Vec3::ZERO; g.positions.len()];
        for face in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = face.map(|i| Vec3::from_array(g.positions[i as usize]));
            let n = (b - a).cross(c - a);
            for &i in face {
                normals[i as usize] += n;
            }
        }
        for (i, j) in [(0, SIDES), (base, base + hi)] {
            let n = normals[i] + normals[j];
            normals[i] = n;
            normals[j] = n;
        }
        g.normals = normals
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
        let surface = HumanSurface::ShoeDetail;
        let first = mesh.part(surface).positions.len();
        mesh.part(surface).append(g);
        mesh.record_bindings(surface, first + base, rim.iter().map(|(_, v)| v.binding));
    }
}
