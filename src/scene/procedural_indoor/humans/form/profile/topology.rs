//! Persistent masks for the installed fullbody_default mesh.
use super::{lobe, smooth};
use crate::scene::procedural_indoor::humans::anatomy::{mouth_region, MouthRegion};
use bevy::prelude::*;
use burn_human::AnnyBody;
use std::sync::OnceLock;

pub(super) struct Weights {
    pub(super) nose: Vec<(usize, Vec2)>,
    pub(super) ears: [Vec<usize>; 2],
    pub(super) vestibules: [Vestibule; 2],
}

pub(super) struct Vestibule {
    pub(super) vertices: Vec<(usize, f32)>,
    walls: Vec<([usize; 3], Vec2)>,
    pub(super) rim: Vec<usize>,
    pub(super) faces: Vec<(usize, [f32; 4])>,
}

impl Vestibule {
    /// Travel along one axis makes each triangle's area vector linear in depth.
    /// A narrow opening limits only its own travel, retaining its winding and
    /// at least 15% of each wall triangle's initial projected area.
    pub(super) fn depth_and_area(
        &self,
        points: &[Vec3],
        inward: Vec3,
        requested: f32,
    ) -> (f32, f32) {
        let mut depth = requested;
        let mut twice_area = 0.;
        for &(ids, dw) in &self.walls {
            let [a, b, c] = ids.map(|i| points[i]);
            let (u, v) = (b - a, c - a);
            let normal = u.cross(v);
            twice_area -= normal.dot(inward);
            let slope = (u * dw.y - v * dw.x).cross(inward).dot(normal);
            let margin = 0.85 * normal.length_squared();
            if slope * depth < -margin {
                depth = -margin / slope;
            }
        }
        (depth, twice_area * 0.5)
    }
}

pub(super) fn weights(body: &AnnyBody) -> &'static Weights {
    static MAP: OnceLock<Weights> = OnceLock::new();
    MAP.get_or_init(|| {
        let reference = &body.metadata().static_data;
        let to_bevy = |p: &[f64; 3]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
        let labels = body.bone_hierarchy().0;
        let heads = reference.template_bone_heads.data.as_chunks::<3>().0;
        let eye = |name| to_bevy(&heads[labels.iter().position(|n| n == name).unwrap()]);
        let origin = (eye("eye.L") + eye("eye.R")) * 0.5;
        let mut nose = Vec::new();
        let mut ears: [Vec<usize>; 2] = Default::default();
        let mut mouth = vec![false; reference.template_vertices.data.len() / 3];
        for (face, q) in body
            .faces_quads()
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            if mouth_region(face) != MouthRegion::Skin {
                for &i in q {
                    mouth[i as usize] = true;
                }
            }
        }
        for (i, p) in reference
            .template_vertices
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            let p = to_bevy(p) - origin;
            let x = p.x.abs();
            let bridge =
                lobe(p.y, -0.017, 0.029) * lobe(x, 0., 0.017) * smooth((-0.012 - p.z) / 0.013);
            let tip =
                lobe(p.y, -0.0385, 0.022) * lobe(x, 0., 0.019) * smooth((-0.025 - p.z) / 0.015);
            if bridge + tip > 0. && !mouth[i] {
                nose.push((i, Vec2::new(bridge, tip)));
            }
            if x > 0.045 && (-0.080..0.045).contains(&p.y) && (0.018..0.125).contains(&p.z) {
                ears[usize::from(p.x < 0.)].push(i);
            }
        }
        // Each opening already has nested edge loops. Move the closed floor
        // and its adjacent wall together, with zero displacement at the rim.
        let vestibules = [381..=398, 7125..=7142].map(|floor| {
            let mut ring = std::collections::BTreeSet::new();
            for q in body.faces_quads().data.as_chunks::<4>().0 {
                for j in 0..4 {
                    let i = q[j] as usize;
                    if floor.contains(&i) {
                        for &k in &[q[(j + 1) % 4] as usize, q[(j + 3) % 4] as usize] {
                            if !floor.contains(&k) {
                                ring.insert(k);
                            }
                        }
                    }
                }
            }
            let center = floor.end() - 3;
            let vertices: Vec<_> = ring
                .into_iter()
                .map(|i| (i, 0.36))
                .chain(floor.map(|i| (i, if i >= center { 1. } else { 0.78 })))
                .collect();
            let mut weights = vec![0.; reference.template_vertices.data.len() / 3];
            for &(i, w) in &vertices {
                weights[i] = w;
            }
            let mut walls = Vec::new();
            let mut rim = std::collections::BTreeSet::new();
            let mut faces = Vec::new();
            for (face, q) in body
                .faces_quads()
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                let w = q.map(|i| weights[i as usize]);
                if !w.iter().any(|&v| v > 0.) {
                    continue;
                }
                faces.push((face, w));
                for (&i, w) in q.iter().zip(w) {
                    if w == 0. {
                        rim.insert(i as usize);
                    }
                }
                for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                    let tri = tri.map(|i| i as usize);
                    let [a, b, c] = tri.map(|i| weights[i]);
                    walls.push((tri, Vec2::new(b - a, c - a)));
                }
            }
            Vestibule {
                vertices,
                walls,
                rim: rim.into_iter().collect(),
                faces,
            }
        });
        Weights {
            nose,
            ears,
            vestibules,
        }
    })
}
