//! Resting eyelid aperture follows the reference rig around the eyeball centre.
use super::{dominant_bones, AnnyBody, OnceLock};
use bevy::prelude::*;

struct LidVertex {
    index: usize,
    side: usize,
    upper: f32,
    lower: f32,
}

fn lids(body: &AnnyBody) -> &'static [LidVertex] {
    static LIDS: OnceLock<Box<[LidVertex]>> = OnceLock::new();
    LIDS.get_or_init(|| {
        let names = body.bone_hierarchy().0;
        let bone = |name| names.iter().position(|v| v == name).unwrap();
        let eyes = [bone("eye.L"), bone("eye.R")];
        let upper = [bone("orbicularis03.L"), bone("orbicularis03.R")];
        let lower = [bone("orbicularis04.L"), bone("orbicularis04.R")];
        let dominant = dominant_bones(body);
        let mut globe = vec![false; dominant.len()];
        for quad in body.faces_quads().data.as_chunks::<4>().0 {
            if eyes.contains(&dominant[quad[0] as usize]) {
                for &i in quad {
                    globe[i as usize] = true;
                }
            }
        }
        let (ids, weights) = body.skinning_bindings();
        let n = *ids.shape.last().unwrap();
        let mut result = Vec::new();
        for (index, (ids, ws)) in ids
            .data
            .chunks_exact(n)
            .zip(weights.data.chunks_exact(n))
            .enumerate()
        {
            if globe[index] {
                continue;
            }
            for side in 0..2 {
                let weight = |bone: usize| {
                    ids.iter()
                        .zip(ws)
                        .filter(|(id, _)| **id == bone as i64)
                        .map(|(_, w)| *w as f32)
                        .sum::<f32>()
                };
                let (upper, lower) = (weight(upper[side]), weight(lower[side]));
                if upper + lower > 0. {
                    result.push(LidVertex {
                        index,
                        side,
                        upper,
                        lower,
                    });
                }
            }
        }
        result.into()
    })
}

/// Pigment tapers to zero on both sides of the actual lash roots and before
/// the tear duct. These vertices lie on the pinned Anny outer eyelid edge
/// loops. The signed weight distinguishes upper from lower without allocating
/// another material or overlaying a face on the fitted skin.
pub(super) fn margins(body: &AnnyBody) -> &'static [(usize, [f32; 4])] {
    static MARGINS: OnceLock<Vec<(usize, [f32; 4])>> = OnceLock::new();
    MARGINS.get_or_init(|| {
        let mut weights = vec![0.; body.metadata().static_data.template_vertices.data.len() / 3];
        for mirror in [0, 6768] {
            for (i, w) in [
                (60, 0.10),
                (57, 0.42),
                (54, 0.76),
                (1, 0.87),
                (0, 0.95),
                (6, 1.0),
                (9, 0.96),
                (12, 0.76),
                (15, 0.40),
                (18, 0.12),
                (53, -0.06),
                (50, -0.26),
                (47, -0.45),
                (44, -0.61),
                (41, -0.72),
                (36, -0.84),
                (33, -0.92),
                (30, -0.76),
                (27, -0.42),
                (24, -0.14),
            ] {
                weights[i + mirror] = w;
            }
        }
        body.faces_quads()
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, q)| {
                let w = q.map(|v| weights[v as usize]);
                w.iter().any(|&v| v != 0.).then_some((i, w))
            })
            .collect()
    })
}

pub(super) fn fit(body: &AnnyBody, points: &mut [Vec3], eyes: [Vec3; 2], aperture: [[f32; 2]; 2]) {
    let rotations = aperture
        .map(|[upper, lower]| [Quat::from_rotation_x(-upper), Quat::from_rotation_x(lower)]);
    let span = eyes[0].distance(eyes[1]);
    for lid in lids(body) {
        let [upper, lower] = rotations[lid.side];
        let v = &mut points[lid.index];
        let radial = *v - eyes[lid.side];
        // Both lids attach at the inner and outer canthi. Rotating their tiny
        // shared corner triangles through the full aperture can invert them.
        let t = ((0.22 - radial.x.abs() / span) / 0.14).clamp(0., 1.);
        let bend = t * t * (3. - 2. * t);
        *v +=
            ((upper * radial - radial) * lid.upper + (lower * radial - radial) * lid.lower) * bend;
    }
}
