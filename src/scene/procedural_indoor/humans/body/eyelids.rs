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

pub(super) fn fit(body: &AnnyBody, points: &mut [Vec3], eyes: [Vec3; 2], aperture: [f32; 2]) {
    let upper = Quat::from_rotation_x(-aperture[0]);
    let lower = Quat::from_rotation_x(aperture[1]);
    let span = eyes[0].distance(eyes[1]);
    for lid in lids(body) {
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
