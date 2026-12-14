//! Resting eyelid aperture follows the reference rig around the eyeball centre.
use super::{dominant_bones, AnnyBody, OnceLock};
use bevy::prelude::*;
pub(super) mod closure;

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

fn corner_freedom(relative_x: f32) -> f32 {
    let t = ((0.22 - relative_x.abs()) / 0.14).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Lash roots retain their head attachment at the canthi through a full blink.
/// The reference topology is shared by all phenotypes, just like the skin weights.
pub(super) fn anchor_corners(
    body: &AnnyBody,
    bindings: &mut [super::super::activity::binding::Binding],
) {
    let data = &body.metadata().static_data;
    let points = data.template_vertices.data.as_chunks::<3>().0;
    let heads = data.template_bone_heads.data.as_chunks::<3>().0;
    let labels = body.bone_hierarchy().0;
    let eyes =
        ["eye.L", "eye.R"].map(|n| heads[labels.iter().position(|s| s == n).unwrap()][0] as f32);
    let span = (eyes[0] - eyes[1]).abs();
    for lid in lids(body) {
        let d = (points[lid.index][0] as f32 - eyes[lid.side]) / span;
        bindings[lid.index] = bindings[lid.index].with_lid_freedom(corner_freedom(d), lid.side);
    }
}

/// The iris rotates in the eye chart. A wearer squinting while looking
/// upward can otherwise show a strip of white and no pupil at all. Estimate
/// the angular clearance at this person's upper rim before fitting the
/// orbit. Follow high fixations, preserving natural differences between
/// wide and narrow eyes. The blink is fitted to this new resting aperture.
pub(super) fn follow_gaze(
    points: &[Vec3],
    eyes: [Vec3; 2],
    target: Vec3,
    aperture: &mut [[f32; 2]; 2],
) {
    let pitch = target.y.atan2(target.xz().length());
    for (side, eye) in eyes.into_iter().enumerate() {
        let offset = if eye.distance_squared(points[6768]) < eye.distance_squared(points[0]) {
            6768
        } else {
            0
        };
        let rim = (points[offset] + points[offset + 1]) * 0.5 - eye;
        if pitch < -0.16 {
            // Let a downward glance lower the lash line. Without this
            // adjustment the pupil can disappear behind the lower lid
            // while the upper lid still exposes a wide strip of sclera.
            let rim = (points[offset + 41] + points[offset + 36]) * 0.5 - eye;
            let [upper, lower] = &mut aperture[side];
            let margin = pitch - rim.y.atan2(-rim.z) - *lower;
            let follow = ((0.075 - margin) * 0.88).clamp(0., 0.155);
            *lower = (*lower - follow).max(-0.137);
            *upper = (*upper + 0.4 * follow).min(0.274);
        }
        let upper = &mut aperture[side][0];
        let margin = rim.y.atan2(-rim.z) - *upper - pitch;
        let follow = (0.048 - margin).max(0.) * 0.86;
        *upper = (*upper - follow).max(-0.17);
    }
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
        let bend = corner_freedom(radial.x / span);
        *v +=
            ((upper * radial - radial) * lid.upper + (lower * radial - radial) * lid.lower) * bend;
    }
}

/// Neutral lash-margin separation measured around the actual fitted globe.
/// The upper lid supplies most of the travel; the lower lid rises to meet it.
pub(super) fn blink_angles(posed: &[Vec3], eyes: [Vec3; 2], head_rotation: Quat) -> [[f32; 2]; 2] {
    std::array::from_fn(|side| {
        let eye = eyes[side];
        let offset = if eye.distance_squared(posed[6768]) < eye.distance_squared(posed[0]) {
            6768
        } else {
            0
        };
        let angle = |index: usize| {
            let d = head_rotation.inverse() * (posed[offset + index] - eye);
            d.y.atan2(-d.z)
        };
        let gap = ((angle(0) - angle(41)) + (angle(6) - angle(36))) * 0.5;
        let arc = gap.clamp(0.15, 1.30);
        [0.90 * arc, 0.23 * arc]
    })
}
