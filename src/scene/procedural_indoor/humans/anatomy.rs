//! Semantic regions on the pinned Anny fullbody_default quad topology.
//! Skinning weights describe deformation, not tissue: the oris influence also
//! covers philtrum/chin, and metacarpals belong to the uncovered palm.
//! This small vermilion mask follows existing mouth edge loops through every
//! phenotype and pose, without adding coincident coloured geometry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum MouthRegion {
    Skin,
    Lip(u8),
    Lining,
}

/// The connected inner mouth behind the vermilion. This component ends at
/// the inner edge loop. The disconnected tongue and exterior skin are separate.
/// A topology test flood-fills the installed reference independently.
const INNER_RANGES: &[(usize, usize)] = &[
    (266, 266),
    (270, 270),
    (272, 272),
    (277, 277),
    (335, 336),
    (339, 429),
    (431, 434),
    (436, 437),
    (439, 445),
    (447, 448),
    (450, 456),
    (458, 460),
    (462, 489),
    (3258, 3282),
    (3332, 3356),
    (4912, 4922),
    (4927, 4942),
    (6870, 6870),
    (6874, 6874),
    (6880, 6881),
    (6939, 6939),
    (6943, 6943),
    (6945, 6949),
    (6951, 7036),
    (7038, 7046),
    (7048, 7059),
    (7061, 7088),
    (9854, 9878),
    (9928, 9952),
    (11613, 11623),
    (11628, 11642),
    (13315, 13315),
    (13330, 13331),
];

pub(super) fn mouth_region(i: usize) -> MouthRegion {
    static REGIONS: [MouthRegion; 13332] = {
        let mut map = [MouthRegion::Skin; 13332];
        let mut i = 0;
        while i < INNER_RANGES.len() {
            let (mut k, end) = INNER_RANGES[i];
            while k <= end {
                map[k] = MouthRegion::Lining;
                k += 1;
            }
            i += 1;
        }
        i = 0;
        while i < LIP_FACES.len() {
            map[LIP_FACES[i]] = MouthRegion::Lip(i as u8);
            i += 1;
        }
        map
    };
    REGIONS.get(i).copied().unwrap_or(MouthRegion::Skin)
}

/// UVs fixed on the neutral topology, so mouth width, fullness and expression
/// deform the drawn border along with the wearer's lips. Anny is Z-up.
pub(super) fn lip_uvs(faces: &[i64], template: &[f64]) -> Vec<[bevy::math::Vec2; 4]> {
    use bevy::math::Vec2;
    let p = template.as_chunks::<3>().0;
    let center_x = ((p[379][0] + p[7123][0]) * 0.5) as f32;
    let center_z = ((p[520][2] + p[540][2]) * 0.5) as f32;
    let half_width = ((p[379][0] - p[7123][0]).abs() * 0.5) as f32;
    lip_quads(faces)
        .map(|q| {
            q.map(|i| {
                let [x, _, z] = p[i as usize];
                super::complexion::lip_uv(
                    Vec2::new(center_x - x as f32, z as f32 - center_z) / half_width,
                )
            })
        })
        .collect()
}
pub(super) fn lip_quads(faces: &[i64]) -> impl Iterator<Item = &[i64; 4]> {
    let quads = faces.as_chunks::<4>().0;
    LIP_FACES.iter().filter_map(move |&i| quads.get(i))
}
pub(super) fn lip_bounds(
    vertices: &[bevy::math::Vec3],
    faces: &[i64],
) -> (bevy::math::Vec3, bevy::math::Vec3) {
    use bevy::math::Vec3;
    lip_quads(faces)
        .flatten()
        .map(|&i| vertices[i as usize])
        .fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        )
}
const LIP_FACES: &[usize] = &[
    260, 262, 263, 264, 265, 267, 268, 269, 271, 273, 274, 275, 276, 278, 279, 280, 283, 284, 287,
    288, 289, 290, 291, 292, 293, 295, 296, 297, 298, 299, 305, 306, 307, 311, 312, 313, 314, 318,
    319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 337, 338, 430,
    435, 438, 446, 449, 494, 3253, 3254, 3255, 3256, 3257, 3283, 3284, 3285, 3286, 3287, 3288,
    3327, 3328, 3329, 3330, 3331, 3357, 3358, 3359, 3360, 3361, 3362, 4871, 4881, 4883, 4885, 4886,
    4887, 4888, 4889, 4904, 4905, 4907, 4910, 4911, 6864, 6866, 6867, 6868, 6869, 6871, 6872, 6873,
    6875, 6876, 6877, 6878, 6879, 6882, 6883, 6884, 6887, 6888, 6891, 6892, 6893, 6894, 6895, 6896,
    6897, 6899, 6900, 6901, 6902, 6903, 6909, 6910, 6911, 6915, 6916, 6917, 6918, 6922, 6923, 6924,
    6925, 6926, 6927, 6928, 6929, 6930, 6931, 6932, 6933, 6934, 6935, 6936, 6937, 6938, 6940, 6941,
    6942, 6944, 6950, 7047, 7093, 9849, 9850, 9851, 9852, 9853, 9879, 9880, 9881, 9882, 9883, 9884,
    9923, 9924, 9925, 9926, 9927, 9953, 9954, 9955, 9956, 9957, 9958, 11573, 11582, 11584, 11586,
    11587, 11588, 11589, 11590, 11605, 11606, 11608, 11611, 11612, 11643, 13316, 13317,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::complexion::{lip_point, LipPigment};
    use std::collections::{HashMap, HashSet};

    #[test]
    fn pigment_fades_before_the_actual_skin_border_and_only_the_enclosed_oral_component_is_lined() {
        let reference = crate::procedural_human::reference::get().unwrap();
        let body = &reference.body;
        let flat = &body.faces_quads().data;
        let quads = flat.as_chunks::<4>().0;
        let uvs = lip_uvs(flat, &body.metadata().static_data.template_vertices.data);
        let edge = |a: i64, b: i64| (a.min(b), a.max(b));
        let mut edges = HashMap::<_, Vec<usize>>::new();
        for (i, q) in quads.iter().enumerate() {
            for k in 0..4 {
                edges.entry(edge(q[k], q[(k + 1) % 4])).or_default().push(i);
            }
        }
        let mut inside = HashSet::from([340]);
        let mut stack = vec![340];
        while let Some(i) = stack.pop() {
            let q = quads[i];
            for k in 0..4 {
                for &j in &edges[&edge(q[k], q[(k + 1) % 4])] {
                    if !matches!(mouth_region(j), MouthRegion::Lip(_)) && inside.insert(j) {
                        stack.push(j);
                    }
                }
            }
        }
        assert_eq!(inside.len(), 452);
        for i in 0..quads.len() {
            assert_eq!(inside.contains(&i), mouth_region(i) == MouthRegion::Lining);
        }

        let pigment = LipPigment {
            oral: None,
            border_softness: 0.03,
            upper_shade: 0.19,
            lower_flush: 0.34,
        };
        let mut outer = 0;
        let mut inner = 0;
        let mut peak = 0_f32;
        for (slot, &i) in LIP_FACES.iter().enumerate() {
            let q = quads[i];
            for k in 0..4 {
                let j = (k + 1) % 4;
                let sides = &edges[&edge(q[k], q[j])];
                assert_eq!(sides.len(), 2);
                if sides.iter().any(|&f| mouth_region(f) == MouthRegion::Skin) {
                    outer += 1;
                    for n in 0..=32 {
                        peak =
                            peak.max(pigment.coverage(lip_point(
                                uvs[slot][k].lerp(uvs[slot][j], n as f32 / 32.),
                            )));
                    }
                } else if sides.iter().any(|f| inside.contains(f)) {
                    inner += 1;
                }
            }
        }
        assert_eq!((outer, inner), (54, 48));
        assert!(peak < 0.001, "outer skin boundary retained {peak} pigment");
        println!("{} samples on {outer} outer edges, max residual pigment {peak:.6}, {inner} lining edges, {} enclosed quads",outer*33,inside.len());
    }
}
