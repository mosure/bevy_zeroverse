//! Use the nail beds already modelled on the pinned Anny hand. The two
//! columns of each plate share corners all the way from cuticle to tip.
//! The UV seam changes pigment only, including during digit animation.
use super::*;

pub(super) fn charts() -> &'static [(usize, [Vec2; 4])] {
    static CHARTS: OnceLock<Vec<(usize, [Vec2; 4])>> = OnceLock::new();
    CHARTS.get_or_init(|| {
        let mut out = Vec::with_capacity(96);
        for hand in [0, 6596] {
            // Winding and first corner follow the reference quads. The
            // albedo clamps to a ramp on the bottom edge. Preserve the
            // transverse dimension for repeating normals and roughness.
            let mut band = |face: usize, row: usize, column: usize, first, rows: usize| {
                let mut uv = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(r, c)| {
                    let along = (row + r) as f32 / rows as f32;
                    let across = (column + c) as f32 - 1.;
                    super::super::complexion::nail_uv(along, across)
                });
                uv.rotate_left(first);
                if hand != 0 {
                    uv.swap(1, 3);
                }
                out.push((hand + face, uv));
            };
            // Index through little finger. The fingertip and cuticle loops
            // were added in different blocks of the reference topology.
            for digit in 0..4 {
                let bed = 1718 + 186 * digit;
                let root = 2442 + 38 * digit;
                let tip = 2594 + 38 * digit;
                band(bed, 3, 0, 1, 5);
                band(bed + 1, 3, 1, 2, 5);
                band(bed + 2, 2, 1, 2, 5);
                band(bed + 3, 2, 0, 2, 5);
                band(bed + 4, 0, 0, 2, 5);
                band(bed + 5, 1, 1, 0, 5);
                band(root, 1, 0, 2, 5);
                band(root + 1, 0, 1, 0, 5);
                band(tip, 4, 0, 1, 5);
                band(tip + 1, 4, 1, 2, 5);
            }
            // The broader thumb uses four rows.
            band(2383, 0, 0, 0, 4);
            band(2391, 0, 1, 0, 4);
            band(2392, 3, 0, 1, 4);
            band(2393, 3, 1, 2, 4);
            band(2394, 2, 1, 2, 4);
            band(2395, 2, 0, 2, 4);
            band(2396, 1, 0, 2, 4);
            band(2397, 1, 1, 0, 4);
        }
        out.sort_unstable_by_key(|v| v.0);
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn all_ten_nail_beds_follow_the_distal_phalanx_without_uv_cracks() {
        let body = reference();
        let dominant = dominant_bones(body);
        let (labels, _) = body.bone_hierarchy();
        let faces = body.faces_quads().data.as_chunks::<4>().0;
        let mut samples = BTreeMap::new();
        let mut digits = BTreeMap::<_, usize>::new();
        assert!(charts().windows(2).all(|w| w[0].0 < w[1].0));
        for &(i, uv) in charts() {
            let q = faces[i];
            for (k, point) in q.into_iter().zip(uv) {
                let name = &labels[dominant[k as usize]];
                assert!(
                    name.starts_with("finger") && name.contains("-3."),
                    "{i} {k} {name}"
                );
                *digits.entry(name).or_default() += 1;
                if let Some(previous) = samples.insert(k, point) {
                    assert_eq!(previous, point);
                }
            }
            for [x, y, z] in [[0, 1, 2], [0, 2, 3]] {
                assert!((uv[y] - uv[x]).perp_dot(uv[z] - uv[x]).abs() > 0.002);
            }
        }
        assert_eq!(digits.len(), 10);
        assert_eq!(samples.len(), 2 * (4 * 18 + 15));
        assert_eq!(digits.values().filter(|&&n| n == 40).count(), 8);
        assert_eq!(digits.values().filter(|&&n| n == 32).count(), 2);
    }
}
