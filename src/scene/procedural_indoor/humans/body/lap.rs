//! Fit resting palms to the shaped upper leg before grounding the skin.
use super::super::poses::{lap::palm_down, two_bone, LAP_FIT_TRAVEL_M};
use super::*;

pub(super) fn settle(
    h: &IndoorHuman,
    joints: &mut [Vec3],
    posed: &[Vec3],
    body: &AnnyBody,
    dominant: &[usize],
) -> [bool; 2] {
    let (labels, _) = body.bone_hierarchy();
    let mut changed = [false; 2];
    for (arm, adjusted) in changed.iter_mut().enumerate() {
        if h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]) || !palm_down(h, joints, arm) {
            continue;
        }
        static THIGHS: OnceLock<Vec<[usize; 4]>> = OnceLock::new();
        let quads = THIGHS.get_or_init(|| {
            body.faces_quads()
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|q| q.map(|i| i as usize))
                .filter(|q| {
                    q.iter()
                        .any(|&i| labels[dominant[i]].starts_with("upperleg"))
                })
                .collect()
        });
        let hand = &hand_vertices(dominant, labels)[arm];
        let Some(gap) = skin_gap(posed, hand, quads) else {
            continue;
        };
        // Straight trousers bridge the inward curve of the bare thigh.
        // Include that span and the folded cloth above the normal shell.
        let ease = h.appearance.as_ref().map_or(0.016, |a| {
            a.garment.trouser_ease + 0.016 * a.garment.leg_straightness
        });
        let relaxed = h
            .pose_program
            .as_ref()
            .is_some_and(|p| p.resting_spread.is_some());
        let (fold, lower) = if relaxed {
            (0.010, 0.028)
        } else {
            (0.016, 0.016)
        };
        let dy = (ease + fold - gap).clamp(-lower, LAP_FIT_TRAVEL_M);
        if dy.abs() < 0.002 {
            continue;
        }
        let k = 5 + 4 * arm;
        let (root, elbow, wrist) = (joints[k], joints[k + 1], joints[k + 2]);
        let upper = elbow.distance(root);
        let lower = wrist.distance(elbow);
        let pole = elbow - (root + wrist) * 0.5;
        // Rare nearly straight arms can swing farther at the elbow. Limit the
        // entire chain to its reserved envelope with one bounded retry.
        for fraction in [1., 0.5] {
            let (e, w) = two_bone(root, wrist + Vec3::Y * dy * fraction, pole, upper, lower);
            if e.distance(elbow).max(w.distance(wrist)) <= LAP_FIT_TRAVEL_M + 1e-5 {
                let palm = joints[k + 3];
                joints[k + 2] = w;
                joints[k + 3] += w - wrist;
                // Keep the orientation used to measure the gap. Crossing
                // the edge of the lap here would turn and curl the fingers
                // again during the second skinning pass.
                if relaxed && !palm_down(h, joints, arm) {
                    joints[k + 2] = wrist;
                    joints[k + 3] = palm;
                    continue;
                }
                joints[k + 1] = e;
                *adjusted = true;
                break;
            }
        }
    }
    changed
}

/// Original nonzero skin weights, including minor influences at the shoulder.
/// Only vertices driven by a corrected chain need a second skinning pass.
pub(super) fn arm_vertices(body: &AnnyBody) -> &'static [Vec<usize>; 2] {
    static ARMS: OnceLock<[Vec<usize>; 2]> = OnceLock::new();
    ARMS.get_or_init(|| {
        let (names, parents) = body.bone_hierarchy();
        let mut sides = vec![0u8; names.len()];
        for (i, name) in names.iter().enumerate() {
            sides[i] = if name.starts_with("upperarm")
                || name.starts_with("lowerarm")
                || name.starts_with("wrist")
            {
                if name.ends_with(".L") {
                    1
                } else {
                    2
                }
            } else if parents[i] >= 0 {
                sides[parents[i] as usize]
            } else {
                0
            };
        }
        let (ids, weights) = body.skinning_bindings();
        let n = *ids.shape.last().unwrap();
        let mut arms = [Vec::new(), Vec::new()];
        for (i, (bones, weights)) in ids
            .data
            .chunks_exact(n)
            .zip(weights.data.chunks_exact(n))
            .enumerate()
        {
            let mask = bones
                .iter()
                .zip(weights)
                .filter(|(b, w)| **b >= 0 && **w > 0.)
                .fold(0, |mask, (&b, _)| mask | sides[b as usize]);
            for (arm, indices) in arms.iter_mut().enumerate() {
                if mask & (1 << arm) != 0 {
                    indices.push(i);
                }
            }
        }
        arms
    })
}

/// Test the underside of the skinned hand against actual leg triangles. Each
/// projected bin keeps its lowest hand vertex, including curved fingertips.
fn skin_gap(points: &[Vec3], hand: &[usize], quads: &[[usize; 4]]) -> Option<f32> {
    const N: usize = 8;
    let mut low = Vec2::splat(f32::INFINITY);
    let mut high = Vec2::splat(f32::NEG_INFINITY);
    for &i in hand {
        low = low.min(points[i].xz());
        high = high.max(points[i].xz());
    }
    let stride = Vec2::splat(N as f32) / (high - low).max(Vec2::splat(1e-5));
    let cell = |p: Vec2| {
        ((p - low) * stride)
            .as_uvec2()
            .min(UVec2::splat(N as u32 - 1))
            .as_usizevec2()
    };
    let mut pads = [[Vec3::splat(f32::INFINITY); N]; N];
    for &i in hand {
        let p = points[i];
        let c = cell(p.xz());
        if p.y < pads[c.y][c.x].y {
            pads[c.y][c.x] = p;
        }
    }
    let mut gap = f32::INFINITY;
    for &q in quads {
        let [a, b, c, d] = q.map(|i| points[i]);
        let lo = a.min(b).min(c).min(d).xz();
        let hi = a.max(b).max(c).max(d).xz();
        if hi.cmplt(low).any() || lo.cmpgt(high).any() {
            continue;
        }
        let (lo, hi) = (cell(lo), cell(hi));
        for (ab, ac) in [(b - a, c - a), (c - a, d - a)] {
            let det = ab.xz().perp_dot(ac.xz());
            if det.abs() < 1e-9 {
                continue;
            }
            for row in &pads[lo.y..=hi.y] {
                for p in &row[lo.x..=hi.x] {
                    if !p.y.is_finite() {
                        continue;
                    }
                    let at = p.xz() - a.xz();
                    let u = at.perp_dot(ac.xz()) / det;
                    let v = ab.xz().perp_dot(at) / det;
                    if u >= 0. && v >= 0. && u + v <= 1. {
                        gap = gap.min(p.y - a.y - u * ab.y - v * ac.y);
                    }
                }
            }
        }
    }
    gap.is_finite().then_some(gap)
}
