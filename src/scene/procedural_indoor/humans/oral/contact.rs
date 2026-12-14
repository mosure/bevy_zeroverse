//! Fit the two inner lip edges to a shared, shallow crease at rest. The
//! Anny template has more samples along the upper edge than the lower one.
//! Preserve its smile line, width and Cupid's bow and leave the jaw free to
//! open. Only the wet margin moves, never the outline of the lips.
use super::super::activity::binding::Binding;
use bevy::prelude::*;

/// Each outer lip corner has a second sample less than half a millimetre
/// away. Different jaw influences there can flip the tiny triangle between
/// them on an open vowel. Let the two share the same corner motion.
pub(in super::super) fn bind(weights: &mut [Binding]) {
    for (corner, adjacent) in [(432, 3691), (7176, 10343)] {
        weights[corner] = weights[adjacent];
    }
}

const UPPER: [[usize; 8]; 2] = [
    [520, 522, 515, 516, 418, 433, 3716, 431],
    [520, 7252, 7246, 7247, 7162, 7177, 10368, 7175],
];
const LOWER: [[usize; 8]; 2] = [
    [540, 534, 518, 475, 437, 444, 3691, 432],
    [540, 7263, 7249, 7214, 7181, 7188, 10343, 7176],
];
const FILL: [[usize; 4]; 2] = [[521, 514, 5344, 419], [7251, 7245, 11930, 7163]];

pub(in super::super) fn fit(points: &mut [Vec3], pressure: f32) {
    let mm = ((points[379].x - points[7123].x).abs() / 0.0576).clamp(0.8, 1.23) * 0.001;
    let clearance = (0.070 - 0.0545 * pressure) * mm;
    for side in 0..2 {
        let top = UPPER[side];
        let bottom = LOWER[side];
        for j in usize::from(side == 1)..top.len() {
            let (a, b) = (top[j], bottom[j]);
            let mid = (points[a] + points[b]) * 0.5;
            // At the mouth corners the two edges turn into the same tissue.
            let gap = if j >= 6 {
                (0.135 - 0.10 * pressure) * mm
            } else {
                clearance
            } + mm * [0., 0., 0.09, 0.08, 0.07, 0.09, 0.18, 0.26][j];
            // A vertical fit alone leaves a window onto the crowns when
            // viewed from above or below. Meet in depth as well, easing
            // off towards the folded tissue at the corners. Keep a small
            // positive gap so the wet edges never become coincident faces.
            let (align, slack) = match j {
                0..=3 => (1., 0.17),
                4 => (0.75, 0.50),
                _ => (0., 1.),
            };
            for (i, sign) in [(a, 1.), (b, -1.)] {
                let point = &mut points[i];
                *point += (mid - *point) * align;
                point.y = mid.y + sign * gap * slack * 0.5;
            }
        }
        for (j, &v) in FILL[side].iter().enumerate() {
            let (a, b) = (points[top[j]], points[top[j + 1]]);
            let t = ((points[v].x - a.x) / (b.x - a.x)).clamp(0., 1.);
            points[v].y = a.y + (b.y - a.y) * t;
            let depth = a.z + (b.z - a.z) * t;
            points[v].z += (depth - points[v].z) * if j == 3 { 0.75 } else { 1. };
        }
        // A shallow roll of the lower lip meets the rear edge of the upper
        // lip from in front. Keep the central crease continuous at midline.
        if side == 0 {
            points[523].y = points[540].y + (0.12 + 0.14 * pressure) * mm;
        }
        let lower = [517, 7248][side];
        points[lower].y = points[bottom[1]].y + (0.09 + 0.11 * pressure) * mm;
    }
}
