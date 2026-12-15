//! Actor-specific closure around the fitted globe. Anny's reference weights
//! already fade at the corners. A second radial fade leaves the sides of the
//! eye open even when the two margins meet over the pupil.
use super::super::super::activity::{binding::Binding, facial};
use bevy::prelude::*;

// From the nasal corner to the temporal corner, in the same pinned topology as
// the pigment strip. Each column includes the lash root and the immediately
// adjacent skin and inner lid vertices. The two sides have different offsets
// past the central seam. Canthal end vertices are deliberately left attached.
#[derive(Clone, Copy)]
struct Column(usize, usize, usize);
impl Column {
    fn indices(self, side: usize) -> [usize; 3] {
        let Self(edge, skin, inner) = self;
        if side == 0 {
            [
                edge + if edge < 5000 { 6768 } else { 6599 },
                skin + if skin < 5000 { 6602 } else { 6599 },
                inner + 6580,
            ]
        } else {
            [edge, skin, inner]
        }
    }
}

const UPPER: [Column; 11] = [
    Column(102, 4856, 6752),
    Column(60, 4851, 6757),
    Column(57, 4850, 6759),
    Column(54, 4849, 6747),
    Column(1, 4831, 6740),
    Column(0, 4832, 6741),
    Column(6, 4833, 6746),
    Column(9, 4834, 6745),
    Column(12, 4835, 6744),
    Column(15, 4836, 6743),
    Column(18, 4837, 6742),
];
const LOWER: [Column; 13] = [
    Column(72, 4855, 6749),
    Column(53, 4848, 6750),
    Column(5064, 5112, 6766),
    Column(50, 4847, 6755),
    Column(47, 4846, 6756),
    Column(44, 4845, 6758),
    Column(41, 4844, 6760),
    Column(36, 4843, 6761),
    Column(33, 4842, 6762),
    Column(30, 4841, 6754),
    Column(5062, 5111, 6767),
    Column(27, 4840, 6763),
    Column(24, 4839, 6764),
];

const N: usize = UPPER.len() + LOWER.len();
pub(in super::super) struct Closure {
    pub(in super::super) angles: [[f32; 2]; 2],
    weights: [[f32; N]; 2],
}

fn height(points: &[Vec3], x: f32) -> f32 {
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if x <= b.x {
            let t = ((x - a.x) / (b.x - a.x).max(0.00001)).clamp(0., 1.);
            return a.y + (b.y - a.y) * t;
        }
    }
    points.last().unwrap().y
}

pub(in super::super) fn fit(points: &[Vec3], eyes: [Vec3; 2], share: f32) -> Closure {
    let mut fit = Closure {
        angles: [[0.; 2]; 2],
        weights: [[0.; N]; 2],
    };
    for (side, eye) in eyes.into_iter().enumerate() {
        let local = |c: Column| {
            let d = points[c.indices(side)[0]] - eye;
            Vec3::new(if side == 0 { -d.x } else { d.x }, d.y, d.z)
        };
        let upper = UPPER.map(local);
        let lower = LOWER.map(local);
        // Size the two rotations for the widest angular gape, excluding
        // the shared end triangles. A little spare travel keeps the
        // blend well conditioned on narrow or asymmetric resting lids.
        let arc = upper[1..9]
            .iter()
            .map(|p| {
                let low = height(&lower, p.x);
                p.y.atan2(-p.z) - low.atan2(-p.z)
            })
            .fold(0., f32::max)
            .clamp(0.15, 1.12)
            * 1.10;
        fit.angles[side] = [share * arc, (1. - share) * arc];
        let [up, down] = fit.angles[side];
        let rotations = [Quat::from_rotation_x(-up), Quat::from_rotation_x(down)];
        for (i, &p) in upper.iter().chain(&lower).enumerate() {
            let top = i < UPPER.len();
            let (other, part) = if top {
                (&lower[..], share)
            } else {
                (&upper[..], 1. - share)
            };
            let full = (rotations[usize::from(!top)] * p - p).y;
            // A convex blend of the head and lid rotations interpolates
            // displacement, not angle. Solve in that same space at contact.
            let distance = (height(other, p.x) - p.y) * part;
            // The upper lid tethers at the tear duct. Let the lower
            // one cover a little more of that corner without pulling
            // the duct itself across the eye.
            let tether = if top {
                [0.45, 0.66, 1., 1., 1., 1., 1., 1., 1., 0.85, 0.30][i]
            } else {
                [0.42, 1.12, 1.08, 1., 1., 1., 1., 1., 1., 1., 1., 0.85, 0.30][i - UPPER.len()]
            };
            fit.weights[side][i] = (1.01 * tether * distance / full).clamp(0., 1.);
        }
    }
    fit
}

impl Closure {
    pub(in super::super) fn bind(&self, base: &[Binding]) -> Vec<Binding> {
        let mut bindings = base.to_vec();
        for (side, weights) in self.weights.iter().enumerate() {
            for (i, &column) in UPPER.iter().chain(&LOWER).enumerate() {
                let weight = weights[i];
                let lid = Binding::rigid(facial::lid_index(side, i < UPPER.len()));
                let contact = Binding::blend([(Binding::rigid(4), 1. - weight), (lid, weight)]);
                let [edge, skin, inner] = column.indices(side);
                bindings[edge] = contact;
                bindings[skin] = Binding::blend([(base[skin], 0.28), (contact, 0.72)]);
                // Carry both sides of the thin rim. At the nasal corner
                // the inner fold turns back sharply towards the socket.
                // Distribute its travel into the next return loop to
                // keep the tiny triangles there from turning inside out.
                let mix = match i {
                    0 => 0.50,
                    1 => 0.65,
                    2 => 0.70,
                    _ => 0.40,
                };
                bindings[inner] = Binding::blend([(base[inner], 1. - mix), (contact, mix)]);
                if let Some(&(index, follow)) = [
                    (1080, 0.40),
                    (1075, 0.70),
                    (1074, 0.35),
                    (1073, 0.14),
                    (1056, 0.14),
                    (1055, 0.14),
                ]
                .get(i)
                {
                    let rear = index + if side == 0 { 6676 } else { 0 };
                    bindings[rear] = Binding::blend([(base[rear], 1. - follow), (contact, follow)]);
                }
            }
        }
        bindings
    }
}
