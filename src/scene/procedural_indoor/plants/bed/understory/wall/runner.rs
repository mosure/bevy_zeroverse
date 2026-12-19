//! A vine arches over the rim, then drapes in the clear space in front
//! of the lower pots. Leaf nodes and younger shoots use the actual centreline.
use super::*;

impl Plant {
    pub(super) fn cascade(&self, a: &mut Assembly, front: f32, limit: f32) {
        let root = self.cluster.root;
        let dz = limit - front;
        let mut r = stream(self.cluster.seed, u64::from_le_bytes(*b"LeafFall"));
        let high = root.y + 0.043;
        let shoulder = Vec3::new(root.x, root.y - 0.021, front + dz * 0.52);
        let lip = [
            root - Vec3::Y * 0.003,
            Vec3::new(root.x, high, (root.z + front) * 0.5),
            Vec3::new(root.x, high - 0.004, front + dz * 0.23),
            shoulder,
        ];
        // Allow loose tendrils, compact strings of small leaves, and full
        // heart-shaped leaves on longer internodes. The total lateral budget
        // includes both a growing tip and spread leaves at its base.
        let size = r.random_range(0.64..1.22);
        let width = r.random_range(0.24..0.56);
        let gap = r.random_range(0.038..0.083) * size;
        let reach = self.spread_m.min(self.trail_m * 0.62);
        let side = if r.random_bool(0.5) { 1. } else { -1. };
        let drift = reach * side * r.random_range(0.05..0.46);
        let arc = reach * side * r.random_range(-0.32..0.32);
        let mut path = [shoulder; 8];
        path[..4].copy_from_slice(&lip);
        for (i, p) in path[4..].iter_mut().enumerate() {
            let t = (i + 1) as f32 * 0.25;
            let lateral =
                drift * t + arc * (4. * t * (1. - t)) + reach * r.random_range(-0.08..0.08);
            p.x += lateral.clamp(-0.46 * reach, 0.46 * reach);
            p.z = front + dz * r.random_range(0.34..0.64);
            p.y = root.y - self.trail_m * t;
        }
        let stem = a.part(Surface::Leaf, "plant");
        stem.tapered_tube(&path, 0.0039, TIP_RADIUS_M, 4);
        let leaf = Foliage {
            dz,
            width,
            length: (self.spread_m * 0.45).min(0.121 * size),
            gap,
            label: self.leaf_label,
        };
        let fork = self.trail_m > 0.52 && self.spread_m > 0.125 && r.random_bool(0.52);
        if fork {
            let j = r.random_range(3..6);
            let start = path[j];
            let fall = (start.y - path[7].y) * r.random_range(0.38..0.88);
            let x = reach * side * r.random_range(0.19..0.5);
            let end = Vec3::new(
                root.x - x,
                start.y - fall,
                front + dz * r.random_range(0.33..0.58),
            );
            let mut elbow = start.lerp(end, 0.44);
            elbow.x = (root.x - x) * 0.56 + elbow.x * 0.44;
            let branch = [start, elbow, end];
            stem.tapered_tube(&branch, 0.0028, TIP_RADIUS_M * 0.79, 4);
            leaf.shoot(a, &mut r, &branch, 0.68, -side);
        }
        leaf.shoot(a, &mut r, &path[3..], 1., side);
    }
}

struct Foliage {
    dz: f32,
    width: f32,
    length: f32,
    gap: f32,
    label: &'static str,
}

impl Foliage {
    fn shoot(&self, a: &mut Assembly, r: &mut impl Rng, path: &[Vec3], size: f32, mut side: f32) {
        let end = path[path.len() - 1];
        let count = ((path[0].y - end.y) / self.gap)
            .ceil()
            .clamp(3., (24. * size).ceil()) as usize;
        let bias: f32 = r.random_range(-0.31..0.31);
        for i in 0..count {
            let t = (i as f32 + r.random_range(0.016..0.65)) / count as f32;
            let u = t * (path.len() - 1) as f32;
            let j = u as usize;
            let base = path[j].lerp(path[j + 1], u.fract());
            if r.random_bool(0.83) {
                side = -side;
            }
            let age = 1. - 0.48 * t * t;
            let length = self.length * age * size * r.random_range(0.50..1.);
            let x = (bias + side * r.random_range(0.19..0.93)).clamp(-1., 1.) * length;
            let drop = (length * r.random_range(0.50..1.09)).min(base.y - end.y);
            let v = Vec3::new(x, -drop, self.dz * r.random_range(-0.13..0.26));
            let half = self.width * r.random_range(0.68..1.06);
            let mut cross = Vec3::new(drop, x, 0.) * half;
            cross.y = cross.y.clamp(-0.47 * drop, 0.47 * drop);
            let turn = (self.dz * 0.083).min(cross.length() * 0.56);
            cross.z = turn * r.random_range(-1.0..1.);
            let rib =
                Vec3::Z * (self.dz * r.random_range(0.027..0.079)).min(v.xy().length() * 0.14);
            let at = base + v * 0.29;
            let high = base + v * 0.65 + rib * 0.51;
            let mut upper = cross * r.random_range(0.48..1.07);
            upper.x = upper.x.clamp(-0.43 * length, 0.43 * length);
            upper.y = upper.y.clamp(-0.34 * drop, 0.34 * drop);
            let s = if r.random_bool(0.18 + 0.48 * t as f64) {
                Surface::LeafLight
            } else {
                Surface::Leaf
            };
            leaf::append_strip::<8, 24>(
                a.part(s, self.label),
                [
                    base,
                    at - cross,
                    at + rib,
                    at + cross,
                    high - upper,
                    high + rib * 0.49,
                    high + upper,
                    base + v,
                ],
                [
                    [0.5, 0.],
                    [0., 0.29],
                    [0.5, 0.29],
                    [1., 0.29],
                    [0.1, 0.65],
                    [0.5, 0.65],
                    [0.9, 0.65],
                    [0.5, 1.],
                ],
            );
        }
    }
}
