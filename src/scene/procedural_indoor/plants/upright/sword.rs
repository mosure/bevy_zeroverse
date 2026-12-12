//! Snake plants grow in clumps of younger, upright spears surrounded by
//! shorter, spreading leaves. The cross section opens above the pot lip.
use super::*;

#[derive(serde::Serialize)]
pub(crate) struct Sword {
    pub(crate) crowns: usize,
    pub(crate) blades: usize,
    outer_reach: f32,
    half_width: f32,
    channel: f32,
    twist: f32,
    variegated: bool,
}

impl Sword {
    pub(crate) fn sample(seed: u64, growth: &Growth) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"SwordBud"));
        let crowns = r.random_range(1..=3);
        Self {
            crowns,
            blades: growth.count(r.random_range(8..=14) + 2 * crowns),
            outer_reach: r.random_range(0.48..0.97),
            half_width: r.random_range(0.123..0.224),
            channel: r.random_range(0.13..0.53),
            twist: r.random_range(0.16..1.12),
            variegated: r.random_bool(0.73),
        }
    }

    pub(in crate::scene::procedural_indoor::plants) fn build(
        &self,
        a: &mut Assembly,
        seed: u64,
        growth: &Growth,
        space: Canopy,
    ) {
        let mut r = stream(seed, u64::from_le_bytes(*b"SwordFan"));
        let finish = if self.variegated {
            Surface::LeafVariegated
        } else {
            Surface::Leaf
        };
        let mesh = a.part(finish, "other_prop");
        for i in 0..self.crowns {
            let angle = growth.shoot_phase
                + TAU * i as f32 / self.crowns as f32
                + r.random_range(-0.23..0.23);
            let outward = radial(angle);
            let offset = if self.crowns == 1 {
                r.random_range(0.0..0.18)
            } else {
                r.random_range(0.29..0.51)
            };
            let center = space.base + outward * (space.roots * offset).min(space.spread * 0.43);
            let height = space.height
                * if i == 0 {
                    r.random_range(0.81..0.98)
                } else {
                    r.random_range(0.65..0.92)
                };
            let count = self.blades / self.crowns + usize::from(i < self.blades % self.crowns);
            let handed = if r.random_bool(0.5) { -1. } else { 1. };
            let phase = angle + r.random_range(-1.3..1.3);
            for j in 0..count {
                let age = j as f32 / (count - 1) as f32;
                let bearing =
                    phase + handed * growth.phyllotaxis * j as f32 + r.random_range(-0.23..0.23);
                let dir = radial(bearing);
                let root =
                    center + dir * (space.roots * (0.025 + 0.19 * age)).min(space.spread * 0.23);
                let rise = height * (1. - age * r.random_range(0.20..0.47));
                let width =
                    (space.spread * self.half_width * r.random_range(0.73..1.09)).min(rise * 0.19);
                let reach = (space.spread
                    * self.outer_reach
                    * (0.12 + 0.88 * age)
                    * r.random_range(0.78..1.08))
                .min(space.reach(root, dir, width * 1.38));
                let twist = self.twist * r.random_range(-1.0..1.);
                let bend = r.random_range(-0.14..0.23);
                // The outer leaves bow earlier and open out from the centre.
                let arc = 0.12 + 0.50 * age;
                let mut blade = [root; 23];
                let mut uv = [[0.5, 0.]; 23];
                // No splay in the throat, where several crowns can share a
                // narrow aperture. Each later station is a continuous trough.
                let throat = ((space.rim - root.y) / rise).max(0.045);
                for (k, (u, w)) in [
                    (0., 0.26),
                    (0.12, 0.85),
                    (0.32, 1.),
                    (0.52, 0.96),
                    (0.73, 0.84),
                    (0.89, 0.59),
                    (0.965, 0.21),
                ]
                .into_iter()
                .enumerate()
                {
                    let t = throat + (1. - throat) * u;
                    let turn = radial(bearing + u * twist);
                    let across = turn.cross(Vec3::Y);
                    let mid = root
                        + Vec3::Y * (rise * t)
                        + dir * (reach * u * (1. + arc * (1. - u)))
                        + across * (bend * width * (4. * u * (1. - u)));
                    let half = if k == 0 {
                        (space.roots * 0.14).min(width * w)
                    } else {
                        width * w
                    };
                    for (c, s) in [-1.0_f32, 0., 1.].into_iter().enumerate() {
                        let index = 1 + k * 3 + c;
                        blade[index] = mid
                            + (across * s - turn * (self.channel * s.abs() * (1. - u * 0.72)))
                                * half;
                        uv[index] = [0.5 + 0.5 * s * w, t];
                    }
                }
                blade[22] = root + Vec3::Y * rise + dir * reach;
                uv[22] = [0.5, 1.];
                const INDICES: [u32; 84] = leaf::strip_indices();
                leaf::append_patch(mesh, blade, uv, &INDICES);
            }
        }
    }
}
