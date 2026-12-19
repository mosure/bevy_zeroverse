//! The branch bases and the raised nodes share one axial profile.
use super::*;

#[derive(serde::Serialize)]
pub(crate) struct Bamboo {
    pub(crate) culms: usize,
    pub(crate) nodes: usize,
    lowest_branch: f32,
    lean_over_spread: f32,
    leaf_width_ratio: f32,
    droop: f32,
    pale_tips: bool,
    #[serde(skip)]
    veins: venation::Atlas,
}

impl Bamboo {
    pub(crate) fn sample(seed: u64, growth: &Growth) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"BambForm"));
        Self {
            veins: growth.veins,
            culms: growth.count(r.random_range(3..=7)),
            nodes: r.random_range(5..=9),
            lowest_branch: r.random_range(0.19..0.46),
            lean_over_spread: r.random_range(0.035..0.21),
            leaf_width_ratio: r.random_range(0.17..0.28),
            droop: r.random_range(0.12..0.47),
            pale_tips: r.random_bool(0.65),
        }
    }

    pub(in crate::scene::procedural_indoor::plants) fn build(
        &self,
        a: &mut Assembly,
        seed: u64,
        growth: &Growth,
        space: Canopy,
    ) {
        let mut r = stream(seed, u64::from_le_bytes(*b"BambGrow"));
        let wind = radial(growth.shoot_phase) * self.lean_over_spread;
        // Stagger the canes around the root ball, with a common lean and
        // separate outward splay. The largest shoot need not be central.
        let radius = (space.roots * 0.078)
            .min(space.spread * 0.043)
            .min(space.height * 0.010);
        for i in 0..self.culms {
            let bearing = growth.shoot_phase
                + TAU * i as f32 / self.culms as f32
                + r.random_range(-0.14..0.14);
            let outward = radial(bearing);
            let start = space.base
                + outward * (space.roots * r.random_range(0.33..0.62)).min(0.35 * space.spread);
            let stature = if i == 0 {
                r.random_range(0.84..0.94)
            } else {
                r.random_range(0.49..0.89)
            };
            let rise = space.height * stature;
            let girth = radius * r.random_range(0.65..1.);
            let lean = (wind + outward * r.random_range(0.035..0.20)) * (space.spread * stature);
            let rim_t = (space.rim - start.y + girth).max(girth) / rise;
            let offset = lean.clamp_length_max((space.roots * 0.88 - start.xz().length()) / rim_t);
            let axis = offset + Vec3::Y * rise;
            let length = axis.length();
            // Ring crests replace the old separate vertical cylinders, which
            // cut through leaning canes and used 80 triangles per node.
            let nodes =
                ((self.nodes as f32 * stature + r.random_range(-0.3..1.7)) as usize).clamp(4, 10);
            let mut profile = [(0., 0.); 4 + 3 * 10];
            profile[1] = (girth, 0.);
            let phase = bearing + r.random_range(-1.1..1.1);
            for j in 0..nodes {
                let t = (j as f32 + r.random_range(0.25..0.75)) / nodes as f32;
                let t = t + 0.22 * t * (1. - t);
                let y = length * t;
                let width = girth * (1. - t * 0.55);
                let lip = (width * 0.54).min(length / nodes as f32 * 0.11);
                let k = 2 + j * 3;
                profile[k..k + 3].copy_from_slice(&[
                    (width, y - lip),
                    (width * 1.20, y),
                    (width, y + lip),
                ]);
                let node = start + axis * t;
                if t < self.lowest_branch || node.y < space.rim + space.height * 0.11 {
                    continue;
                }
                let azimuth = phase + j as f32 * growth.phyllotaxis + r.random_range(-0.32..0.32);
                self.spray(a, space, node, azimuth, t, &mut r);
            }
            // New leaves wrap the growing tip. Do not end every cane with
            // a bare internode above the last lateral shoot.
            self.spray(
                a,
                space,
                start + axis,
                phase + nodes as f32 * growth.phyllotaxis,
                1.,
                &mut r,
            );
            let end = 2 + nodes * 3;
            profile[end] = (girth * 0.44, length);
            profile[end + 1] = (0., length);
            let frame = Transform::from_translation(start)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, axis / length));
            a.part(Surface::Bark, "other_prop")
                .lathe(&profile[..end + 2], 8, frame);
        }
    }

    fn spray(
        &self,
        a: &mut Assembly,
        space: Canopy,
        node: Vec3,
        angle: f32,
        t: f32,
        r: &mut impl Rng,
    ) {
        let dir = radial(angle);
        let headroom = space.base.y + space.height - node.y;
        let reach = (space.spread * r.random_range(0.24..0.51) * (1.13 - t * 0.28))
            .min(space.reach(node, dir, space.spread * 0.24));
        let up = (reach * r.random_range(0.26..0.94)).min(headroom * 0.43);
        let tip = node + dir * reach + Vec3::Y * up;
        let elbow = node + dir * reach * 0.41 + Vec3::Y * up * 0.70;
        let thick = reach * r.random_range(0.016..0.031);
        let twig = [node, elbow, tip];
        a.part(Surface::Bark, "other_prop")
            .tapered_tube(&twig, thick, thick * 0.36, 5);
        let leaves = if t == 1. {
            r.random_range(3..=5)
        } else {
            r.random_range(4..=7)
        };
        let fan = r.random_range(0.56..1.17);
        let side = if r.random_bool(0.5) { -1. } else { 1. };
        let mature = space.spread * r.random_range(0.57..0.89);
        for j in 0..leaves {
            let tip_leaf = j == leaves - 1;
            let age = if tip_leaf {
                1.
            } else {
                (j as f32 + r.random_range(0.48..0.95)) / leaves as f32
            };
            let root = along(&twig, age);
            let turn = if tip_leaf {
                0.
            } else if j % 2 == 0 {
                side * fan
            } else {
                -side * fan
            };
            let d = radial(angle + turn + r.random_range(-0.22..0.22));
            let length = (mature * r.random_range(0.78..1.07)).min(space.reach(
                root,
                d,
                space.spread * 0.16,
            ));
            let pitch = r.random_range(-0.55..0.29) + t * 0.31 - self.droop;
            let rise = (length * pitch).clamp(
                -(root.y - space.rim) * 0.66,
                (space.base.y + space.height - root.y) * 0.40,
            );
            let surface = if self.pale_tips && tip_leaf && t > 0.55 {
                Surface::LeafLight
            } else {
                Surface::Leaf
            };
            let arch = (length * r.random_range(0.15..0.34))
                .min((space.base.y + space.height - root.y) * 0.32);
            let width = (length * self.leaf_width_ratio * r.random_range(0.45..0.57))
                .min((root.y - space.rim).min(space.base.y + space.height - root.y) * 0.33);
            lance(
                a.part(surface, "other_prop"),
                root,
                d * length + Vec3::Y * rise,
                width,
                arch,
                r.random_range(-0.79..0.79),
                self.veins.batch(surface),
            );
        }
    }
}

// Narrow blades with a folded midrib and a longer distal taper. The atlas
// stays centred on the midrib, including on twisted and pendulous leaves.
fn lance(
    mesh: &mut crate::scene::procedural_indoor::geometry::Geometry,
    root: Vec3,
    delta: Vec3,
    width: f32,
    arch: f32,
    twist: f32,
    veins: venation::Atlas,
) {
    let mut pts = [root; 14];
    let mut uv = [[0.5, 0.]; 14];
    let side = delta.cross(Vec3::Y).normalize();
    for (i, (t, w)) in [(0.12, 0.54), (0.34, 1.), (0.62, 0.73), (0.86, 0.28)]
        .into_iter()
        .enumerate()
    {
        let mid = root + delta * t + Vec3::Y * (arch * 4. * t * (1. - t));
        for (j, s) in [-1.0_f32, 0., 1.].into_iter().enumerate() {
            let k = 1 + i * 3 + j;
            pts[k] = mid + (side * s + Vec3::Y * (s * twist * t - s.abs() * 0.21)) * (width * w);
            uv[k] = [0.5 + 0.5 * s * w, t];
        }
    }
    pts[13] = root + delta;
    uv[13] = [0.5, 1.];
    veins.strip::<_, 48>(mesh, pts, uv);
}
