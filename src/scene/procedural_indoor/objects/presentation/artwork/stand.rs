//! Small easel-backed frames on furniture. The reserved depth includes the
//! foot, while the actual picture is a thin, inclined panel. Geometry and
//! print composition both use the true panel dimensions.
use super::*;

pub(crate) const FIRST: u32 = 0xc60; // a multiple of the six frame styles
const LAST: u32 = FIRST + 5;

pub(crate) fn applies(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::WallArt && (FIRST..=LAST).contains(&o.variant)
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Stand {
    pub panel: Vec3,
    lean: f32,
    front_contact: f32,
    leg_thickness: f32,
    hinge: f32,
    half_width: f32,
}

impl Stand {
    pub(crate) fn sample(o: &IndoorObject) -> Option<Self> {
        if !applies(o) {
            return None;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"KickLegs"));
        let [w, h, d] = o.size.to_array();
        let thickness = r.random_range(0.011..0.026_f32).min(d * 0.28);
        // Both points of support carry load. The centre of the actual
        // board projects between them, even for thick landscape frames.
        let retreat = (d - thickness) * r.random_range(0.49..0.86);
        let lean = (retreat / h).atan().min(0.32);
        let (s, c) = lean.sin_cos();
        Some(Self {
            panel: Vec3::new(w, (h - thickness * s) / c, thickness),
            lean,
            front_contact: d * 0.5 - thickness * c,
            leg_thickness: r.random_range(0.003..0.007_f32).min(0.10 * d),
            hinge: h * r.random_range(0.43..0.68),
            half_width: w * r.random_range(0.088..0.204),
        })
    }

    pub(super) fn build(self, a: &mut Assembly, o: &IndoorObject) {
        let mut panel = o.clone();
        panel.size = self.panel;
        panel.variant -= FIRST;
        let mut board = Assembly::default();
        // Keep the existing moulding, mat bevel, and the complete UV chart.
        super::build(&mut board, &panel);
        let r = Quat::from_rotation_x(-self.lean);
        let origin = Vec3::Z * self.front_contact + r * Vec3::Z * (0.5 * self.panel.z);
        for ((surface, label), g) in board.parts {
            a.part(surface, &label).append_rigid(&g, r, origin);
        }
        // One tapered folding strut with a flush foot and a hinge line.
        // Its front edge just meets the frame's rear at hinge height.
        let leg = a.part(Surface::Wood, o.kind.class_name());
        let section = |y, z: f32, x: f32| {
            let f = z + self.leg_thickness;
            [
                Vec3::new(-x, y, z),
                Vec3::new(x, y, z),
                Vec3::new(x, y, f),
                Vec3::new(-x, y, f),
            ]
        };
        let bottom = section(0., -o.size.z * 0.5, self.half_width);
        let joint = self.front_contact - self.hinge * self.lean.tan();
        let top = section(
            self.hinge,
            joint - self.leg_thickness,
            self.half_width * 0.81,
        );
        leg.metric_quad(bottom, Vec3::NEG_Y);
        leg.metric_quad(top, Vec3::Y);
        for (i, n) in [Vec3::NEG_Z, Vec3::X, Vec3::Z, Vec3::NEG_X]
            .into_iter()
            .enumerate()
        {
            leg.metric_quad(strip(&bottom, &top, i), n);
        }
    }
}

pub(crate) fn panel_size(o: &IndoorObject) -> Vec3 {
    Stand::sample(o).map_or(o.size, |p| p.panel)
}

#[cfg(test)]
#[test]
fn frame_and_folded_leg_bear_on_the_top_and_keep_a_complete_print() {
    use crate::scene::procedural_indoor::objects::{audit, build_object};
    for seed in 0..144 {
        let mut o = audit::fixture(ObjectKind::WallArt, seed);
        let mut r = stream(seed, 197);
        let h = r.random_range(0.15..0.47);
        o.size = Vec3::new(
            r.random_range(0.13..0.59),
            h,
            h * r.random_range(0.31..0.57),
        );
        o.variant = FIRST + (seed % 6) as u32;
        o.support = Some(3);
        let stand = Stand::sample(&o).unwrap();
        let a = build_object(&o);
        let stats = audit::check(&o, &a).unwrap();
        assert!(stats.max_envelope_overrun_m < 1e-6);
        let all = a
            .parts
            .values()
            .flat_map(|g| g.positions.iter())
            .map(|&p| Vec3::from(p));
        let bears = |z: f32| {
            all.clone()
                .any(|p| p.y.abs() < 1e-6 && (p.z - z).abs() < 1e-6)
        };
        assert!(bears(-0.5 * o.size.z) && bears(stand.front_contact));
        let (_, hi) = a.bounds();
        // The top outside corner is bevelled on framed prints. Its
        // highest point recedes by the projected depth of that bevel.
        let frame = frame_parameters(&o);
        let bevel = frame.moulding.map_or(0., |m| m.arris_m);
        let highest = h - stand.lean.sin() * bevel;
        assert!(
            (hi.y - highest).abs() < 1e-6,
            "{seed}: {hi:?} versus {highest}"
        );
        let (_, g) = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Art)
            .unwrap();
        // Last quad is the front print. Returns use their own sub-rectangles.
        let q = g.positions.len() - 4;
        let p = |i: usize| Vec3::from(g.positions[q + i]);
        let print = frame.print_size(&o);
        assert!(print.distance(Vec2::new(p(0).distance(p(1)), p(0).distance(p(3)))) < 1e-6);
        let normal = Vec3::from(g.normals[q]);
        assert!(normal.y > 0.05 && normal.z > 0.94);
        for uv in &g.uvs[q..] {
            for v in uv {
                assert!(v.abs().min((v - 1.).abs()) < 1e-5);
            }
        }
    }
}
