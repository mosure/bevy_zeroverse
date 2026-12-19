//! Nested horizontal rails cut from a single back profile. A shell's
//! waist belongs at lumbar height. Applying it to every board in turn
//! makes a deep notch every few centimetres down the sides.
use super::*;

pub(super) const VERSION: u32 = 509;

#[derive(Clone, Copy)]
pub(super) struct Stock {
    half_width: f32,
    height: f32,
    waist: f32,
    taper: f32,
    radius: f32,
}

impl Stock {
    pub(super) fn from_back(
        p: &ChairProgram,
        width: f32,
        height: f32,
        version: u32,
    ) -> Option<Self> {
        if version < VERSION || !matches!(p.back_construction, 3..=5 | 8) {
            return None;
        }
        Some(Self {
            half_width: 0.5 * width,
            height,
            waist: (p.back_waist * 0.72 - p.shoulder_flare * 0.22).clamp(-0.02, 0.17),
            taper: p.taper * 0.45,
            radius: (0.002 + width * p.crest_rounding * 0.57).min(0.018),
        })
    }

    fn span(self, t: f32, sin: f32) -> f32 {
        let taper = self.taper.max(0.) * t + (-self.taper).max(0.) * (1. - t);
        let waist = self.waist * sin * sin;
        self.half_width * ((1. - taper) * (1. - waist)).min(1.)
    }

    pub(super) fn draw(
        self,
        g: &mut Geometry,
        base: f32,
        h: f32,
        profile: [f32; 6],
        tf: Transform,
    ) -> ChairBackGrid {
        let [cup, _, rake, gauge, lumbar, _] = profile;
        // Ease the four outer corners independently of the back silhouette.
        // Two short arcs on broad pads, a compact bevel on narrow stock.
        let radius = self.radius.min(h * 0.21).min(self.half_width * 0.075);
        let bands = if radius < 0.005 { 4 } else { 6 };
        let inv = std::f32::consts::FRAC_1_SQRT_2;
        let shape = cup / (self.half_width * self.half_width);
        g.pressed_back(bands, gauge, tf, |row| {
            let (along, cut) = match (bands, row.min(bands - row)) {
                (_, 0) => (0., radius),
                (6, 1) => (radius * (1. - inv), radius * (1. - inv)),
                (_, r) if r == bands / 2 => (0.5 * h, 0.),
                _ => (radius, 0.),
            };
            let y = base + if 2 * row <= bands { along } else { h - along };
            let t = y / self.height;
            let (sin, cos) = (PI * t).sin_cos();
            let z = y * rake + cup - lumbar * sin;
            let slope = rake - lumbar * (PI / self.height) * cos;
            let span = self.span(t, sin) - cut;
            move |col| {
                let x = span * (col as f32 / 6. - 1.);
                // A common bending form in physical x means that even the
                // shorter boards join the same tooling surface. Both rear pins
                // read points on this actual mesh, including its varying gauge.
                let pos = Vec3::new(x, y, z - shape * x * x);
                let n = Vec3::new(-2. * shape * x, slope, -1.);
                let uv = Vec2::new(x + self.half_width + 2.67 * base, y);
                (pos, n, uv)
            }
        })
    }
}

#[test]
fn narrow_boards_share_a_back_outline_and_have_distinct_grain_and_closed_ends() {
    use crate::scene::procedural_indoor::objects::audit;
    let mut waist_depths = std::collections::BTreeSet::new();
    let mut bevels = std::collections::BTreeSet::new();
    for seed in 0..96 {
        let o = audit::fixture(ObjectKind::Chair, seed);
        let mut p = parameters(&o);
        let w = 0.26 + 0.29 * (seed % 13) as f32 / 12.;
        let h = 0.26 + 0.32 * (seed % 11) as f32 / 10.;
        p.back_construction = [3, 4, 5, 8][seed as usize % 4];
        assert!(Stock::from_back(&p, w, h, VERSION - 1).is_none());
        let stock = Stock::from_back(&p, w, h, VERSION).unwrap();
        let mut previous = 0.;
        let mut skew = 0.;
        let mut starts = std::collections::BTreeSet::new();
        let pitch = h / 5.;
        let panel_height = pitch * 0.83;
        for band in 0..5 {
            let mut g = Geometry::default();
            let base = band as f32 * pitch;
            let profile = [0.45 * p.curvature, 0., 0.13, p.shell_thickness, 0., 0.];
            let grid = stock.draw(&mut g, base, panel_height, profile, Transform::IDENTITY);
            assert!(g.indices.len() < 3 * (384 + 80));
            let top = grid.point(&g, 8, 12, 0.);
            let bottom = grid.point(&g, 0, 12, 0.);
            let center = grid.point(&g, 4, 12, 0.);
            let rear = grid.point(&g, 4, 12, 1.);
            let v = center.y / h;
            assert!((rear.z - center.z - p.shell_thickness).abs() < 1e-6);
            assert!((stock.span(v, (PI * v).sin()) - center.x).abs() < 1e-6);
            let cut = stock.span(base / h, (PI * base / h).sin()) - bottom.x;
            assert!((0.001..=0.0181).contains(&cut));
            bevels.insert((1000. * cut).round() as u32);
            // The two corners turn in. The old repeated waist tapered each
            // board the other way and crept inwards by several centimetres.
            let excess = (bottom.x + top.x) * 0.5 - center.x;
            assert!(excess < 0.002, "repeated scallop {excess}m");
            assert!((0.36 * w..=w * 0.501).contains(&center.x));
            assert!(bottom.y >= previous && top.y > bottom.y);
            assert!(starts.insert(g.uvs[6][0].to_bits()));
            if band == 0 {
                skew = center.x;
            }
            if band == 2 {
                waist_depths.insert(((skew - center.x) * 1000.).round() as i32);
            }
            previous = top.y;
            for t in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from_array(g.positions[t[i] as usize]));
                let normal = (b - a).cross(c - a).normalize();
                for i in t {
                    assert!(
                        normal.dot(Vec3::from_array(g.normals[*i as usize])) > 0.92,
                        "folded bar or wrong normal {seed}"
                    );
                }
            }
        }
    }
    assert!(waist_depths.len() >= 17);
    assert!(bevels.len() >= 10);
}
