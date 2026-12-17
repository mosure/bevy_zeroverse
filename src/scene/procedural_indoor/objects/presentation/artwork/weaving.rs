//! Heavy woven hangings. The cloth is clamped along a timber rail. The
//! coloured areas share edges on a single pleated surface, with a matching
//! back and turned hem. No layered decals or individual subpixel threads.
use super::*;
use crate::scene::procedural_indoor::materials::garment_stock;

const VARIANT: u32 = 0xc4a;
pub(crate) fn applies(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::WallArt && o.variant == VARIANT
}

/// A single uncommitted picture envelope can also host a hanging.
/// Leave works with an assigned finish, stretchers and small frames intact.
pub(crate) fn select(o: &mut IndoorObject) {
    let [w, h, d] = o.size.to_array();
    if o.kind != ObjectKind::WallArt
        || !matches!(o.variant, 1..=3 | 5)
        || o.support.is_some()
        || o.neighbor
        || o.finish_seed.is_some()
        || !(0.55..3.6).contains(&w)
        || !(0.67..2.8).contains(&h)
        || d < 0.025
        || w > 2.7 * h
    {
        return;
    }
    let chance = 0.085 + 0.18 * (h / w).min(1.15);
    if stream(o.seed, u64::from_le_bytes(*b"SoftWall")).random_bool(f64::from(chance)) {
        o.variant = VARIANT;
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
enum Pattern {
    Terraces,
    Blocks,
    Bands,
    Diamond,
    Medallion,
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Weaving {
    columns: usize,
    /// Drop and dye at the lower edge of each band.
    courses: Vec<(f32, usize)>,
    palette: [usize; 4],
    pattern: Pattern,
    pitch: f32,
    offset: f32,
    bend: f32,
    pleats: f32,
    fulness: f32,
    rail: f32,
    half_width: f32,
    hem: f32,
}

impl Weaving {
    pub(crate) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WarpWeft"));
        let pattern = match r.random_range(0..5) {
            0 => Pattern::Terraces,
            1 => Pattern::Blocks,
            2 => Pattern::Diamond,
            3 => Pattern::Medallion,
            _ => Pattern::Bands,
        };
        let medallion = matches!(pattern, Pattern::Medallion);
        let n = if medallion {
            r.random_range(10..=13)
        } else {
            r.random_range(5..=13)
        };
        let mut courses = Vec::with_capacity(n);
        let mut total = 0.;
        let mut dye = 0;
        for _ in 0..n {
            total += if medallion {
                r.random_range(0.91..1.09)
            } else {
                r.random_range(0.35..2.4)
            };
            let next = if dye != 0 && r.random_bool(0.36) {
                0
            } else {
                (dye + r.random_range(1..4)) % 4
            };
            courses.push((total, next));
            dye = next;
        }
        for (y, _) in &mut courses {
            *y /= total;
        }
        let columns = (o.size.x / r.random_range(0.036..0.125))
            .round()
            .clamp(12., 34.) as usize;
        Self {
            columns,
            courses,
            pattern,
            palette: garment_stock::weaving_lots(o.seed),
            pitch: r.random_range(0.58..2.61),
            offset: r.random_range(-0.57..0.53),
            bend: if r.random_bool(0.2) {
                0.
            } else {
                r.random_range(0.05..0.19)
            },
            pleats: r.random_range(1.45..(columns as f32 * 0.37)),
            fulness: r.random_range(0.075..0.27),
            rail: r.random_range(0.023..0.068),
            half_width: o.size.x * r.random_range(0.39..0.493),
            hem: if medallion || r.random_bool(0.34) {
                0.
            } else {
                r.random_range(0.06..0.34)
            },
        }
    }

    fn warp(&self, o: &IndoorObject, x: usize) -> (Vec3, f32, f32) {
        let u = x as f32 / self.columns as f32;
        let phase = self.offset + self.pitch * u;
        let wave = match self.pattern {
            Pattern::Terraces => ((phase * 4.).floor() * PI * 0.5).sin(),
            Pattern::Blocks => {
                if phase.rem_euclid(1.) < 0.5 {
                    -1.
                } else {
                    1.
                }
            }
            Pattern::Bands => (phase * TAU).sin(),
            Pattern::Diamond => 4. * (phase.rem_euclid(1.) - 0.5).abs() - 1.,
            Pattern::Medallion => 0.,
        };
        // Tuck 3 mm of fabric up inside the clamp. The closed top edge
        // never shares the rail's underside, including on deep pleats.
        let top = o.size.y - self.rail + 0.003;
        let length = top * (1. - self.hem * 0.5 * (1. + wave));
        let z = (0.11 + self.fulness * (u * self.pleats * TAU + self.offset).sin()) * o.size.z;
        (
            Vec3::new((2. * u - 1.) * self.half_width, top, z),
            length,
            self.bend * wave,
        )
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let label = o.kind.class_name();
        a.box_part(
            Surface::Wood,
            label,
            Vec3::Y * (o.size.y - self.rail * 0.5),
            Vec3::new(o.size.x, self.rail, o.size.z),
            0.,
        );
        let back = Vec3::NEG_Z * (0.19 * o.size.z).min(0.008);
        let mut cloth: [Geometry; 4] = std::array::from_fn(|_| Geometry::default());
        let warp: Vec<_> = (0..=self.columns).map(|x| self.warp(o, x)).collect();
        let mut upper: Vec<_> = warp.iter().map(|&(p, _, _)| p).collect();
        // Dye boundaries need the same grain and normal on both sides.
        // Unroll the pleats once, keeping the warp vertical even where a
        // coloured band slopes steeply or changes its material.
        let mut chart = vec![(Vec3::ZERO, 0.); self.columns + 1];
        for (x, pair) in upper.windows(2).enumerate() {
            let delta = pair[1] - pair[0];
            let normal = delta.cross(Vec3::Y).normalize();
            chart[x].0 = (chart[x].0 + normal).normalize();
            chart[x + 1] = (normal, chart[x].1 + delta.length());
        }
        for (row, &(t, dye)) in self.courses.iter().enumerate() {
            let knot = |x: usize| {
                let (p, length, bend) = warp[x];
                // |bend| < 1/4 guarantees a monotone drop on every warp.
                p - Vec3::Y * (length * (t + 4. * t * (1. - t) * bend))
            };
            let mut left = knot(0);
            for x in 0..self.columns {
                let right = knot(x + 1);
                let [u, v] = [upper[x], upper[x + 1]];
                let color = match self.pattern {
                    Pattern::Blocks => dye + (3 + (self.pitch * 2.) as usize) * x / self.columns,
                    Pattern::Diamond => {
                        dye + usize::from((2 * x).abs_diff(self.columns) < self.columns / 3)
                    }
                    Pattern::Medallion => {
                        let repeats = self.pitch.ceil();
                        let a = ((x as f32 + 0.5) * repeats / self.columns as f32).fract();
                        let b = (row as f32 + 0.5) / self.courses.len() as f32;
                        let ring = (a - 0.5).abs() + (b - 0.5).abs();
                        if !(0.07..0.93).contains(&b) {
                            dye
                        } else {
                            (ring * 7.).floor() as usize
                        }
                    }
                    _ => dye,
                };
                let g = &mut cloth[color % 4];
                let (n, a) = chart[x];
                let (m, b) = chart[x + 1];
                g.vertex_quad(
                    [left, right, v, u],
                    [n, m, m, n],
                    [[a, left.y], [b, right.y], [b, v.y], [a, u.y]],
                );
                g.vertex_quad(
                    [u + back, v + back, right + back, left + back],
                    [-n, -m, -m, -n],
                    [[a, u.y], [b, v.y], [b, right.y], [a, left.y]],
                );
                if row == 0 {
                    g.metric_quad([u, v, v + back, u + back], Vec3::Y);
                }
                if x == 0 {
                    g.metric_quad([left, left + back, u + back, u], Vec3::NEG_X);
                }
                if x + 1 == self.columns {
                    g.metric_quad([right, right + back, v + back, v], Vec3::X);
                }
                if t == 1. {
                    g.metric_quad([left, right, right + back, left + back], Vec3::NEG_Y);
                }
                upper[x] = left;
                left = right;
            }
            upper[self.columns] = left;
        }
        for (g, slot) in cloth.into_iter().zip(self.palette) {
            if !g.indices.is_empty() {
                a.append_part(Surface::Fabric, format!("{label}#finish{slot}"), g);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn woven_hangings_share_the_weave_seal_the_hem_and_stay_in_the_frame() {
    use crate::scene::procedural_indoor::objects::{audit, build_object, part_label};
    let mut patterns = [0; 5];
    let mut overhang = 0;
    for seed in 0..192 {
        let mut o = audit::fixture(ObjectKind::WallArt, seed);
        let mut r = stream(seed, 15);
        o.size = Vec3::new(
            r.random_range(0.55..3.6),
            r.random_range(0.67..2.8),
            r.random_range(0.025..0.08),
        );
        o.variant = VARIANT;
        let w = Weaving::sample(&o);
        patterns[w.pattern as usize] += 1;
        overhang += usize::from(w.hem > 0.);
        let mut a = build_object(&o);
        audit::check(&o, &a).unwrap();
        assert!((3..=5).contains(&a.parts.len()));
        assert!(a
            .parts
            .keys()
            .all(|(_, label)| part_label(label) == "picture"));
        a.parts
            .retain(|(surface, _), _| *surface == Surface::Fabric);
        let n = audit::check_shell(&a);
        assert_eq!(
            n,
            4 * (w.columns * w.courses.len() + w.columns + w.courses.len())
        );
        assert!(n < 2000);
        let (lo, hi) = a.bounds();
        assert!(lo.y < o.size.y * 0.105 && hi.y > o.size.y - w.rail && hi.y < o.size.y);
        assert!(lo.z > -o.size.z * 0.5 && hi.z < o.size.z * 0.5);
    }
    assert!(patterns.iter().all(|n| *n > 23));
    assert!((92..163).contains(&overhang));
}
