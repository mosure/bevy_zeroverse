//! Weather-resistant reliefs for shared spaces. A folded panel has one
//! continuous skin. Roundels leave the actual wall exposed between works.
use super::*;
use crate::scene::procedural_indoor::geometry::patch;
mod roundels;

pub(crate) const VARIANT: u32 = 0xc48;
pub(crate) const ROUNDELS: u32 = 0xc49;

pub(crate) fn variant(seed: u64) -> u32 {
    if stream(seed, u64::from_le_bytes(*b"RoundSet")).random_bool(0.43) {
        ROUNDELS
    } else {
        VARIANT
    }
}

pub(crate) fn applies(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::WallArt && matches!(o.variant, VARIANT | ROUNDELS)
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    if o.variant == ROUNDELS {
        roundels::Arrangement::sample(o).build(a, o);
    } else {
        Design::sample(o).build(a, o);
    }
}

pub(in crate::scene::procedural_indoor::objects) fn description(
    o: &IndoorObject,
) -> serde_json::Value {
    if o.variant == ROUNDELS {
        serde_json::json!(roundels::Arrangement::sample(o))
    } else {
        serde_json::json!(Design::sample(o))
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum Pattern {
    Swell,
    Ripple,
    Chevron,
}

#[derive(Debug, Clone, serde::Serialize)]
struct Design {
    pattern: Pattern,
    columns: u32,
    rows: u32,
    center: Vec2,
    pitch: f32,
    slope: f32,
    phase: f32,
    palette: [Surface; 3],
    split: bool,
}

impl Design {
    fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"GlzeFold"));
        let module = r.random_range(0.14..0.42);
        use Surface::{Ceramic, Concrete, Metal, Terracotta, Wood};
        let palette = match r.random_range(0..8) {
            0 => [Ceramic; 3],
            1 => [Terracotta; 3],
            2 => [Wood, Metal, Wood],
            3 | 4 => [Concrete, Ceramic, Terracotta],
            5 => [Metal, Ceramic, Metal],
            _ => [Terracotta, Ceramic, Metal],
        };
        Self {
            pattern: match r.random_range(0..3) {
                0 => Pattern::Swell,
                1 => Pattern::Ripple,
                _ => Pattern::Chevron,
            },
            columns: (o.size.x / module).round().clamp(7., 24.) as u32,
            rows: (o.size.y / (module * r.random_range(0.66..1.41)))
                .round()
                .clamp(3., 10.) as u32,
            center: Vec2::new(r.random_range(0.12..0.88), r.random_range(-0.28..1.28)),
            pitch: r.random_range(0.65..1.85),
            slope: r.random_range(-0.48..0.48),
            phase: r.random_range(0.0..1.),
            palette,
            split: r.random_bool(0.54),
        }
    }

    // Signed distance in design space controls both pigment and relief.
    // Adjacent tiles follow the same movement, even across a colour change.
    fn motif(&self, at: Vec2) -> (Vec2, f32, usize) {
        let p = at - self.center;
        let run = p.x * self.pitch;
        let rise = p.y + p.x * self.slope;
        let band = match self.pattern {
            Pattern::Swell => 0.83 * rise + 0.27 * (TAU * run).sin(),
            Pattern::Ripple => Vec2::new(run, 0.65 * rise).length() * 1.35,
            Pattern::Chevron => 0.53 * rise + (run * 1.5).abs(),
        } + self.phase;
        let (sin, cos) = (band * TAU).sin_cos();
        let index = if cos < -0.45 {
            0
        } else if cos < 0.36 {
            1
        } else {
            2
        };
        (
            Vec2::splat(0.5) + Vec2::new(sin, cos) * 0.21,
            0.67 + 0.33 * sin,
            index,
        )
    }

    fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let n = self.columns;
        let m = self.rows;
        let unit = Vec2::new(1. / n as f32, 1. / m as f32);
        let cell = o.size.xy() * unit;
        let trough = -0.24 * o.size.z;
        let back = -0.5 * o.size.z;
        let grid = |i: u32, j: u32| {
            (Vec2::new(i as f32, j as f32) * cell - Vec2::X * (o.size.x * 0.5)).extend(trough)
        };
        let mut bands = [
            Geometry::default(),
            Geometry::default(),
            Geometry::default(),
        ];
        for j in 0..m {
            for i in 0..n {
                let at = Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * unit;
                let (tip, height, pigment) = self.motif(at);
                let corners = [
                    grid(i, j),
                    grid(i + 1, j),
                    grid(i + 1, j + 1),
                    grid(i, j + 1),
                ];
                let top = corners[0] + (cell * tip).extend(height * (o.size.z * 0.5 - trough));
                let border = [j == 0, i + 1 == n, j + 1 == m, i == 0];
                for (side, edge) in border.into_iter().enumerate() {
                    let u = corners[side];
                    let v = corners[(side + 1) % 4];
                    let color = if self.split && side == 2 {
                        (pigment + 1) % 3
                    } else {
                        pigment
                    };
                    facet(&mut bands[color], [u, v, top]);
                    if edge {
                        let rear0 = u.xy().extend(back);
                        let rear1 = v.xy().extend(back);
                        let wall = &mut bands[0];
                        wall.metric_quad([rear0, rear1, v, u], ALONG[side].cross(Vec3::Z));
                        facet(wall, [rear1, rear0, Vec3::new(0., o.size.y * 0.5, back)]);
                    }
                }
            }
        }
        for (surface, g) in self.palette.into_iter().zip(bands) {
            if !g.indices.is_empty() {
                a.append_part(surface, "picture".into(), g);
            }
        }
    }
}

fn facet(g: &mut Geometry, p: [Vec3; 3]) {
    let normal = (p[1] - p[0]).cross(p[2] - p[0]);
    patch::write(g, p, p.map(|v| v.xy().to_array()), [normal; 3], &[0, 1, 2]);
}

#[cfg(test)]
#[test]
fn courtyard_relief_is_one_closed_skin_with_a_flat_mount_and_continuous_face() {
    use crate::scene::procedural_indoor::objects::{audit, build_object};
    let mut styles = [0; 3];
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::WallArt, seed);
        o.variant = VARIANT;
        let mut r = stream(seed, 14);
        o.size = Vec3::new(
            r.random_range(2.25..7.45),
            r.random_range(0.78..2.34),
            r.random_range(0.055..0.119),
        );
        let d = Design::sample(&o);
        styles[d.pattern as usize] += 1;
        let a = build_object(&o);
        audit::check(&o, &a).unwrap();
        let faces = audit::check_shell(&a);
        assert_eq!(
            faces,
            (d.rows * d.columns * 4 + 6 * (d.rows + d.columns)) as usize
        );
        assert!(faces <= 1164 && a.parts.len() <= 3);
        let mut area = [0_f64; 2];
        for ((_, label), g) in &a.parts {
            assert_eq!(
                crate::scene::procedural_indoor::objects::part_label(label),
                "picture"
            );
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let z = (b - a).cross(c - a).z;
                if z < 0. {
                    assert_eq!([a.z, b.z, c.z], [-o.size.z * 0.5; 3]);
                }
                area[usize::from(z > 0.)] += 0.5 * f64::from(z.abs());
            }
        }
        assert!(area
            .iter()
            .all(|s| (s - f64::from(o.size.x * o.size.y)).abs() < 1e-5));
    }
    assert!(styles.iter().all(|n| *n > 12));
}
