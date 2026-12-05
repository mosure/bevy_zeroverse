//! Sewn or moulded spherical panels. Channels share vertices with the covers
//! geometrically, so a ball has one optical surface and a closed silhouette.
use super::*;
use crate::scene::procedural_indoor::materials::sport;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub(super) fn dimensions(kind: ObjectKind, r: &mut impl Rng) -> Vec3 {
    let circumference = match kind {
        ObjectKind::Volleyball => r.random_range(0.65..=0.67),
        _ if r.random_bool(0.42) => r.random_range(0.715..=0.73),
        _ => r.random_range(0.75..=0.77),
    };
    Vec3::splat(circumference / PI)
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct BallPanels {
    pub phase_radians: f32,
    pub bend_radians: f32,
    pub twist_radians: f32,
    pub accent_sector: usize,
    pub channel_width_m: f32,
    pub resting_meridian: usize,
    pub resting_latitude: f32,
}

impl BallPanels {
    pub fn for_object(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BallSewn"));
        Self {
            phase_radians: r.random_range(0.0..TAU),
            bend_radians: r.random_range(0.16..0.32),
            twist_radians: r.random_range(0.32..0.65) * if r.random_bool(0.5) { -1. } else { 1. },
            accent_sector: r.random_range(0..3),
            channel_width_m: if o.kind == ObjectKind::Basketball {
                r.random_range(0.0024..0.0040)
            } else {
                r.random_range(0.0011..0.0024)
            },
            resting_meridian: r.random_range(
                0..if o.kind == ObjectKind::Basketball {
                    4
                } else {
                    6
                },
            ),
            resting_latitude: [-FRAC_PI_2, -1.02, -0.46, 0.23, 0.46, 1.02][r.random_range(0..6)],
        }
    }

    fn normal(self, angle: f32, latitude: f32, basketball: bool) -> Vec3 {
        if latitude == -FRAC_PI_2 {
            return Vec3::NEG_Y;
        }
        if latitude == FRAC_PI_2 {
            return Vec3::Y;
        }
        let warp = if basketball {
            1.65 * latitude.cos().powi(2)
        } else {
            (2. * latitude).sin()
        };
        let lat = latitude + self.bend_radians * warp * (2. * angle + self.phase_radians).cos();
        let lon = if basketball {
            angle
        } else {
            angle + self.twist_radians * (1.8 * lat).sin()
        };
        Vec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin())
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let basketball = o.kind == ObjectKind::Basketball;
    let radius = o.size.y * 0.5;
    let panels = BallPanels::for_object(o);
    let half_channel = 0.5 * panels.channel_width_m / radius;
    let sectors = if basketball { 4 } else { 6 };
    let down = panels.normal(
        panels.resting_meridian as f32 * TAU / sectors as f32,
        panels.resting_latitude,
        basketball,
    );
    let rest = Quat::from_rotation_arc(down, Vec3::NEG_Y);
    let latitudes = [
        -FRAC_PI_2,
        -1.28,
        -1.02,
        -0.70 - half_channel,
        -0.70 + half_channel,
        -0.46,
        -0.23,
        -half_channel,
        half_channel,
        0.23,
        0.46,
        0.70 - half_channel,
        0.70 + half_channel,
        1.02,
        1.28,
        FRAC_PI_2,
    ];
    let stations = sectors * 9;
    let mut groups: [Geometry; 3] = Default::default();
    // Normals and per-material indices are reused across adjacent panels.
    // The closing meridian has the opening geometry and an unwrapped U coordinate.
    let column = |j: usize| {
        let sector = j / 9;
        let slice = j % 9;
        let start = TAU * sector as f32 / sectors as f32;
        let offset = if slice == 0 {
            0.
        } else {
            2. * half_channel + (TAU / sectors as f32 - 2. * half_channel) * (slice - 1) as f32 / 8.
        };
        let lon = start + offset;
        let angle = if j == stations { 0. } else { lon };
        latitudes.map(|lat| BallVertex {
            normal: rest * panels.normal(angle, lat, basketball),
            uv: [lon * radius, lat * radius],
            indices: [None; 3],
        })
    };
    let mut left = column(0);
    for j in 0..stations {
        let mut right = column(j + 1);
        for i in 1..latitudes.len() {
            let band = usize::from(i > 4) + usize::from(i > 12);
            // Two meridian circles and one bowed equator divide a basketball
            // into eight panels. Volleyball covers use six twisted three-panel gores.
            let group = if j % 9 == 0
                || (if basketball {
                    i == 8
                } else {
                    matches!(i, 4 | 12)
                }) {
                2
            } else if !basketball && (j / 9 + band) % 3 == panels.accent_sector {
                1
            } else {
                0
            };
            let g = &mut groups[group];
            let a = left[i - 1].index(g, group, radius);
            let c = right[i].index(g, group, radius);
            if i < latitudes.len() - 1 {
                let b = left[i].index(g, group, radius);
                g.indices.extend([a, b, c]);
            }
            if i > 1 {
                let d = right[i - 1].index(g, group, radius);
                g.indices.extend([a, c, d]);
            }
        }
        left = right;
    }
    let body = if basketball {
        sport::BALL_ORANGE
    } else {
        sport::BALL_CREAM
    };
    let seam = if basketball {
        (Surface::Rubber, sport::CORD)
    } else {
        (Surface::Leather, sport::BALL_SEAM)
    };
    for ((s, label), g) in [
        (Surface::Leather, body),
        (Surface::Leather, sport::BALL_ACCENT),
        seam,
    ]
    .into_iter()
    .zip(groups)
    {
        if !g.indices.is_empty() {
            a.part(s, label).append(g);
        }
    }
}

struct BallVertex {
    normal: Vec3,
    uv: [f32; 2],
    indices: [Option<u32>; 3],
}

impl BallVertex {
    fn index(&mut self, g: &mut Geometry, group: usize, radius: f32) -> u32 {
        *self.indices[group].get_or_insert_with(|| {
            let i = g.positions.len() as u32;
            g.positions
                .push(((self.normal + Vec3::Y) * radius).to_array());
            g.normals.push(self.normal.to_array());
            g.uvs.push(self.uv);
            i
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sports_ball_panels_are_closed_rounded_grounded_and_batched() {
        use std::collections::BTreeMap;
        for seed in 0..16 {
            for kind in [ObjectKind::Basketball, ObjectKind::Volleyball] {
                let o = super::super::super::audit::fixture(kind, seed);
                let mut a = Assembly::default();
                build(&mut a, &o);
                assert_eq!(
                    a.parts.len(),
                    if kind == ObjectKind::Basketball { 2 } else { 3 }
                );
                let r = 0.5 * o.size.y;
                let mut edges = BTreeMap::new();
                let mut lowest = 1.0_f32;
                for g in a.parts.values() {
                    for (&p, &n) in g.positions.iter().zip(&g.normals) {
                        let p = Vec3::from_array(p);
                        let n = Vec3::from_array(n);
                        assert!(((p - Vec3::Y * r).length() - r).abs() < 1e-6 && n.is_normalized());
                        lowest = lowest.min(p.y);
                    }
                    for t in g.indices.as_chunks::<3>().0 {
                        let p = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                        assert!((p[1] - p[0]).cross(p[2] - p[0]).dot(p[0] - Vec3::Y * r) > 0.);
                        let key =
                            |p: Vec3| p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
                        for i in 0..3 {
                            let mut e = [key(p[i]), key(p[(i + 1) % 3])];
                            e.sort_unstable();
                            *edges.entry(e).or_insert(0) += 1;
                        }
                    }
                }
                assert!(lowest.abs() < 1e-6 && edges.values().all(|&n| n == 2));
            }
        }
    }
}
