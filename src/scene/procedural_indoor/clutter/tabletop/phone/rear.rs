//! Rear module construction in the handset's portrait frame. Negative Z is the top.
use super::*;
use crate::scene::procedural_indoor::geometry::{housing_front_z, housing_outline};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Serialize)]
#[repr(u8)]
#[serde(into = "u8")]
pub enum RearMount {
    CornerPlate,
    Crossbar,
    Medallion,
    VerticalPill,
    SeparateRings,
    DiagonalPair,
}

impl From<RearMount> for u8 {
    fn from(mount: RearMount) -> Self {
        mount as u8
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct FoldedWindow {
    pub lens: usize,
    /// Half-size of the rounded rectangular telephoto window and its collar.
    pub half_span: Vec2,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RearCamera {
    pub camera_layout: RearMount,
    /// For separate rings this describes the installation footprint on the back cover.
    pub island_center: Vec2,
    pub island_span: Vec2,
    pub island_roundness: f32,
    pub island_height: f32,
    pub lens_count: usize,
    pub lens_centers: [Vec2; 4],
    pub lens_radius: f32,
    pub lens_radii: [f32; 4],
    pub barrel_height: f32,
    pub folded_window: Option<FoldedWindow>,
    pub rear_flash: Option<RearFlash>,
    pub optical_fraction: f32,
    pub glazed_island: bool,
}

impl RearMount {
    fn sample(r: &mut impl Rng) -> Self {
        match r.random_range(0..100) {
            0..27 => Self::CornerPlate,
            27..40 => Self::Crossbar,
            40..52 => Self::Medallion,
            52..72 => Self::VerticalPill,
            72..92 => Self::SeparateRings,
            _ => Self::DiagonalPair,
        }
    }

    fn count(self, r: &mut impl Rng) -> usize {
        if self == Self::DiagonalPair {
            return 2;
        }
        match r.random_range(0..100) {
            0..17 => 1,
            17..54 => 2,
            54..91 => 3,
            _ if self == Self::VerticalPill => 3,
            _ => 4,
        }
    }

    /// Full width and length in units of handset width, and superellipse exponent.
    fn profile(self, count: usize, r: &mut impl Rng) -> (Vec2, f32) {
        match self {
            Self::CornerPlate | Self::DiagonalPair => {
                let width = r.random_range(0.30..0.54);
                (
                    Vec2::new(width, width * r.random_range(0.87..1.28)),
                    r.random_range(3.2..9.),
                )
            }
            Self::Crossbar => (
                Vec2::new(r.random_range(0.68..0.90), r.random_range(0.20..0.32)),
                r.random_range(2.6..9.0),
            ),
            Self::Medallion => {
                let width = r.random_range(0.42..0.69);
                (
                    Vec2::new(width, width * r.random_range(0.89..1.12)),
                    r.random_range(2.0..2.6),
                )
            }
            Self::VerticalPill => {
                let width = r.random_range(0.185..0.29);
                let length = width * (count as f32 * 0.72 + 0.66) * r.random_range(0.90..1.08);
                (Vec2::new(width, length), r.random_range(2.0..4.4))
            }
            Self::SeparateRings => {
                let width = if count >= 3 {
                    r.random_range(0.34..0.52)
                } else {
                    r.random_range(0.20..0.35)
                };
                (Vec2::new(width, width * r.random_range(0.98..1.46)), 6.)
            }
        }
    }

    /// Lens centres in local half-extents of the module. Many full-width bars
    /// reserve the opposite end for the flash or antenna and cluster the optics.
    fn stations(self, n: usize, side: f32, r: &mut impl Rng) -> [Vec2; 4] {
        let x = r.random_range(0.32..0.52);
        let z = r.random_range(0.31..0.50);
        let reflected = if r.random_bool(0.5) { -1. } else { 1. };
        let mut points = [Vec2::ZERO; 4];
        match self {
            Self::Crossbar | Self::VerticalPill => {
                let (spread, bias) = if self == Self::Crossbar {
                    let extent = if n < 3 {
                        r.random_range(0.18..0.36)
                    } else {
                        r.random_range(0.38..0.58)
                    };
                    (extent, side * r.random_range(0.10..0.77 - extent))
                } else {
                    (r.random_range(0.38..0.62), r.random_range(-0.055..0.055))
                };
                let cross = r.random_range(-0.14..0.14);
                for (i, at) in points[..n].iter_mut().enumerate() {
                    let t = if n == 1 {
                        0.
                    } else {
                        2. * i as f32 / (n - 1) as f32 - 1.
                    };
                    let along = bias + spread * t;
                    *at = if self == Self::Crossbar {
                        Vec2::new(along, cross)
                    } else {
                        Vec2::new(cross, along)
                    };
                }
            }
            _ => match n {
                1 => {
                    points[0] = Vec2::new(
                        side * r.random_range(0.02..0.28),
                        r.random_range(-0.22..0.14),
                    )
                }
                2 => {
                    let dx = if self == Self::DiagonalPair || r.random_bool(0.48) {
                        x
                    } else {
                        r.random_range(0.0..0.08)
                    };
                    points[..2].copy_from_slice(&[Vec2::new(dx, -z), Vec2::new(-dx, z)]);
                }
                3 => {
                    // A side-by-side pair beside the taller main/secondary column.
                    points[..3].copy_from_slice(&[
                        Vec2::new(-x, -z),
                        Vec2::new(-x, z),
                        Vec2::new(x, r.random_range(-0.20..0.25)),
                    ]);
                }
                _ => {
                    points = [
                        Vec2::new(-x, -z),
                        Vec2::new(-x, z),
                        Vec2::new(x, -z),
                        Vec2::new(x, z * r.random_range(0.55..1.05)),
                    ];
                }
            },
        }
        if self != Self::Crossbar {
            for at in &mut points[..n] {
                at.x *= reflected;
            }
        }
        points
    }
}

impl RearCamera {
    pub fn has_island(&self) -> bool {
        self.camera_layout != RearMount::SeparateRings
    }

    pub(super) fn sample(o: &IndoorObject, p: &PhoneProgram) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"RearPack"));
        let mount = RearMount::sample(&mut r);
        let n = mount.count(&mut r);
        let (relative_span, exponent) = mount.profile(n, &mut r);
        let span = (relative_span * p.span.x).min(p.span * Vec2::new(0.91, 0.47));
        let side = if r.random_bool(0.83) { -1. } else { 1. };
        let centered = match mount {
            RearMount::Crossbar => true,
            RearMount::Medallion => r.random_bool(0.67),
            RearMount::VerticalPill => r.random_bool(0.14),
            _ => r.random_bool(0.045),
        };
        let half_cover = p.span * 0.47;
        let half = span * 0.5;
        let margin = p.span.x * r.random_range(0.017..0.049);
        let lateral = if centered {
            r.random_range(-0.29..0.29)
        } else {
            side * r.random_range(0.69..0.99)
        };
        let x = (half_cover.x - half.x - margin).max(0.) * lateral;
        // Place the outermost corner on the actual tessellated cover, including
        // clearance for a ledge or bumper. No retry or post-fit scaling.
        let edge = housing_front_z(half_cover, p.roundness, x.abs() + half.x);
        let inset = p.span.y * r.random_range(0.009..0.108);
        let center = Vec2::new(x, edge + half.y + margin + inset);
        let stations = mount.stations(n, side, &mut r);
        let offsets = stations.map(|at| at * half);
        let centers = offsets.map(|at| center + at);
        let (_, mut radii) = optics::rear_radii(o.seed, n, f32::INFINITY);
        // The top is a convex 32-gon. Reflection symmetry reduces a true
        // edge-distance calculation to its eight first-quadrant edges.
        let outline = housing_outline(exponent);
        let top = span * 0.48;
        for edge in outline[..=8].windows(2) {
            let a = edge[0] * top;
            let inward = ((edge[1] - edge[0]) * top).perp().normalize();
            for (i, radius) in radii[..n].iter_mut().enumerate() {
                *radius = radius.min(0.92 * inward.dot(offsets[i].abs() - a));
            }
        }
        for i in 0..n {
            for j in 0..i {
                let cap = offsets[i].distance(offsets[j]) * 0.47;
                radii[i] = radii[i].min(cap);
                radii[j] = radii[j].min(cap);
            }
        }
        let folded_window = (n >= 2 && r.random_bool(if n > 2 { 0.32 } else { 0.11 })).then(|| {
            let lens = r.random_range(0..n);
            let aspect = r.random_range(1.24..1.88);
            let axes = if r.random_bool(0.76) {
                Vec2::new(aspect, 1.)
            } else {
                Vec2::new(1., aspect)
            };
            FoldedWindow {
                lens,
                half_span: axes.normalize() * radii[lens],
            }
        });
        let headroom = (o.size.y - p.body_height - p.face_height) * 0.96;
        let island_height = if mount == RearMount::SeparateRings {
            0.
        } else {
            headroom.min(0.0028) * r.random_range(0.34..0.69)
        };
        let barrel_height = (headroom - island_height).min(0.0029) * r.random_range(0.48..0.94);
        Self {
            camera_layout: mount,
            island_center: center,
            island_span: span,
            island_roundness: exponent,
            island_height,
            lens_count: n,
            lens_centers: centers,
            lens_radii: radii,
            lens_radius: radii.into_iter().fold(0., f32::max),
            barrel_height,
            folded_window,
            rear_flash: None,
            optical_fraction: r.random_range(0.61..0.85),
            glazed_island: mount != RearMount::SeparateRings && r.random_bool(0.51),
        }
    }
}
