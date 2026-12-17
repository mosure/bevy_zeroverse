//! The last layer of a street is a property line. Fit short straight
//! sections in the gaps beyond patios, leaving the crossing walks open.
//! These are world-space meshes with the same depth and shadow behaviour
//! as the neighboring buildings.
use super::*;
use crate::scene::procedural_indoor::materials::exterior;
mod hedge;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Style {
    Masonry,
    Timber,
    Hedge,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(in super::super) struct Segment {
    pub(super) center: Vec2,
    pub(super) size: Vec2,
    pub(super) yaw: f32,
    pub(super) height: f32,
    pub(super) style: Style,
    finish: u64,
    seed: u64,
}

impl Style {
    pub(super) fn sample(seed: u64) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"LotFence"));
        match r.random_range(0..100) {
            0..22 => None,
            22..47 => Some(Self::Masonry),
            47..66 => Some(Self::Timber),
            _ => Some(Self::Hedge),
        }
    }

    pub(super) fn plan(
        self,
        seed: u64,
        sides: [bool; 4],
        sites: &[Parcel],
        windows: &[WindowView],
        margin: &mut Margin,
    ) -> Vec<Segment> {
        let mut r = stream(seed, u64::from_le_bytes(*b"LotLines"));
        let (depth, height) = match self {
            Self::Masonry => (r.random_range(0.32..0.49), r.random_range(1.1..2.45)),
            Self::Timber => (r.random_range(0.14..0.21), r.random_range(1.28..2.3)),
            Self::Hedge => (r.random_range(0.67..1.48), r.random_range(1.43..3.2)),
        };
        let target = r.random_range(1..=3);
        let finish = r.random();
        let mut rows = Vec::new();
        let start = r.random_range(0..4);
        let mut fit = |eye: Vec2, axis: Vec2| {
            let rng = &mut r;
            // Search on both sides of the centre line. A facade often
            // fills the middle of the view from a window. Shorten the
            // section for tight sites, retaining the same building stock.
            let sweep = rng.random_range(0.57..0.91);
            let sign = if rng.random_bool(0.5) { 1. } else { -1. };
            for trial in 0..12 {
                let angle = (trial as f32 + rng.random_range(0.05..0.95)) * sweep / 12.;
                let d = Vec2::from_angle(angle * if trial % 2 == 0 { sign } else { -sign })
                    .rotate(axis);
                let length = rng.random_range(8.5..17.8) * (1.0 - 0.043 * trial as f32);
                let size = Vec2::new(length, depth);
                let y = height * rng.random_range(0.88..1.);
                // Keep the furthest top corner inside the finite sky.
                let radius = (margin.limit.powi(2) - y * y - 0.25 * length * length).sqrt()
                    - 0.5 * depth
                    - rng.random_range(0.21..1.37);
                let offset = eye.dot(d);
                let span = radius * radius - eye.length_squared() + offset * offset;
                if span <= offset * offset {
                    continue;
                }
                let center = eye + d * (span.sqrt() - offset);
                let yaw = center.x.atan2(center.y) + rng.random_range(-0.17..0.17);
                let area = Footprint::oriented(center, size, yaw);
                if below_sky(center, size, yaw, y, margin.limit)
                    && margin.clear(area)
                    && margin.visible(eye, center)
                {
                    margin.reserved.push(area);
                    rows.push(Segment {
                        center,
                        size,
                        yaw,
                        height: y,
                        style: self,
                        finish,
                        seed: rng.random(),
                    });
                    break;
                }
            }
            rows.len() == target
        };
        if sides.contains(&true) {
            for i in 0..8 {
                let side = (start + i) % 4;
                if sides[side] && fit(Vec2::ZERO, OUTWARD[side]) {
                    break;
                }
            }
        } else {
            for site in sites.iter().filter(|p| matches!(p.kind, 2 | 3)) {
                let Some(eye) = vista::facing(windows, site) else {
                    continue;
                };
                if fit(eye, (site.center - eye).normalize()) {
                    break;
                }
            }
        }
        rows
    }
}

impl Segment {
    pub(in super::super) fn measure(self, out: &mut Vec<(&'static str, f32)>) {
        out.extend([
            ("exterior_boundary_style", self.style as u8 as f32),
            ("exterior_boundary_span_m", self.size.x),
            ("exterior_boundary_height_m", self.height),
        ]);
    }

    pub(in super::super) fn build(self, a: &mut Assembly) {
        let mut r = stream(self.seed, u64::from_le_bytes(*b"Boundary"));
        if self.style == Style::Hedge {
            hedge::build(a, self, &mut r);
            return;
        }
        let rotation = Quat::from_rotation_y(self.yaw);
        let base = self.center.extend(ground::GRADE).xzy();
        let solid = self.style == Style::Masonry;
        let pitch = if solid {
            r.random_range(2.55..4.35)
        } else {
            r.random_range(1.54..2.53)
        };
        let top = self.height;
        let width = self.size.x;
        let depth = self.size.y;
        let cap = if solid {
            r.random_range(0.045..0.10)
        } else {
            r.random_range(0.035..0.063)
        };
        let (panel, pier) = if solid {
            let mut stock = stream(self.finish, u64::from_le_bytes(*b"LotStone"));
            (
                [Surface::Concrete, Surface::Terracotta, Surface::Paint][stock.random_range(0..3)],
                Surface::Concrete,
            )
        } else {
            (Surface::WoodEdge, Surface::Metal)
        };
        let mut stock = |surface, x, lo, hi, span, gauge| {
            let tf =
                Transform::from_translation(base + rotation * Vec3::new(x, (lo + hi) * 0.5, 0.))
                    .with_rotation(rotation);
            let label = exterior::label(surface, "other_structure", self.finish);
            a.part(surface, &label)
                .cuboid(Vec3::new(span, hi - lo, gauge), 0., tf);
        };
        // Post ends enclose the end cuts of the panels. Caps cover all
        // uprights and have a deeper drip edge on either side.
        let end = top - cap;
        let post = depth * 0.77;
        let span = width - post - 0.065;
        let bays = (span / pitch).round().max(1.) as usize;
        for i in 0..=bays {
            stock(
                pier,
                (i as f32 / bays as f32 - 0.5) * span,
                -0.026,
                end + 0.009,
                post,
                post,
            );
        }
        stock(
            if solid {
                Surface::Concrete
            } else {
                Surface::WoodEdge
            },
            0.,
            end,
            top,
            width,
            depth,
        );
        if solid {
            stock(panel, 0., -0.02, end + 0.005, span, depth * 0.58);
        } else {
            let foot = r.random_range(0.12..0.35);
            stock(Surface::Concrete, 0., -0.015, foot, span, depth * 0.65);
            // Broad, overlapping courses read as weatherboards even at
            // grazing angles. The overlap is in depth, with no light slits.
            let count = ((end - foot) / r.random_range(0.13..0.225)).round().max(3.) as usize;
            let rise = (end - foot) / count as f32;
            for i in 0..count {
                let lo = foot + i as f32 * rise;
                stock(
                    panel,
                    0.,
                    lo - 0.004,
                    lo + rise,
                    span - 0.012,
                    depth * if i % 2 == 0 { 0.33 } else { 0.48 },
                );
            }
        }
    }
}
