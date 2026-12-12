//! Loose items at the bottom of a wastebasket. The product shell and the
//! occupancy use separate random streams, including for paired station bins.
use super::*;
use crate::scene::procedural_indoor::materials::{drinkware, package_print, variants};

mod mesh;
pub(crate) const VERSION: u32 = 369;
const MAX_PIECES: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum DiscardKind {
    CrumpledPaper,
    FoldedPaper,
    CrushedCan,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Discard {
    pub kind: DiscardKind,
    pub size_m: Vec3,
    pub center_xz_m: Vec2,
    pub yaw: f32,
    pub shape_seed: u64,
    pub kraft: bool,
}

impl Discard {
    fn sample(kind: DiscardKind, r: &mut impl Rng) -> Self {
        let size_m = match kind {
            DiscardKind::CrumpledPaper => {
                let width = r.random_range(0.043..0.097);
                Vec3::new(
                    width,
                    width * r.random_range(0.42..0.90),
                    width * r.random_range(0.64..1.05),
                )
            }
            DiscardKind::FoldedPaper => Vec3::new(
                r.random_range(0.061..0.155),
                r.random_range(0.009..0.032),
                r.random_range(0.031..0.078),
            ),
            DiscardKind::CrushedCan => {
                let diameter = r.random_range(0.052..0.069);
                Vec3::new(
                    diameter,
                    r.random_range(0.020..0.055),
                    diameter * r.random_range(0.86..1.0),
                )
            }
        };
        Self {
            kind,
            size_m,
            center_xz_m: Vec2::ZERO,
            yaw: r.random_range(0.0..TAU),
            shape_seed: r.random(),
            kraft: kind != DiscardKind::CrushedCan && r.random_bool(0.24),
        }
    }

    pub(super) fn radius(&self) -> f32 {
        0.5 * self.size_m.xz().length()
    }

    pub(super) fn passes(&self, inlet: StationInlet) -> bool {
        // A sheet can enter lengthwise on edge. A crushed can can enter end-on.
        // Inscribe the chosen cross-section in the clear (bevel-excluded) throat.
        let section = match self.kind {
            DiscardKind::CrushedCan => self.size_m.xz(),
            _ => Vec2::new(self.size_m.xz().min_element(), self.size_m.y),
        };
        let opening = inlet.width_depth_m;
        let long = section.max_element() / opening.max_element();
        let short = section.min_element() / opening.min_element();
        if self.kind == DiscardKind::CrushedCan {
            long.max(short) < 0.95
        } else {
            long * long + short * short < 0.94
        }
    }
}

pub(super) fn sample(seed: u64, p: &BinProgram) -> Vec<Discard> {
    if matches!(p.lid, 1 | 2) {
        return vec![];
    }
    let mut r = stream(
        seed,
        u64::from_le_bytes(*b"BinWaste") ^ p.waste_stream as u64,
    );
    if !r.random_bool(0.62) {
        return vec![];
    }
    // Fit inside the narrowest rigid section and the most inward fold of the liner.
    let inset = p.liner.map_or(0., |l| l.roll_m + 1.2 * l.gather_m);
    let half = (p.cavity_half(p.floor) - inset) * 0.96;
    if half.min_element() <= 0. {
        return vec![];
    }
    let count = r.random_range(1..=MAX_PIECES);
    let mut pieces = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = match p.inlet.map(|v| v.kind) {
            Some(InletKind::BottlesAndCans) => DiscardKind::CrushedCan,
            Some(InletKind::Paper) => DiscardKind::FoldedPaper,
            _ => match r.random_range(0..10) {
                0..=4 => DiscardKind::CrumpledPaper,
                5..=7 => DiscardKind::FoldedPaper,
                _ => DiscardKind::CrushedCan,
            },
        };
        let mut piece = Discard::sample(kind, &mut r);
        if p.inlet.is_some_and(|inlet| !piece.passes(inlet))
            || piece.size_m.y >= p.body.y - p.rim_height - p.floor
        {
            continue;
        }
        let (sin, cos) = piece.yaw.sin_cos();
        let x = 0.5 * piece.size_m.x * Vec2::new(cos, -sin);
        let z = 0.5 * piece.size_m.z * Vec2::new(sin, cos);
        let radius = piece.radius();
        for _ in 0..8 {
            let center = half * Vec2::new(r.random_range(-1.0..1.0), r.random_range(-1.0..1.0));
            let corners = [x + z, x - z, -x + z, -x - z];
            if corners
                .iter()
                .any(|q| ((center + *q) / half).length_squared() >= 1.)
            {
                continue;
            }
            if p.lid == 3
                && (center.x - 0.5 * p.body.x * p.divider_x).abs() < x.x.abs() + z.x.abs() + p.wall
            {
                continue;
            }
            if pieces.iter().any(|v: &Discard| {
                center.distance_squared(v.center_xz_m) < (radius + v.radius() + 0.002).powi(2)
            }) {
                continue;
            }
            piece.center_xz_m = center;
            pieces.push(piece);
            break;
        }
    }
    pieces
}

/// Height of the actual triangular fan closing the liner, sampled between its
/// drawn centre and the two boundary vertices that bracket this point.
pub(super) fn floor_at(p: &BinProgram, foot: Option<&shell::Ring>, q: Vec2) -> f32 {
    let (Some(foot), Some(liner)) = (foot, p.liner) else {
        return p.floor;
    };
    let center = p.floor + 0.36 * liner.roll_m;
    for (a, b) in foot.iter().zip(foot.iter().cycle().skip(1)) {
        let (a, b) = (a.xz(), b.xz());
        if a.perp_dot(q) >= -1e-9 && q.perp_dot(b) >= -1e-9 {
            let t = (q.perp_dot(b - a) / a.perp_dot(b)).clamp(0., 1.);
            return center + t * (foot[0].y - center);
        }
    }
    center
}

pub(super) fn build(a: &mut Assembly, p: &BinProgram, foot: Option<&shell::Ring>) {
    for item in &p.contents {
        let tf = Transform::from_xyz(item.center_xz_m.x, 0., item.center_xz_m.y)
            .with_rotation(Quat::from_rotation_y(item.yaw));
        let mut body = Geometry::default();
        let mut ends = Geometry::default();
        let (surface, label) = match item.kind {
            DiscardKind::CrushedCan => {
                mesh::can(&mut body, &mut ends, item, tf);
                (
                    Surface::Metal,
                    format!(
                        "drink_container#finish{}",
                        variants::object_slot(Surface::Metal, item.shape_seed, None)
                    ),
                )
            }
            kind => {
                if kind == DiscardKind::FoldedPaper {
                    mesh::folded(&mut body, item, tf);
                } else {
                    mesh::crumpled(&mut body, item, tf);
                }
                (
                    Surface::Paper,
                    if item.kraft {
                        format!("paper#finish{}", drinkware::KRAFT_SLOT)
                    } else {
                        "paper".into()
                    },
                )
            }
        };
        // Lower the rigid piece until its first vertex meets the actual bottom.
        // Only vertices within the shallow liner relief can set the resting height.
        let height = if let Some(liner) = p.liner {
            body.positions
                .iter()
                .chain(&ends.positions)
                .filter(|v| v[1] <= liner.roll_m)
                .map(|v| floor_at(p, foot, Vec2::new(v[0], v[2])) - v[1])
                .fold(p.floor, f32::max)
        } else {
            p.floor
        };
        for pos in body.positions.iter_mut().chain(&mut ends.positions) {
            pos[1] += height;
        }
        a.part(surface, &label).append(body);
        if !ends.indices.is_empty() {
            a.part(Surface::Metal, package_print::ALUMINUM).append(ends);
        }
    }
}
