//! Two flat service panels meet the rounded front and rear of the case.
//! Cut the side sheet at each vent; the dark mesh sits inside the cabinet.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Slots {
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy, serde::Serialize)]
pub(crate) struct Grille {
    pub orientation: Slots,
    pub count: usize,
    /// Coordinates on the side sheet (depth, height), in metres.
    field: Rect,
    open: f32,
    pub inset: f32,
}

#[derive(Clone, Copy, serde::Serialize)]
struct Rect {
    lo: Vec2,
    hi: Vec2,
}

impl Rect {
    fn corners(self) -> [Vec2; 4] {
        [
            self.lo,
            Vec2::new(self.hi.x, self.lo.y),
            self.hi,
            Vec2::new(self.lo.x, self.hi.y),
        ]
    }
}

#[derive(serde::Serialize)]
pub(crate) struct Cooling {
    pub left: Option<Grille>,
    pub right: Option<Grille>,
    half_panel_z: f32,
    panel_x: f32,
    low: f32,
    high: f32,
}

impl Cooling {
    pub(crate) fn sample(p: &ProjectorProgram, seed: u64) -> Self {
        // Endpoints are stations 2 and 30 of the actual 32-sided shell.
        let point = crate::scene::procedural_indoor::geometry::housing_station(p.roundness, 2)
            * p.body.xz()
            * 0.5;
        let low = p.foot + 0.18 * p.body.y;
        let high = p.foot + 0.80 * p.body.y;
        let mut r = stream(seed, u64::from_le_bytes(*b"ProjVent"));
        let primary_left = r.random_bool(0.5);
        let paired = r.random_bool(0.25);
        let mut sample = || {
            let orientation = if r.random_bool(0.5) {
                Slots::Horizontal
            } else {
                Slots::Vertical
            };
            let sheet = Vec2::new(2. * point.y, high - low);
            let size = sheet * Vec2::new(r.random_range(0.48..0.89), r.random_range(0.45..0.84));
            let lo = Vec2::new(-point.y, low)
                + (sheet - size)
                    * Vec2::new(r.random_range(0.10..0.90), r.random_range(0.14..0.86));
            let across = match orientation {
                Slots::Horizontal => size.y,
                Slots::Vertical => size.x,
            };
            let count = (across / r.random_range(0.005..0.012))
                .round()
                .clamp(2., 16.) as usize;
            Grille {
                orientation,
                count,
                field: Rect { lo, hi: lo + size },
                open: r.random_range(0.34..0.65),
                inset: (across / count as f32 * r.random_range(0.35..0.8)).min(p.body.x * 0.05),
            }
        };
        Self {
            left: (primary_left || paired).then(&mut sample),
            right: (!primary_left || paired).then(sample),
            half_panel_z: point.y,
            panel_x: point.x,
            low,
            high,
        }
    }
}

fn point(x: f32, v: Vec2) -> Vec3 {
    Vec3::new(x, v.y, v.x)
}

fn sheet(g: &mut Geometry, x: f32, r: Rect) {
    g.metric_quad(r.corners().map(|v| point(x, v)), Vec3::X * x.signum());
}

impl Grille {
    /// Swap into coordinates where strips run across the first component.
    fn axes(self, v: Vec2) -> Vec2 {
        match self.orientation {
            Slots::Vertical => v,
            Slots::Horizontal => v.yx(),
        }
    }

    fn hole(self, index: usize) -> Rect {
        let lo = self.axes(self.field.lo);
        let hi = self.axes(self.field.hi);
        let pitch = (hi.x - lo.x) / self.count as f32;
        let center = lo.x + (index as f32 + 0.5) * pitch;
        let half = pitch * self.open * 0.5;
        Rect {
            lo: self.axes(Vec2::new(center - half, lo.y)),
            hi: self.axes(Vec2::new(center + half, hi.y)),
        }
    }

    fn build(self, case: &mut Geometry, lining: &mut Geometry, x: f32, bounds: Rect) {
        let lo = self.axes(bounds.lo);
        let hi = self.axes(bounds.hi);
        let field_lo = self.axes(self.field.lo);
        let field_hi = self.axes(self.field.hi);
        let strip = |g: &mut Geometry, u0, u1, v0, v1| {
            sheet(
                g,
                x,
                Rect {
                    lo: self.axes(Vec2::new(u0, v0)),
                    hi: self.axes(Vec2::new(u1, v1)),
                },
            );
        };
        strip(case, lo.x, hi.x, lo.y, field_lo.y);
        strip(case, lo.x, hi.x, field_hi.y, hi.y);
        let back = x - x.signum() * self.inset;
        sheet(lining, back, self.field);
        let mut previous = lo.x;
        for i in 0..self.count {
            let hole = self.hole(i);
            strip(case, previous, self.axes(hole.lo).x, field_lo.y, field_hi.y);
            previous = self.axes(hole.hi).x;
            let center = (hole.lo + hole.hi) * 0.5;
            let corners = hole.corners();
            for j in 0..4 {
                let a = corners[j];
                let b = corners[(j + 1) % 4];
                case.metric_quad(
                    [point(x, a), point(x, b), point(back, b), point(back, a)],
                    point(0., center - (a + b) * 0.5),
                );
            }
        }
        strip(case, previous, hi.x, field_lo.y, field_hi.y);
    }
}

pub(super) fn build(a: &mut Assembly, p: &ProjectorProgram, l: &str, cooling: &Cooling) {
    let curve = housing_outline(p.roundness);
    let mut outline: [Vec2; 26] =
        std::array::from_fn(|i| curve[if i < 13 { i + 2 } else { i + 5 }]);
    // Mirror the four corners exactly, so the inserted side sheets share vertices with the loft.
    let corner = curve[2];
    outline[12] = Vec2::new(-corner.x, corner.y);
    outline[13] = -corner;
    outline[25] = Vec2::new(corner.x, -corner.y);
    let half = p.body.xz() * 0.5;
    let case = a.part(p.housing, l);
    case.housing_sections(
        &[
            (p.foot, half * p.taper),
            (cooling.low, half),
            (cooling.high, half),
            (p.foot + p.body.y, half * p.taper),
        ],
        &outline,
        Transform::IDENTITY,
        true,
        None,
        |band, edge| band != 1 || (edge != 12 && edge != 25),
    );
    let bounds = Rect {
        lo: Vec2::new(-cooling.half_panel_z, cooling.low),
        hi: Vec2::new(cooling.half_panel_z, cooling.high),
    };
    let mut lining = Geometry::default();
    for (x, grille) in [
        (-cooling.panel_x, cooling.left),
        (cooling.panel_x, cooling.right),
    ] {
        if let Some(grille) = grille {
            grille.build(case, &mut lining, x, bounds);
        } else {
            sheet(case, x, bounds);
        }
    }
    a.part(Surface::Ink, l).append(lining);
}

#[cfg(test)]
impl Cooling {
    pub(super) fn probes(&self) -> impl Iterator<Item = (Vec3, f32)> + '_ {
        [(-self.panel_x, self.left), (self.panel_x, self.right)]
            .into_iter()
            .flat_map(|(x, grille)| {
                grille.into_iter().flat_map(move |g| {
                    (0..g.count).map(move |i| {
                        let hole = g.hole(i);
                        (point(x, (hole.lo + hole.hi) * 0.5), g.inset)
                    })
                })
            })
    }
}
