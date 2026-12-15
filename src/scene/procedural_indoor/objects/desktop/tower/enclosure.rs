//! Formed access covers and load-bearing feet. The screen is cut into the
//! finished panel plane, so an inset never leaves a second skin over a vent.
use super::face::{corners, Plane};
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Footing {
    Pads,
    Runners,
    Crossbars,
}

#[derive(serde::Serialize)]
pub(super) struct Enclosure {
    pub(super) nose_fraction: f32,
    footing: Footing,
    foot_width: f32,
    foot_spread: f32,
    pressed_sides: [bool; 2],
    shoulder: Vec2,
    return_m: f32,
    relief_m: f32,
    pub(super) deck: Option<Deck>,
}

impl Enclosure {
    pub(super) fn sample(o: &IndoorObject, fascia: &mut f32) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CaseFold"));
        let compact = o.size.y < o.size.x * 0.67;
        let deep = r.random_bool(if compact { 0.29 } else { 0.55 });
        if deep {
            *fascia = (o.size.z * r.random_range(0.08..0.16)).min(0.049);
        }
        let edge = o.size.min_element();
        let relief = (edge * r.random_range(0.023..0.087)).min(0.013);
        let pressed_sides = match r.random_range(0..10) {
            0 => [false, false],
            1 | 2 => [true, false],
            3 | 4 => [false, true],
            _ => [true, true],
        };
        Self {
            nose_fraction: if deep {
                r.random_range(0.032..0.082)
            } else {
                0.
            },
            footing: match r.random_range(0..10) {
                0..=4 => Footing::Pads,
                5..=7 => Footing::Runners,
                _ => Footing::Crossbars,
            },
            foot_width: r.random_range(0.074..0.172),
            foot_spread: r.random_range(0.28..0.35),
            pressed_sides,
            shoulder: Vec2::new(r.random_range(0.055..0.17), r.random_range(0.06..0.21)),
            return_m: relief * r.random_range(0.55..1.6),
            relief_m: relief,
            deck: Deck::sample(o, compact),
        }
    }

    pub(super) fn pressed(&self, side: i8) -> bool {
        self.pressed_sides[usize::from(side > 0)]
    }

    pub(super) fn press(&self, g: &mut Geometry, x: f32, area: Rect) -> (Plane, Rect) {
        let plane = Plane::Side(x);
        // Leave the rear terminal block and its full depth clear of the return.
        let margin = (area.size() * self.shoulder).max(Vec2::new(0.012, 0.002));
        let cut = Rect::from_corners(area.min + margin, area.max - margin);
        let inset = Plane::Side(x - x.signum() * self.relief_m);
        (inset, fold(g, plane, inset, area, cut, self.return_m))
    }

    pub(super) fn top_opening(&self, area: Rect, f: &Fascia) -> Rect {
        // The top and sides can both have insets. Leave a spine over the
        // deepest possible side return, plus clearance for both I/O banks.
        let clearance = Vec2::new(self.relief_m + f.intake_recess_m + 0.002, 0.013);
        Rect::from_corners(area.min + clearance, area.max - clearance)
    }

    pub(super) fn feet(&self, g: &mut Geometry, s: Vec3, p: &CaseProgram, f: &Fascia) {
        // Feet stay on the flat underside even with a deep front moulding.
        let span = Vec2::new(
            s.x - 2. * f.corner_m,
            s.z - f.rear_bevel_m - p.fascia_depth_m,
        );
        let z = (f.rear_bevel_m - p.fascia_depth_m) * 0.5;
        let w = (span.min_element() * self.foot_width).clamp(0.009, 0.032);
        let mut pad = |x: f32, along: f32, width: f32, depth: f32| {
            g.cuboid(
                Vec3::new(width, p.feet_m, depth),
                0.,
                Transform::from_xyz(x, p.feet_m * 0.5, z + along),
            );
        };
        for sign in [-1., 1.] {
            let delta = span * (self.foot_spread * sign);
            match self.footing {
                Footing::Pads => {
                    for end in [-1., 1.] {
                        pad(delta.x, delta.y * end, w, w);
                    }
                }
                Footing::Runners => pad(delta.x, 0., w, span.y * 0.85),
                Footing::Crossbars => pad(0., delta.y, span.x * 0.86, w),
            }
        }
    }
}

fn fold(g: &mut Geometry, plane: Plane, inset: Plane, area: Rect, cut: Rect, width: f32) -> Rect {
    let inner = cut.inflate(-width.min(cut.size().min_element() * 0.18));
    plane.sheet(g, area, &[cut]);
    let outer = corners(cut).map(|p| plane.point(p, 0.));
    let rim = corners(inner).map(|p| inset.point(p, 0.));
    for i in 0..4 {
        let j = (i + 1) % 4;
        g.metric_quad([outer[i], outer[j], rim[j], rim[i]], plane.normal());
    }
    inner
}

#[derive(serde::Serialize)]
pub(super) struct Deck {
    pub(super) perforated: bool,
    fraction: Vec2,
    offset: Vec2,
    drop_m: f32,
}

impl Deck {
    fn sample(o: &IndoorObject, compact: bool) -> Option<Self> {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CaseDeck"));
        if !r.random_bool(if compact { 0.78 } else { 0.54 }) {
            return None;
        }
        Some(Self {
            perforated: r.random_bool(0.70),
            fraction: Vec2::new(r.random_range(0.41..0.99), r.random_range(0.24..0.92)),
            offset: Vec2::new(r.random_range(0.08..0.92), r.random_range(0.03..0.97)),
            drop_m: (o.size.min_element() * r.random_range(0.025..0.095)).min(0.009),
        })
    }

    pub(super) fn press(
        &self,
        g: &mut Geometry,
        y: f32,
        area: Rect,
        available: Rect,
    ) -> (Plane, Rect) {
        let span = available.size() * self.fraction;
        let origin = available.min + (available.size() - span) * self.offset;
        let cut = Rect::from_corners(origin, origin + span);
        let inset = Plane::Top(y - self.drop_m);
        let inner = fold(g, Plane::Top(y), inset, area, cut, self.drop_m * 0.84);
        (inset, inner)
    }
}
