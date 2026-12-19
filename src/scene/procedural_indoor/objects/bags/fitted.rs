//! Luggage cut on a common grid. The front panel replaces part of the shell,
//! including on the inside of the zipper. There is no backing face to z-fight.
use super::*;
use crate::scene::procedural_indoor::{geometry::housing_outline, materials::garment_stock};
use BagStyle::*;

mod ends;
pub(crate) use ends::{EndCut, END_VERSION};
mod shell;
#[cfg(test)]
mod tests;
use shell::Shell;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) enum Panel {
    Slip,
    Gusset,
    Flap,
    Split,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Cut {
    pub panel: Panel,
    pub half_m: Vec2,
    side_limit_m: f32,
    pub height_m: f32,
    pub rise_m: f32,
    pub trim: Surface,
    pub dye: usize,
    pub binding: usize,
    shoulder: f32,
    top_width: f32,
    top_depth: f32,
    foot: f32,
    center: usize,
    span: usize,
    depth_m: f32,
    bow_m: f32,
    rigid: bool,
    side_grip: bool,
    seam_curve: f32,
    tab: usize,
}

impl Cut {
    pub(crate) fn sample(o: &IndoorObject, p: &BagProgram) -> Self {
        let s = o.size;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CarryCut"));
        let mut tint = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"CarryDye"),
        );
        let dye = garment_stock::sample_slot(&mut tint);
        let binding = if tint.random_bool(0.56) {
            garment_stock::contrasting_slot(dye, &mut tint)
        } else {
            dye
        };
        let trim = if tint.random_bool(0.56) {
            p.finish
        } else if p.finish == Surface::Leather {
            Surface::FabricAlt
        } else {
            Surface::Leather
        };
        let rigid = p.style == Briefcase && p.roundness > 7.;
        // Fit to the admitted volume. Compress a tall duffel or narrow a very
        // wide day pack without moving any object, seat or support.
        let w = s.x * r.random_range(0.425..0.484);
        let nominal = s.y * p.body_height;
        // The reservation must contain the outside edge of the webbing.
        // Lower a tall pack's crown first to preserve a usable finger gap.
        let ceiling = s.y - 0.5 * p.strap_width - 0.0015;
        let rise = s.y * p.handle_drop * if p.style == Backpack { 2. } else { 1. };
        let (width, height_m, shoulder, top_width, top_depth, foot) = match p.style {
            Backpack => (
                w.min(nominal * r.random_range(0.34..0.50)),
                nominal.min(ceiling - rise),
                r.random_range(0.585..0.79),
                r.random_range(0.34..0.81),
                r.random_range(0.31..0.78),
                r.random_range(0.73..0.95),
            ),
            Briefcase => (
                w,
                nominal.min(w * r.random_range(1.26..1.77)),
                r.random_range(0.71..0.84),
                r.random_range(0.80..0.96),
                r.random_range(0.67..0.94),
                r.random_range(0.87..0.98),
            ),
            Tote => (
                w,
                nominal,
                r.random_range(0.63..0.81),
                1.,
                r.random_range(0.38..0.68),
                p.taper,
            ),
            Satchel => (
                w,
                nominal.min(w * r.random_range(1.12..1.75)),
                r.random_range(0.62..0.73),
                p.taper,
                r.random_range(0.48..0.83),
                r.random_range(0.80..0.96),
            ),
            Duffel => (
                w,
                nominal.min(w * r.random_range(0.95..1.39)),
                r.random_range(0.55..0.66),
                r.random_range(0.62..0.87),
                r.random_range(0.19..0.45),
                r.random_range(0.76..0.96),
            ),
        };
        let depth = s.z
            * p.fullness
            * match p.style {
                Backpack => 0.355,
                Briefcase => 0.314,
                Duffel => 0.415,
                _ => 0.385,
            };
        let panel = match p.style {
            Satchel => Panel::Flap,
            Briefcase if rigid || !p.flap => Panel::Slip,
            Backpack if p.flap => {
                if r.random_bool(0.5) {
                    Panel::Split
                } else {
                    Panel::Flap
                }
            }
            _ if p.seam => Panel::Gusset,
            _ => Panel::Slip,
        };
        let span = match panel {
            Panel::Split | Panel::Flap => 5,
            _ => {
                if p.pocket_width < 0.52 {
                    3
                } else {
                    4
                }
            }
        };
        Self {
            height_m,
            half_m: Vec2::new(width, depth),
            side_limit_m: s.x * 0.5 - 0.001,
            shoulder,
            top_width,
            top_depth,
            foot,
            rigid,
            side_grip: p.style == Satchel && p.handle_span > 0.36,
            seam_curve: r.random_range(0.08..0.48),
            trim,
            dye,
            binding,
            panel,
            center: if span == 5 { 8 } else { r.random_range(7..=9) },
            span,
            depth_m: (s.z * p.pocket_depth).min(s.z * 0.464 - depth)
                * match panel {
                    Panel::Slip => 0.24,
                    Panel::Flap => 0.62,
                    _ => 1.,
                },
            rise_m: rise.min(ceiling - height_m),
            bow_m: s.z * r.random_range(0.065..0.126),
            tab: r.random_range(0..2),
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, p: &BagProgram, version: u32) {
        let label = o.kind.class_name();
        let body = format!("{label}#finish{}", self.dye);
        let binding = format!("{label}#finish{}", self.binding);
        let shell = Shell::new(self, p, &EndCut::sample(o, p, version));
        shell.body(a.part(p.finish, &body));
        let g = a.part(self.trim, &binding);
        shell.insert(g);
        self.carry(g, &shell, p);
        shell.closure(a.part(Surface::Metal, label), p);
    }
}

impl Cut {
    fn grip(&self, shell: &Shell, p: &BagProgram, face: i32) -> ([Vec3; 11], f32) {
        let h = self.height_m;
        let w = self.half_m.x;
        let top = self.top_width * w;
        let anchor = if self.side_grip {
            shell.points[6][0]
        } else if face == 0 {
            Vec3::new((w * p.handle_span).min(top * 0.74), h - 0.002, 0.)
        } else {
            let i = if p.handle_span > 0.39 { 3 } else { 2 };
            shell.points[6][if face > 0 { 8 - i } else { 24 + i }]
        };
        let y = h + self.rise_m;
        let span = anchor.x;
        // Rounded corners with long straight legs instead of an ellipse whose
        // inner edge folds over on a shallow handle. Grip width is limited by
        // the radius of both bends and the free gap above the crown.
        let radius = (y - anchor.y).min(span) * if self.rigid { 0.49 } else { 0.86 };
        let width = p
            .strap_width
            .min(1.05 * radius)
            .min(0.72 * self.rise_m)
            .min((self.side_limit_m - span) * 2.);
        let path = std::array::from_fn(|i| {
            let side = if i < 6 { 1. } else { -1. };
            let k = i.min(10 - i);
            if k == 0 {
                return anchor * Vec3::new(side, 1., 1.);
            }
            if k == 5 {
                return Vec3::new(0., y, anchor.z);
            }
            let t = FRAC_PI_2 * (k - 1) as f32 / 3.;
            Vec3::new(
                side * (span - radius * (1. - t.cos())),
                y - radius * (1. - t.sin()),
                anchor.z,
            )
        });
        (path, width)
    }

    fn carry(&self, g: &mut Geometry, shell: &Shell, p: &BagProgram) {
        let paired = matches!(p.style, Tote | Duffel);
        let faces: &[i32] = if paired { &[-1, 1] } else { &[0] };
        for &face in faces {
            let (path, width) = self.grip(shell, p, face);
            details::strap(
                g,
                &path,
                width,
                if self.rigid { 0.007 } else { 0.004 },
                Vec3::Z,
                true,
            );
        }
        if p.style == Backpack {
            for i in [21, 27] {
                let path: [Vec3; 6] = std::array::from_fn(|j| {
                    let pt = shell.points[j + 1][i];
                    let bend = [0., 0.58, 1., 0.91, 0.54, 0.][j];
                    pt - Vec3::new(pt.x * 0.16 * bend, 0., self.bow_m * bend)
                });
                details::strap(
                    g,
                    &path,
                    (p.strap_width * 1.36).min(self.half_m.x * 0.32),
                    0.005,
                    Vec3::Z,
                    true,
                );
            }
        }
    }
}
