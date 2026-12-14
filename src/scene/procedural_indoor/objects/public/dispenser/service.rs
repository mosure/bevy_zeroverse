//! Physical clearance, controls and liquids for the working side of a dispenser.
use super::*;
use crate::scene::procedural_indoor::materials::package_print::drinks::{self, Beverage};
use rand::seq::SliceRandom;

pub(super) const GRILLE_TOP: f32 = 0.008;

/// Units share a print style, but even matching appliances can serve
/// different drinks. Refinishing a housing must not change the menu.
pub(super) fn menu(o: &IndoorObject, p: &DispenserProgram) -> [Beverage; 4] {
    use Beverage::*;
    let mut r = stream(o.seed, u64::from_le_bytes(*b"TapLabel"));
    let mut choices = match p.construction {
        0 | 1 if r.random_bool(0.5) => [Water, Orange, Apple, Berry],
        0 | 1 => [IcedTea, Lemon, Water, Orange],
        2 => [Coffee, Decaf, Tea, Coffee],
        _ if r.random_bool(0.65) => [Cola, Soda, Lime, IcedTea],
        _ => [Water, Lemon, Berry, Orange],
    };
    choices.shuffle(&mut r);
    choices
}

impl DispenserProgram {
    /// Nearby tanks share a service interval but customers do not take
    /// equal amounts of each drink. Keep headspace at the narrow shoulder.
    pub(crate) fn fill_at(&self, o: &IndoorObject, tank: usize, version: u32) -> f32 {
        let level = self.fill.min(self.shoulder - 0.03);
        if self.tanks == 1 || version < VERSION {
            return level;
        }
        let mut r = stream(o.seed, u64::from_le_bytes(*b"TankFill") ^ tank as u64);
        level
            + r.random_range(-0.54..0.54)
                * ((level - 0.13).min(self.shoulder - 0.018 - level) + 0.012)
    }

    pub(super) fn fit(&mut self, size: Vec3) {
        // A short unit still has to take a cup. Leave the sampled height
        // alone wherever the original nozzle and grille already clear it.
        let deck = self.base_fraction * size.y + GRILLE_TOP;
        let cup = 0.095 + size.y * 0.028;
        if self.construction == 3 {
            let nozzle = self.tap_height * 0.3 + 0.0225;
            self.bay_top = self.bay_top.max((deck + cup) / size.y + nozzle);
            // Set the tip out from the back panel with space for a rim.
            self.front = 0.32 + (self.front - 0.24) * 0.56;
        } else {
            // Leave a little space behind the vessel and a true projecting
            // tap in front. Keep the range continuous on wide, shallow units.
            self.tank_radius -= 0.036;
            let outlet = (deck + cup) / size.y + 0.06;
            let mount = self.tap_height * 0.25;
            self.body_bottom = self
                .body_bottom
                .max((outlet - self.top_fraction * mount) / (1. - mount));
        }
        // The outside taps must land on the grate, even on three-tank bars.
        let span = if self.construction == 3 {
            self.body_width * self.tap_span * (1. - 1. / self.tap_count as f32)
        } else {
            1. - 1. / self.tanks as f32
        };
        self.tray_width = self.tray_width.max(span + 0.068 / size.x);
        self.tray_depth =
            0.252 + (self.tray_depth - 0.20) * if self.construction == 3 { 0.63 } else { 0.37 };
    }

    pub(super) fn spout(&self) -> f32 {
        if self.construction == 3 {
            self.front * 0.78
        } else {
            0.35
        }
    }

    pub(super) fn tray_center(&self) -> f32 {
        if self.construction == 3 {
            self.spout().min(0.32)
        } else {
            0.334
        }
    }
}

/// A printed push face and four sloping edges. Keep the backing open at
/// the housing so neither a floating button nor a second front plane is needed.
pub(super) fn selector(
    a: &mut Assembly,
    p: &DispenserProgram,
    center: Vec3,
    slot: Vec2,
    b: Beverage,
) {
    let width = (slot.x * 0.77).min(slot.y * 1.5).min(0.15);
    let height = slot.y.min(width * 0.86);
    let bevel = (height * 0.073).min(0.003);
    let half = Vec2::new(width, height) * 0.5;
    let corners = |extent: Vec2, offset: f32| {
        let c = center + Vec3::Z * offset;
        let (x, y) = (Vec3::X * extent.x, Vec3::Y * extent.y);
        [c - x - y, c + x - y, c + x + y, c - x + y]
    };
    let rear = corners(half, -0.001);
    let front = corners(half - bevel, 0.002 + bevel);
    let rim = a.part(p.trim, "appliance");
    for (i, n) in [Vec3::NEG_Y, Vec3::X, Vec3::Y, Vec3::NEG_X]
        .into_iter()
        .enumerate()
    {
        let j = (i + 1) % 4;
        rim.metric_quad([rear[i], rear[j], front[j], front[i]], n);
    }
    a.part(Surface::Plastic, drinks::LABEL)
        .vertex_quad(front, [Vec3::Z; 4], b.chart());
}

/// Follow the faceted vessel exactly. The same 24-sided cross section is
/// used for both the wall and the wrap, so the edges cannot cut into the tank.
pub(super) fn badge(
    a: &mut Assembly,
    b: Beverage,
    x: f32,
    z: f32,
    radius: f32,
    y: f32,
    height: f32,
) {
    let path = a.part(Surface::Plastic, drinks::LABEL);
    let half_segments = if radius < 0.068 { 3 } else { 2 };
    let angle = std::f32::consts::TAU / 24.;
    let h = height.min(2. * radius * (angle * half_segments as f32).sin() * 0.77);
    let [bl, br, tr, tl] = b.chart().map(Vec2::from);
    let arc = |i: i32| {
        let t = i as f32 / (2 * half_segments) as f32;
        let (s, c) = ((i - half_segments) as f32 * angle).sin_cos();
        let n = Vec3::new(s, 0., c);
        let at = Vec3::new(x, y, z) + n * (radius + 0.001);
        (
            at,
            n,
            [bl.lerp(br, t).to_array(), tl.lerp(tr, t).to_array()],
        )
    };
    let dy = Vec3::Y * (0.5 * h);
    let mut prev = arc(0);
    for i in 1..=2 * half_segments {
        let next = arc(i);
        path.vertex_quad(
            [prev.0 - dy, next.0 - dy, next.0 + dy, prev.0 + dy],
            [prev.1, next.1, next.1, prev.1],
            [prev.2[0], next.2[0], next.2[1], prev.2[1]],
        );
        prev = next;
    }
}
