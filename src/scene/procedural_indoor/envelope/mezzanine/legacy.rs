//! Original construction for archived mezzanines and tread caps.
use super::super::construction::panel;
use super::*;
use crate::scene::procedural_indoor::{materials::Surface, objects::Assembly};

pub(super) fn build(a: &mut Assembly, m: &Mezzanine) {
    let lo = Vec3::new(m.deck.min.x, m.deck.height - m.thickness, m.deck.min.y);
    let hi = Vec3::new(m.deck.max.x, m.deck.height, m.deck.max.y);
    a.box_part(Surface::Wood, "floor", (lo + hi) * 0.5, hi - lo, 0.);
    for x in [m.deck.min.x + 0.12, m.deck.max.x - 0.12] {
        for z in [m.deck.min.y + 0.12, m.deck.max.y - 0.12] {
            a.box_part(
                Surface::Metal,
                "other_structure",
                Vec3::new(x, (m.deck.height - m.thickness) * 0.5, z),
                Vec3::new(0.13, m.deck.height - m.thickness, 0.13),
                0.004,
            );
        }
    }
    for (lo, hi) in m.stair_boxes() {
        a.box_part(Surface::Wood, "floor", (lo + hi) * 0.5, hi - lo, 0.);
    }
    for (p, q) in m.rails() {
        let up = Vec3::Y * m.rail_height;
        let normal = (q - p).cross(Vec3::Y).normalize() * 0.01;
        panel(
            a.part(Surface::GlassInterior, "other_structure"),
            &[
                p + Vec3::Y * 0.08,
                q + Vec3::Y * 0.08,
                q + up - Vec3::Y * 0.05,
                p + up - Vec3::Y * 0.05,
            ],
            normal,
        );
        a.part(Surface::Chrome, "other_structure")
            .rod(p + up, q + up, 0.024);
        let count = (p.distance(q) / 1.0).ceil().max(1.) as usize;
        for i in 0..=count {
            let c = p.lerp(q, i as f32 / count as f32);
            a.part(Surface::Metal, "other_structure")
                .rod(c, c + up, 0.018);
        }
    }
}

pub(super) fn tread(
    a: &mut Assembly,
    m: &Mezzanine,
    c: &Construction,
    i: usize,
    lo: Vec3,
    hi: Vec3,
) {
    use super::geometry::box_bounds;
    let bottom = hi.y - c.tread_thickness;
    if c.stair_structure == StairStructure::Solid {
        box_bounds(a, c.frame_surface, "floor", lo, hi.with_y(bottom));
    }
    // Inlaid nosing is split out of the cap, not a coplanar overlay. Its
    // upper surface agrees exactly with the recorded support elevation.
    let axis = if m.stair_axis == 0 { 0 } else { 2 };
    let mut cap_lo = lo.with_y(bottom);
    let mut cap_hi = hi;
    let mut nose_lo = cap_lo;
    let mut nose_hi = cap_hi;
    if m.ascending_positive() {
        nose_hi[axis] = nose_lo[axis] + c.nosing_depth;
        cap_lo[axis] = nose_hi[axis];
    } else {
        nose_lo[axis] = nose_hi[axis] - c.nosing_depth;
        cap_hi[axis] = nose_lo[axis];
    }
    box_bounds(a, c.tread_surface, "floor", cap_lo, cap_hi);
    if c.nosing_depth > 0. {
        box_bounds(
            a,
            c.tread_surface,
            "floor",
            nose_lo,
            nose_hi.with_y(hi.y - 0.004),
        );
        box_bounds(
            a,
            Surface::Rubber,
            "floor",
            nose_lo.with_y(hi.y - 0.004),
            nose_hi,
        );
    }
    if c.stair_structure == StairStructure::ClosedStringer {
        let previous = m.deck.height * i as f32 / m.steps as f32;
        let mut p = lo.with_y(previous);
        let mut q = hi.with_y(bottom);
        if m.ascending_positive() {
            q[axis] = p[axis] + 0.025;
        } else {
            p[axis] = q[axis] - 0.025;
        }
        box_bounds(a, c.tread_surface, "floor", p, q);
    }
}
