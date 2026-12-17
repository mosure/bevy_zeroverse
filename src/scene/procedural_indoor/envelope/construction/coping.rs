//! Finish a terrace guard inside its measured wall section. The coping,
//! battens and masonry own disjoint faces, including through the reveals.
use super::*;
use crate::scene::procedural_indoor::{layout::stream, materials::exterior};
use rand::Rng;

pub(super) fn build(
    a: &mut Assembly,
    scene: &IndoorManifest,
    guard: &courtyard::frontage::OpenFrontage,
    wall: Surface,
    section: &wall_section::WallSection,
    holes: &[architecture::facade::WindowOpening],
) {
    let seed = scene.material_seed();
    let mut r = stream(seed, u64::from_le_bytes(*b"YardTrim"));
    let screen = match r.random_range(0..10) {
        0..=2 => Surface::Metal,
        3..=5 => Surface::WoodEdge,
        6..=7 => Surface::Terracotta,
        _ => Surface::Concrete,
    };
    let cap = match r.random_range(0..10) {
        0..=4 if guard.screen.is_some() => screen,
        0..=2 | 5 => Surface::Concrete,
        3 | 6 | 7 => Surface::Metal,
        _ => Surface::WoodEdge,
    };
    let top = guard.sill_m;
    let reveal = guard
        .screen
        .map_or_else(|| top - r.random_range(0.066..0.147), |s| s.top_m);
    let rail = guard.screen.map_or(reveal, |s| s.bottom_m);
    let cap_y = reveal + r.random_range(0.013..0.028);
    let mut body = Geometry::default();
    let mut slats = Geometry::default();
    let mut bed = Geometry::default();
    let mut crest = Geometry::default();
    // Terrace runs are level. The wall section supplies rectangles, with
    // jambs and soffits cut to the actual open spans. Partition the existing
    // polygons rather than skinning either side with a second flat mesh.
    section.build(holes, 0., |p, n, _| {
        let min = p.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
        let max = p.iter().map(|v| v.y).fold(f32::NEG_INFINITY, f32::max);
        if min == max {
            let dest = if min >= cap_y {
                &mut crest
            } else if min >= reveal {
                &mut bed
            } else {
                &mut body
            };
            wall_face(dest, p, n);
            return;
        }
        for (lo, hi, g) in [
            (0., rail, &mut body),
            (rail, reveal, &mut slats),
            (reveal, cap_y, &mut bed),
            (cap_y, top, &mut crest),
        ] {
            if max.min(hi) <= min.max(lo) {
                continue;
            }
            debug_assert_eq!(p.len(), 4);
            let mut strip = [Vec3::ZERO; 4];
            for (to, &v) in strip.iter_mut().zip(p) {
                *to = v.with_y(v.y.clamp(lo, hi));
            }
            wall_face(g, &strip, n);
        }
    });
    a.append_part(wall, "wall".into(), body);
    for (stock, geometry, slot) in [
        (screen, slats, 13),
        (Surface::Metal, bed, 17),
        (cap, crest, 13),
    ] {
        if !geometry.indices.is_empty() {
            a.append_part(stock, exterior::label(stock, "wall", seed ^ slot), geometry);
        }
    }
}
