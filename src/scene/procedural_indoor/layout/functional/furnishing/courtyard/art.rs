//! Public art clear of circulation, beds, trees, and the colonnade. Choose a
//! full-size work or a related pair before committing the seating plan.
use super::*;
use crate::scene::procedural_indoor::objects::public::sculpture;
#[cfg(test)]
mod tests;

pub(super) fn install(
    s: &mut IndoorManifest,
    roof: &CourtyardRoof,
    structure: &PlacementStructure,
) {
    if s.generator_version < OPEN_EDGE_VERSION {
        return;
    }
    let mut r = stream(s.seed, u64::from_le_bytes(*b"PlazaArt"));
    if !r.random_bool(0.20) {
        return;
    }
    let pair = r.random_bool(0.29);
    let lot = r.random();
    let side = (roof.max - roof.min).min_element();
    let height_limit = (side * 0.48 + 0.52).min(2.82);
    if height_limit <= 1.27 {
        return;
    }
    let height = r.random_range(1.27..height_limit);
    let mut first: Option<(Vec2, f32)> = None;
    for _ in 0..=usize::from(pair) {
        let h = if first.is_none() {
            height
        } else {
            height * r.random_range(0.61..0.93)
        };
        // Fit a proportional plinth inside the fabrication limits. Oversize
        // and undersize proposals must not pile up at one fixed dimension.
        let width = r.random_range((h * 0.44).max(0.79)..(h * 1.15).min(2.12));
        let depth = r.random_range((width * 0.54).max(0.68)..(width * 1.01).min(1.88));
        let size = Vec3::new(width, h, depth);
        let radius = size.xz().length() * 0.5;
        let inset = Vec2::splat(radius + 0.18);
        let extent = roof.max - roof.min - 2. * inset;
        if extent.min_element() <= 0. {
            break;
        }
        let mut placed = None;
        for _ in 0..14 {
            let at = if let Some((center, reach)) = first {
                let dir = Vec2::from_angle(r.random_range(-PI..PI));
                center + dir * (reach + radius + r.random_range(0.38..1.14))
            } else {
                roof.min + inset + extent * Vec2::new(r.random(), r.random())
            };
            if !at.cmpge(roof.min + inset).all() || !at.cmple(roof.max - inset).all() {
                continue;
            }
            let proposal = FloorProposal {
                kind: ObjectKind::Sculpture,
                position: at.extend(0.).xzy(),
                size,
                yaw: r.random_range(-PI..PI),
            };
            placed = s.public_fit_at_offsets(0, proposal, &mut r, structure, &[Vec2::ZERO], |o| {
                o.variant = sculpture::OUTDOOR;
                o.finish_seed = Some(lot);
                true
            });
            if placed.is_some() {
                first = Some((at, radius));
                break;
            }
        }
        if placed.is_none() {
            break;
        }
    }
}
