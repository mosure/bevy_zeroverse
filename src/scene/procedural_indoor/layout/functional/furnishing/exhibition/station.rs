//! Choose what actually has to be shown before fitting the aisle.
//! A sculpture collection can use the floor for plinths and the walls for
//! pictures. A print show can use two-sided panels and a small guide.
use super::*;

pub(in super::super) fn anchors(
    scene: &IndoorManifest,
    zone: usize,
    activity: IndoorLayout,
) -> Vec<ObjectKind> {
    use ObjectKind::{ExhibitPlinth, ExhibitionPanel, InformationStand};
    let gallery = activity == IndoorLayout::Gallery;
    if scene.generator_version < 498 {
        return if gallery {
            vec![ExhibitionPanel, ExhibitPlinth]
        } else {
            vec![ExhibitPlinth, InformationStand]
        };
    }
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"ArtStns ") ^ zone as u64);
    let mut pair = if gallery && r.random_bool(0.52) {
        vec![ExhibitionPanel, ExhibitPlinth]
    } else if gallery && r.random_bool(0.48) {
        vec![ExhibitionPanel, InformationStand]
    } else {
        // Product shows keep their product mount, even if the other stands
        // turn out to carry mostly graphics.
        vec![ExhibitPlinth, InformationStand]
    };
    if r.random_bool(0.5) {
        pair.reverse();
    }
    pair
}

/// New stations lean toward the collection established by the required
/// pieces. Keep crossover in both directions and allow an aisle to turn.
pub(super) struct Stations {
    pub(super) panel_share: f64,
    pub(super) case_share: f64,
    pub(super) requested: usize,
    pub(super) face_aisle: f64,
}

impl Stations {
    pub(super) fn sample(scene: &IndoorManifest, p: &ProgramAssembly, r: &mut ChaCha8Rng) -> Self {
        let gallery = p.activity == IndoorLayout::Gallery;
        if scene.generator_version < 498 {
            // Retain both old draws, even on product floors.
            let panel = r.random_range(0.20..0.65);
            return Self {
                panel_share: if gallery { panel } else { 0. },
                case_share: r.random_range(0.12..0.48),
                requested: if gallery { 2 } else { 1 },
                face_aisle: 0.,
            };
        }
        let prints = p.required.contains(&ObjectKind::ExhibitionPanel);
        let plinths = p.required.contains(&ObjectKind::ExhibitPlinth);
        let panel_share = match (prints, plinths) {
            (true, true) => r.random_range(0.15..0.72),
            (true, false) => r.random_range(0.49..0.91),
            (false, _) if gallery => r.random_range(0.01..0.34),
            _ => r.random_range(0.01..0.26),
        };
        Self {
            panel_share,
            case_share: r.random_range(0.10..0.53),
            requested: usize::from(prints) + usize::from(plinths),
            face_aisle: r.random_range(0.12..0.92),
        }
    }

    pub(super) fn heading(&self, side: f32, across: usize, group: f32, r: &mut ChaCha8Rng) -> f32 {
        let offset = side * group + r.random_range(-0.24..0.24);
        if self.face_aisle == 0. || !r.random_bool(self.face_aisle) {
            // Transverse panels make a succession of bays along the route.
            offset + if across == 1 { FRAC_PI_2 } else { 0. }
        } else {
            // Longitudinal or oblique stands face into the aisle. Choose the
            // heading before fitting the rotated width, depth and apron.
            let inward = if across == 0 {
                -side * FRAC_PI_2
            } else if side < 0. {
                0.
            } else {
                PI
            };
            inward + offset + r.random_range(-0.36..0.36)
        }
    }
}

#[cfg(test)]
mod tests;
