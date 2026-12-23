//! Optional construction on top of the gallery. A lightweight awning over
//! the aperture and a glazed upper floor use the same roof for support.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::outdoors, envelope::polygon, layout::IndoorManifest,
};
mod louvers;
#[cfg(test)]
mod tests;

pub(crate) enum Overhead {
    Sail(sail::Sail),
    Wing(Wing),
    Louvers(louvers::Louvers),
}

impl Overhead {
    pub(crate) fn for_scene(scene: &IndoorManifest) -> Option<Self> {
        if scene.generator_version < OPEN_EDGE_VERSION || scene.layout != IndoorLayout::Courtyard {
            return None;
        }
        // An awning needs both roof edges free for its stays.
        sail::Sail::for_scene(scene)
            .map(Self::Sail)
            .or_else(|| Wing::sample(scene).map(Self::Wing))
            .or_else(|| louvers::Louvers::sample(scene).map(Self::Louvers))
    }

    pub(crate) fn build(&self, a: &mut Assembly) {
        match self {
            Self::Sail(s) => s.build(a),
            Self::Wing(w) => outdoors::gallery_wing(a, w),
            Self::Louvers(l) => l.build(a),
        }
    }

    pub(super) fn shadow_area(&self, slope: Vec2, lo: Vec2, hi: Vec2) -> f32 {
        match self {
            Self::Sail(s) => s.shadow_area(slope, lo, hi),
            Self::Wing(w) => w.shadow_area(slope, lo, hi),
            Self::Louvers(l) => l.shadow_area(slope, lo, hi),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wing {
    pub stitched: bool,
    /// Centre of the courtyard-facing wall at the top of the gallery slab.
    pub origin: Vec3,
    pub normal: Vec3,
    pub width: f32,
    pub depth: f32,
    pub pitch: f32,
    pub levels: usize,
    pub cap: f32,
    pub stock: u64,
}

impl Wing {
    fn sample(scene: &IndoorManifest) -> Option<Self> {
        let roof = scene.envelope.as_ref()?.courtyard?;
        let size = scene.room_size;
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"CourtTop"));
        if !r.random_bool(0.48) {
            return None;
        }
        // Only deep, column-supported galleries carry occupied floors.
        // Set the windows back from the fascia and keep the entire storey
        // on the slab, clear of tall trees growing through its opening.
        let (side, walk) = roof
            .walk_depths(size)
            .into_iter()
            .enumerate()
            .filter(|&(_, d)| d >= 2.85)
            .choose(&mut r)?;
        let normal = [Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z, Vec3::X][side];
        let axis = Vec3::Y.cross(normal);
        let span = axis.dot(size).abs();
        let depth = walk - r.random_range(0.085..(walk - 2.70).min(0.76));
        let width = span
            * if r.random_bool(0.53) {
                1.
            } else {
                r.random_range(0.64..0.94)
            };
        let shift = (span - width) * r.random_range(-0.5..0.5);
        let origin = Vec3::Y * (size.y + roof.slab_m)
            + normal * (depth - normal.dot(size).abs() * 0.5)
            + axis * shift;
        Some(Self {
            origin,
            normal,
            width,
            depth,
            pitch: r.random_range(2.84..3.63),
            levels: if r.random_bool(0.37) { 2 } else { 1 },
            cap: r.random_range(0.10..0.23),
            stock: r.random(),
            stitched: scene.generator_version >= outdoors::ELEVATION_VERSION,
        })
    }

    pub(crate) fn height(&self) -> f32 {
        self.pitch * self.levels as f32 + self.cap
    }

    fn footprint(&self) -> [Vec2; 4] {
        let center = self.origin - self.normal * (0.5 * self.depth);
        let half =
            0.5 * (self.normal.abs() * self.depth + Vec3::Y.cross(self.normal).abs() * self.width);
        corners((center - half).xz(), (center + half).xz())
    }

    /// Rays reaching the top of the slab are already outside the footprint.
    /// Project only the first-hit vertical faces. Their interiors cannot
    /// overlap for this convex wing, including at oblique solar bearings.
    fn shadow_area(&self, slope: Vec2, lo: Vec2, hi: Vec2) -> f32 {
        if hi.cmple(lo).any() {
            return 0.;
        }
        let foot = slope * (self.origin.y - 0.75);
        let head = foot + slope * self.height();
        polygon::edges(&self.footprint())
            .filter(|(a, b)| (*b - *a).perp().dot(slope) > 0.)
            .map(|(a, b)| polygon::clipped_area(&[a - foot, b - foot, b - head, a - head], lo, hi))
            .sum::<f64>() as f32
    }
}
