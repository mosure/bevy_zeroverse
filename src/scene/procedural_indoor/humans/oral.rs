//! The pinned body supplies a continuous inner mouth and a separate tongue.
//! Fit the visible dental arches inside the individual lip opening and use
//! guarded cells in the existing lip material for the different tissues.
pub(super) mod contact;
mod dentition;
mod interior;

use super::{activity::binding::Binding, activity::facial, stream, HumanAssembly};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub(crate) const VERSION: u32 = 437;
pub(super) const TONGUE_QUADS: std::ops::Range<usize> = 13472..13696;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OralAppearance {
    /// Enamel lightness and warmth, sampled separately from exterior skin.
    pub enamel: f32,
    pub warmth: f32,
    pub gum_pigment: f32,
    /// Arch curvature and upper central incisor tip below the resting lip seam.
    pub arch_depth: f32,
    pub incisor_show_m: f32,
    /// Horizontal clearance between the upper and lower anterior crowns.
    pub overjet_m: f32,
}
impl OralAppearance {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"OralFit1"));
        Self {
            enamel: r.random_range(0.66..0.86),
            warmth: r.random(),
            gum_pigment: r.random(),
            arch_depth: r.random_range(0.84..1.12),
            incisor_show_m: r.random_range(0.0013..0.0038),
            // Keep room for the combined thickness of the incisal edges
            // while the relaxed jaw overlaps the upper teeth.
            overjet_m: r.random_range(0.0030..0.0040),
        }
    }
    pub(super) fn valid(self) -> bool {
        (0.66..=0.86).contains(&self.enamel)
            && (0.0..=1.).contains(&self.warmth)
            && (0.0..=1.).contains(&self.gum_pigment)
            && (0.84..=1.12).contains(&self.arch_depth)
            && (0.0013..=0.0038).contains(&self.incisor_show_m)
            && (0.0022..=0.0040).contains(&self.overjet_m)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tissue {
    Lining,
    Gum,
    Tongue,
    Enamel,
}
impl Tissue {
    // The exterior lip mesh occupies v=0.264..0.917. The four internal
    // swatches have gutters on every side even in the 32² roughness chart.
    pub(crate) fn uv(self, u: f32, v: f32) -> Vec2 {
        Vec2::new(
            self as u8 as f32 * 0.25 + 0.048 + 0.154 * u.clamp(0., 1.),
            0.036 + 0.105 * v.clamp(0., 1.),
        )
    }
    pub(crate) fn chart(uv: Vec2) -> Option<(Self, Vec2)> {
        if uv.y >= 0.1875 {
            return None;
        }
        let i = (4. * uv.x).floor().clamp(0., 3.) as usize;
        let t = [Self::Lining, Self::Gum, Self::Tongue, Self::Enamel][i];
        let coords = ((uv - t.uv(0., 0.)) / Vec2::new(0.154, 0.105)).clamp(Vec2::ZERO, Vec2::ONE);
        Some((t, coords))
    }
}

/// Anny's inner midline lip edges and left/right commissures are present
/// across every phenotype. Rest positions already include fitted facial form.
pub(super) struct Mouth {
    origin: Vec3,
    scale: f32,
    appearance: OralAppearance,
}
impl Mouth {
    pub(super) fn fit(vertices: &[Vec3], appearance: OralAppearance) -> Self {
        let width = (vertices[379].x - vertices[7123].x).abs();
        Self {
            origin: (vertices[520] + vertices[540]) * 0.5,
            scale: (width / 0.0576).clamp(0.80, 1.23),
            appearance,
        }
    }
    fn depth(&self, p: Vec3) -> f32 {
        (p.z - self.origin.z) / self.scale
    }
    pub(super) fn tissue_uv(&self, tissue: Tissue, p: Vec3) -> Vec2 {
        let across = 0.5 + (p.x - self.origin.x) / (0.0576 * self.scale);
        tissue.uv(across, self.depth(p) / 0.066)
    }
    pub(super) fn tongue_binding(&self, p: Vec3) -> Binding {
        // Root stays with the mandible; the mobile blade/tip tapers into it.
        let t = ((0.049 - self.depth(p)) / 0.032).clamp(0., 1.);
        Binding::blend([
            (Binding::rigid(facial::MANDIBLE), 1. - t),
            (Binding::rigid(facial::TONGUE_BLADE), t),
        ])
    }
}

#[cfg(test)]
mod tests;
