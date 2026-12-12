//! One architectural description for construction, support, camera clearance,
//! visibility and exports. It is a bounded procedural building grammar, not CAD.
mod ceilings;
pub mod columns;
pub mod construction;
pub mod courtyard;
pub mod guardrail;
pub mod lining;
pub mod mezzanine;
mod outline;
pub mod polygon;
mod queries;
mod sampling;
pub mod steps;
pub use mezzanine::Mezzanine;
#[cfg(test)]
mod tests;
use super::{architecture::facade::Facade, layout::IndoorManifest};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
#[cfg(test)]
pub(crate) use tests::ray_triangle;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloorPatch {
    pub min: Vec2,
    pub max: Vec2,
    pub height: f32,
}
impl FloorPatch {
    pub fn contains(&self, p: Vec2) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }
    pub fn overlaps(&self, lo: Vec2, hi: Vec2) -> bool {
        lo.cmplt(self.max - Vec2::splat(1e-5)).all() && hi.cmpgt(self.min + Vec2::splat(1e-5)).all()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pillar {
    pub center: Vec2,
    pub radius: f32,
    pub sides: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ColumnProfile>,
}

/// Cross-section and taper fit within the pillar's conservative collision radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnProfile {
    pub aspect: f32,
    pub roundness: f32,
    pub taper: f32,
    pub rotation: f32,
    pub collar_height: f32,
    /// Stock and joints of the installed column casing. Absent in archived rooms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construction: Option<columns::ColumnConstruction>,
}
impl ColumnProfile {
    pub fn sample(seed: u64, index: usize) -> Self {
        Self::for_layout(seed, index, super::layout::IndoorLayout::Mixed)
    }

    fn for_layout(seed: u64, index: usize, layout: super::layout::IndoorLayout) -> Self {
        use rand::Rng;
        let mut rng = super::layout::stream(seed, 6120 + index as u64);
        Self {
            aspect: rng.random_range(0.62..1.0),
            roundness: rng.random_range(2.0..8.0),
            taper: rng.random_range(0.84..1.0),
            rotation: rng.random_range(0.0..std::f32::consts::PI),
            collar_height: rng.random_range(0.045..0.15),
            construction: Some(columns::ColumnConstruction::sample(seed, layout)),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        if !(0.6..=1.0).contains(&self.aspect)
            || !(2.0..=8.0).contains(&self.roundness)
            || !(0.8..=1.0).contains(&self.taper)
            || !self.rotation.is_finite()
            || !(0.04..=0.16).contains(&self.collar_height)
            || self.construction.is_some_and(|c| !c.valid())
        {
            return Err("invalid structural column profile".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeWall {
    pub edge: usize,
    pub facade: Option<Facade>,
    /// Unglazed garden openings above a continuous parapet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_frontage: Option<courtyard::frontage::OpenFrontage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lining: Option<lining::WallLining>,
}

impl EnvelopeWall {
    pub(crate) fn aperture_bounds(&self) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        self.facade
            .iter()
            .flat_map(|f| f.openings.iter().map(|o| (o.min, o.max)))
            .chain(self.open_frontage.iter().flat_map(|f| f.bounds()))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeProgram {
    /// Metric roof opening and covered walks of an open-air courtyard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub courtyard: Option<courtyard::CourtyardRoof>,
    /// Exterior structural wall section; old manifests retain 18 cm shells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_thickness_m: Option<f32>,
    /// Flat underside of lowered ceiling regions, in metres. The outer roof
    /// remains planar; these are solid, closed soffits rather than decals.
    #[serde(default)]
    pub soffits: Vec<FloorPatch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_guard: Option<guardrail::GuardProgram>,
    /// Simple CCW polygon in X/Z; the +Z edge connects to the neighboring room.
    pub footprint: Vec<Vec2>,
    /// Signed total height change across the room in X and Z; stored in metres.
    pub ceiling_drop: Vec2,
    /// Installed edge profiles of room steps. Absent on archived floors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_installation: Option<steps::StepInstallation>,
    /// Disjoint flat support surfaces, including each tread of level changes.
    pub floor_patches: Vec<FloorPatch>,
    pub pillars: Vec<Pillar>,
    pub mezzanine: Option<Mezzanine>,
    pub walls: Vec<EnvelopeWall>,
}

impl EnvelopeProgram {
    pub(crate) fn open_frontage(&self, edge: usize) -> Option<&courtyard::frontage::OpenFrontage> {
        self.courtyard.as_ref()?;
        self.walls
            .iter()
            .find(|w| w.edge == edge)?
            .open_frontage
            .as_ref()
    }

    pub fn wall_thickness(&self) -> f32 {
        self.wall_thickness_m.unwrap_or(0.18)
    }

    pub fn floor_height(&self, p: Vec2) -> f32 {
        self.floor_patches
            .iter()
            .find(|f| f.contains(p))
            .map_or(0., |f| f.height)
    }
    pub fn minimum_floor(&self) -> f32 {
        self.floor_patches
            .iter()
            .fold(0.0_f32, |a, p| a.min(p.height))
    }
    pub fn ceiling_height(&self, size: Vec3, p: Vec2) -> f32 {
        self.soffits
            .iter()
            .filter(|patch| patch.contains(p))
            .fold(self.roof_height(size, p), |height, patch| {
                height.min(patch.height)
            })
    }
    /// Lowest ceiling over a closed footprint. A soffit can cross the interior
    /// without containing any corner (or the centre), so point samples alone
    /// cannot establish furniture clearance. The sloping roof is monotone on
    /// each axis; its minimum is attained at a corner.
    pub(crate) fn minimum_ceiling_height(&self, size: Vec3, lo: Vec2, hi: Vec2) -> f32 {
        let roof = self.minimum_roof_height(size, lo, hi);
        self.soffits
            .iter()
            .filter(|patch| lo.cmple(patch.max).all() && hi.cmpge(patch.min).all())
            .fold(roof, |height, patch| height.min(patch.height))
    }
    fn minimum_roof_height(&self, size: Vec3, lo: Vec2, hi: Vec2) -> f32 {
        [lo, hi, Vec2::new(lo.x, hi.y), Vec2::new(hi.x, lo.y)]
            .into_iter()
            .map(|p| self.roof_height(size, p))
            .fold(f32::INFINITY, f32::min)
    }
    pub fn roof_height(&self, size: Vec3, p: Vec2) -> f32 {
        let uv = (p / size.xz() + Vec2::splat(0.5)).clamp(Vec2::ZERO, Vec2::ONE);
        size.y
            - (0..2)
                .map(|i| {
                    self.ceiling_drop[i].abs()
                        * if self.ceiling_drop[i] > 0. {
                            uv[i]
                        } else {
                            1. - uv[i]
                        }
                })
                .sum::<f32>()
    }
    pub fn support_height(&self, p: Vec3) -> f32 {
        self.mezzanine
            .as_ref()
            .filter(|m| m.deck.contains(p.xz()) && p.y >= m.deck.height - 0.01)
            .map_or_else(|| self.floor_height(p.xz()), |m| m.deck.height)
    }
    pub fn wall_transform(&self, edge: usize) -> Transform {
        let a = self.footprint[edge];
        let b = self.footprint[(edge + 1) % self.footprint.len()];
        polygon::wall_frame(a, b)
    }
    pub fn shared_edge(&self, edge: usize, size: Vec3) -> bool {
        self.footprint[edge].y > size.z * 0.5 - 0.001
            && self.footprint[(edge + 1) % self.footprint.len()].y > size.z * 0.5 - 0.001
    }
    pub fn support_clear(&self, lo: Vec3, hi: Vec3) -> bool {
        if self.mezzanine.as_ref().is_some_and(|m| {
            (lo.y - m.deck.height).abs() < 0.002
                && lo.xz().cmpge(m.deck.min + Vec2::splat(0.08)).all()
                && hi.xz().cmple(m.deck.max - Vec2::splat(0.08)).all()
        }) {
            return true;
        }
        let h = self.floor_height((lo + hi).xz() * 0.5);
        if (lo.y - h).abs() > 0.002 {
            return false;
        }
        if h.abs() > 0.001
            && !self.floor_patches.iter().any(|p| {
                (p.height - h).abs() < 0.001
                    && lo.xz().cmpge(p.min).all()
                    && hi.xz().cmple(p.max).all()
            })
        {
            return false;
        }
        self.floor_patches
            .iter()
            .all(|p| !p.overlaps(lo.xz(), hi.xz()) || (p.height - h).abs() < 0.001)
    }
}

impl IndoorManifest {
    pub fn floor_height(&self, p: Vec2) -> f32 {
        self.rug_supports
            .iter()
            .filter(|r| r.contains(p))
            .map(|r| r.top)
            .fold(
                self.envelope.as_ref().map_or(0., |e| e.floor_height(p)),
                f32::max,
            )
    }
    pub fn ceiling_height(&self, p: Vec2) -> f32 {
        self.envelope
            .as_ref()
            .map_or(self.room_size.y, |e| e.ceiling_height(self.room_size, p))
    }
    pub(crate) fn minimum_ceiling_height(&self, lo: Vec2, hi: Vec2) -> f32 {
        self.envelope.as_ref().map_or(self.room_size.y, |e| {
            e.minimum_ceiling_height(self.room_size, lo, hi)
        })
    }
    pub fn floor_support_clear(&self, lo: Vec3, hi: Vec3) -> bool {
        let base = |lo: Vec3| {
            self.envelope
                .as_ref()
                .map_or(lo.y.abs() < 0.002, |e| e.support_clear(lo, hi))
        };
        (base(lo)
            && !self
                .rug_supports
                .iter()
                .any(|r| r.crosses_support_plane(lo, hi)))
            || self.rug_supports.iter().any(|r| {
                (lo.y - r.top).abs() < 0.001 && r.supports(lo, hi) && base(lo.with_y(r.bottom))
            })
    }
}
