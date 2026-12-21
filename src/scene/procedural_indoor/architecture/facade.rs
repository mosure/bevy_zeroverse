//! Exterior walls share one aperture program for meshes, attachments and audits.
mod abutments;
mod geometry;
mod joinery;
pub use joinery::WindowJoinery;
mod legacy;
mod pane;
pub(crate) use pane::visible_pane_area;
pub mod reveal;
mod sampling;
pub(crate) use sampling::WindowFrontage;
mod sash;
mod section;
pub use sash::{PaneInstallation, SashHinge, SashStock};
pub(super) const FITTED_SECTIONS: u32 = 529;
mod sill;
pub(crate) use sill::{overlaps_sill, sill_limit};
#[cfg(test)]
mod tests;
pub mod treatments;

use super::super::{
    layout::{stream, IndoorManifest},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub(super) use geometry::shell;
pub(crate) use geometry::{backdrop, glazing_at_version, solid_cells};
pub use geometry::{clipped_wall_box, glazing_at, solid_rectangles};

/// The +Z wall adjoins the furnished neighboring room and remains internal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FacadeSide {
    Left,
    Right,
    Rear,
}
impl FacadeSide {
    pub const ALL: [Self; 3] = [Self::Left, Self::Right, Self::Rear];
    pub fn span(self, size: Vec3) -> f32 {
        if self == Self::Rear {
            size.x
        } else {
            size.z
        }
    }
    pub fn yaw(self) -> f32 {
        match self {
            Self::Left => std::f32::consts::FRAC_PI_2,
            Self::Right => -std::f32::consts::FRAC_PI_2,
            Self::Rear => 0.,
        }
    }
    /// Local X follows the wall, Y is up, and +Z points into the primary room.
    pub fn transform(self, size: Vec3) -> Transform {
        Transform::from_translation(match self {
            Self::Left => Vec3::new(-size.x * 0.5, 0., 0.),
            Self::Right => Vec3::new(size.x * 0.5, 0., 0.),
            Self::Rear => Vec3::new(0., 0., -size.z * 0.5),
        })
        .with_rotation(Quat::from_rotation_y(self.yaw()))
    }
    pub fn local(self, size: Vec3, point: Vec3) -> Vec3 {
        let tf = self.transform(size);
        tf.rotation.inverse() * (point - tf.translation)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowOpening {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glazing: Option<super::super::materials::glazing::GlazingProgram>,
    /// Rough opening in wall-local horizontal/up coordinates, metres.
    pub min: Vec2,
    pub max: Vec2,
    pub columns: u32,
    /// Internal crossbar height relative to this opening (0 means none).
    pub transom: f32,
    /// Additional crossbars, normalized to the clear frame height.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transoms: Vec<f32>,
    /// Whether this bay can receive operating sashes. Resolve the actual
    /// leaves and their hardware with `Facade::pane_installations`.
    pub operable: bool,
}
impl WindowOpening {
    pub fn area(&self) -> f32 {
        (self.max - self.min).element_product()
    }
    pub fn full_height(&self, height: f32) -> bool {
        self.min.y <= 0.16 && height - self.max.y <= 0.18
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shade {
    None,
    Venetian,
    Roller,
    Vertical,
    Roman,
    Pleated,
    Curtain,
    PanelTrack,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Facade {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joinery: Option<WindowJoinery>,
    pub side: FacadeSide,
    pub openings: Vec<WindowOpening>,
    pub frame: Surface,
    pub frame_width: f32,
    pub frame_depth: f32,
    pub recess: f32,
    pub sill_projection: f32,
    /// Optional installation parameters; absent values replay the original blind geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub treatment: Option<treatments::ShadeProgram>,
    pub shade: Shade,
    pub shade_coverage: f32,
    pub shade_tilt: f32,
}

impl Facade {
    /// Convert each horizontal bay to one high daylight opening. Replace stacked
    /// bands before moving the sill so formerly separate apertures cannot intersect.
    pub(crate) fn fit_clerestory(&mut self, sill: f32, wall_height: f32) {
        let head = wall_height - 0.075;
        if head - sill < 0.40 {
            self.openings.clear();
            return;
        }
        self.openings
            .dedup_by(|a, b| a.min.x == b.min.x && a.max.x == b.max.x);
        for o in &mut self.openings {
            let source_sill = o.min.y / wall_height;
            o.min.y = sill + (head - sill - 0.40).min(0.26) * source_sill.clamp(0., 1.);
            o.max.y = o.max.y.clamp(o.min.y + 0.38, head);
            o.transom = 0.;
            o.transoms.clear();
        }
    }

    pub fn wall_thickness_m(&self) -> f32 {
        self.joinery
            .as_ref()
            .and_then(|j| j.reveal.as_ref())
            .map_or(0.18, |r| r.wall_thickness_m)
    }

    /// Keep the complete sash sweep clear of installed tracks and fabric.
    pub fn allows_open_sash(&self) -> bool {
        self.shade == Shade::None
            || (self.treatment.is_none()
                && matches!(self.shade, Shade::Venetian | Shade::Roller)
                && self.shade_coverage < 0.02)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExteriorProgram {
    pub exposure_probability: f32,
    pub facades: Vec<Facade>,
}
impl ExteriorProgram {
    pub fn facade(&self, side: FacadeSide) -> Option<&Facade> {
        self.facades.iter().find(|f| f.side == side)
    }
    pub fn validate(&self, size: Vec3) -> Result<(), String> {
        if self.facades.is_empty()
            || self.facades.len() > 3
            || !(0.0..=1.0).contains(&self.exposure_probability)
        {
            return Err("invalid exterior exposure".into());
        }
        let mut sides = std::collections::BTreeSet::new();
        for facade in &self.facades {
            if !sides.insert(facade.side) {
                return Err("duplicate exterior wall".into());
            }
            facade.validate_span(facade.side.span(size), size.y)?;
        }
        Ok(())
    }
}

impl Facade {
    /// Check one installation against the wall it actually occupies.
    pub(crate) fn validate_span(&self, span: f32, height: f32) -> Result<(), String> {
        let tilt_limit = if self.shade == Shade::Vertical
            && self
                .treatment
                .as_ref()
                .is_some_and(|p| p.vertical.is_some())
        {
            treatments::VerticalStock::MAX_TILT
        } else {
            1.2
        };
        if self.openings.is_empty()
            || self.openings.len() > 16
            || !matches!(
                self.frame,
                Surface::Metal | Surface::WoodEdge | Surface::Plastic
            )
            || !(0.02..=0.08).contains(&self.frame_width)
            || !(0.04..=0.14).contains(&self.frame_depth)
            || !(0.03..=0.70).contains(&self.recess)
            || !(0.0..=0.20).contains(&self.sill_projection)
            || !(0.0..=1.0).contains(&self.shade_coverage)
            || !(-tilt_limit..=tilt_limit).contains(&self.shade_tilt)
        {
            return Err("invalid exterior frame".into());
        }
        if self.shade == Shade::PanelTrack
            && self.treatment.as_ref().and_then(|p| p.track).is_none()
        {
            return Err("sliding screen is missing its track dimensions".into());
        }
        if let Some(program) = &self.treatment {
            program.validate()?;
        }
        if let Some(joinery) = &self.joinery {
            joinery.validate()?;
            if let Some(reveal) = &joinery.reveal {
                reveal.validate(self.frame_depth, self.recess)?;
                if reveal
                    .surround
                    .as_ref()
                    .is_some_and(|s| s.height_m > self.frame_width)
                {
                    return Err("window surround covers the clear pane rectangle".into());
                }
            }
        }
        for (i, o) in self.openings.iter().enumerate() {
            if let Some(glazing) = &o.glazing {
                glazing.validate()?;
            }
            let mut levels = vec![0.];
            levels.extend(o.rows());
            levels.push(1.);
            if levels.len() > 5
                || levels
                    .windows(2)
                    .any(|w| !w[1].is_finite() || w[1] - w[0] < 0.12)
            {
                return Err("invalid window transom subdivision".into());
            }
            if !o.min.is_finite()
                || !o.max.is_finite()
                || (o.max - o.min).min_element() < 0.35
                || o.min.x < -span * 0.5 + 0.01
                || o.max.x > span * 0.5 - 0.01
                || o.min.y < 0.01
                || o.max.y > height - 0.01
                || !(1..=6).contains(&o.columns)
                || (o.max.x - o.min.x - 2. * self.frame_width) / (o.columns as f32) < 0.10
                || !(o.transom == 0. || (0.20..=0.85).contains(&o.transom))
                || self
                    .pane_rectangles(o)
                    .iter()
                    .any(|(a, b)| (*b - *a).min_element() < 0.04)
            {
                return Err("invalid exterior opening dimensions".into());
            }
            for other in &self.openings[i + 1..] {
                if o.min.cmplt(other.max + Vec2::splat(0.005)).all()
                    && o.max.cmpgt(other.min - Vec2::splat(0.005)).all()
                {
                    return Err("exterior apertures overlap".into());
                }
            }
        }
        Ok(())
    }
}

/// Attachments require solid backing, not just a clear furniture footprint.
pub fn overlaps_opening(scene: &IndoorManifest, lo: Vec3, hi: Vec3, margin: f32) -> bool {
    if let Some(envelope) = &scene.envelope {
        return envelope.walls.iter().any(|wall| {
            if wall.open_frontage.is_none() && wall.facade.is_none() {
                return false;
            }
            let tf = envelope.wall_transform(wall.edge);
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for x in [lo.x, hi.x] {
                for y in [lo.y, hi.y] {
                    for z in [lo.z, hi.z] {
                        let p = tf.rotation.inverse() * (Vec3::new(x, y, z) - tf.translation);
                        min = min.min(p);
                        max = max.max(p);
                    }
                }
            }
            if min.z >= 0.30 || max.z <= -0.24 {
                return false;
            }
            let overlaps = |lo: Vec2, hi: Vec2, (sill, horn): (f32, f32)| {
                min.x < hi.x + margin + horn
                    && max.x > lo.x - margin - horn
                    && min.y < hi.y + margin
                    && max.y > lo.y - margin - sill
            };
            wall.facade.as_ref().is_some_and(|f| {
                f.openings
                    .iter()
                    .any(|o| overlaps(o.min, o.max, sill_clearance(f, o)))
            }) || wall
                .open_frontage
                .as_ref()
                .is_some_and(|f| f.bounds().any(|(lo, hi)| overlaps(lo, hi, (0., 0.))))
        });
    }
    let Some(exterior) = &scene.exterior else {
        return false;
    };
    exterior.facades.iter().any(|f| {
        let a = f.side.local(scene.room_size, lo);
        let b = f.side.local(scene.room_size, hi);
        let min = a.min(b);
        let max = a.max(b);
        min.z < 0.30
            && max.z > -0.24
            && f.openings.iter().any(|o| {
                let (sill, horn) = sill_clearance(f, o);
                min.x < o.max.x + margin + horn
                    && max.x > o.min.x - margin - horn
                    && min.y < o.max.y + margin
                    && max.y > o.min.y - margin - sill
            })
    })
}

fn sill_clearance(f: &Facade, o: &WindowOpening) -> (f32, f32) {
    if o.min.y > 0.25 && f.sill_projection > 0. {
        f.joinery.as_ref().map_or((0., 0.), |j| {
            (j.sill_thickness_m + 0.002, j.sill_extension_m)
        })
    } else {
        (0., 0.)
    }
}
