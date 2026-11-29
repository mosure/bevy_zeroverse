//! Exterior walls share one aperture program for meshes, attachments and audits.
mod geometry;
mod joinery;
pub use joinery::WindowJoinery;
mod legacy;
mod pane;
pub(crate) use pane::visible_pane_area;
pub mod reveal;
mod sash;
pub use sash::{PaneInstallation, SashHinge, SashStock};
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
    pub fn sample(seed: u64, size: Vec3, column_width: f32) -> Self {
        Self::sample_for_wall(seed, size, column_width, reveal::wall_thickness(seed))
    }

    pub(crate) fn sample_for_wall(
        seed: u64,
        size: Vec3,
        column_width: f32,
        wall_thickness: f32,
    ) -> Self {
        let mut rng = stream(seed, 3090);
        let exposure_probability = rng.random_range(0.35..0.85);
        let mut sides: Vec<_> = FacadeSide::ALL
            .into_iter()
            .filter(|_| rng.random_bool(exposure_probability))
            .collect();
        if sides.is_empty() {
            sides.push(FacadeSide::ALL[rng.random_range(0..3)]);
        }
        let mut facades: Vec<Facade> = sides
            .into_iter()
            .map(|side| {
                let mut r = stream(seed, 3091 + side as u64);
                let span = side.span(size);
                let edge = column_width + r.random_range(0.04..0.24);
                let usable = span - 2. * edge;
                let count = (usable / r.random_range(1.1..5.8)).round().clamp(1., 8.) as usize;
                let gap = (usable / count as f32 * r.random_range(0.035..0.38)).clamp(0.08, 0.9);
                let weights: Vec<f32> = (0..count).map(|_| r.random_range(0.72..1.30)).collect();
                let scale = (usable - gap * (count - 1) as f32) / weights.iter().sum::<f32>();
                // Continuous skew gives both low sills/full-height glazing and high
                // punched/clerestory openings, without choosing one of a few sizes.
                let bottom = 0.018 + size.y * 0.60 * r.random_range(0.0_f32..1.0).powf(3.2);
                let top = (size.y - 0.035 - size.y * 0.22 * r.random_range(0.0_f32..1.0).powf(3.0))
                    .max(bottom + 0.50);
                let mut bands = vec![(bottom, top)];
                if top - bottom > 1.7 && r.random_bool(0.22) {
                    let spandrel = r.random_range(0.12..0.34);
                    let split = (bottom + (top - bottom) * r.random_range(0.54..0.72))
                        .clamp(bottom + 0.45 + spandrel * 0.5, top - 0.45 - spandrel * 0.5);
                    bands = vec![
                        (bottom, split - spandrel * 0.5),
                        (split + spandrel * 0.5, top),
                    ];
                }
                let frame_width = r.random_range(0.028..0.075);
                let mullion_pitch = r.random_range(0.65..2.6);
                let mut openings = Vec::new();
                let mut u = -span * 0.5 + edge;
                for weight in weights {
                    let width = weight * scale;
                    for &(bottom, top) in &bands {
                        openings.push(WindowOpening {
                            glazing: None,
                            min: Vec2::new(u, bottom),
                            max: Vec2::new(u + width, top),
                            columns: (width / mullion_pitch).ceil().clamp(1., 6.) as u32,
                            transom: if top - bottom > 1.25 && r.random_bool(0.52) {
                                r.random_range(0.27..0.78)
                            } else {
                                0.
                            },
                            operable: r.random_bool(0.35),
                            transoms: Vec::new(),
                        });
                    }
                    u += width + gap;
                }
                Facade {
                    joinery: None,
                    side,
                    openings,
                    frame: [Surface::Metal, Surface::WoodEdge, Surface::Plastic]
                        [r.random_range(0..3)],
                    frame_width,
                    frame_depth: r.random_range(0.065..0.12),
                    recess: r.random_range(0.04..0.12),
                    sill_projection: r.random_range(0.05..0.18),
                    treatment: None,
                    shade: [
                        Shade::None,
                        Shade::None,
                        Shade::None,
                        Shade::Venetian,
                        Shade::Roller,
                    ][r.random_range(0..5)],
                    shade_coverage: r.random_range(0.0..0.95),
                    shade_tilt: r.random_range(-1.0..0.8),
                }
            })
            .collect();
        for facade in &mut facades {
            let identity = seed.wrapping_add(facade.side as u64 * 13007);
            facade.joinery = Some(WindowJoinery::sample(identity));
            let (reveal, recess) = reveal::RevealProgram::sample(
                identity,
                wall_thickness,
                facade.frame_depth,
                facade.frame_width,
            );
            facade.recess = recess;
            facade.joinery.as_mut().unwrap().reveal = Some(reveal);
            let mut articulation = stream(identity, 3162);
            let relief = if articulation.random_bool(0.45) {
                articulation.random_range(0.04..0.38)
            } else {
                0.
            };
            let phase = articulation.random_range(-1.0..1.0_f32);
            let (shade, program) = treatments::ShadeProgram::sample(identity);
            if program.vertical.is_some() {
                facade.shade_tilt = treatments::VerticalStock::sample_tilt(identity);
            }
            facade.shade = shade;
            facade.treatment = Some(program);
            for (index, opening) in facade.openings.iter_mut().enumerate() {
                // An installation can share a datum, alternate punched lights,
                // or progress vertically along the wall. Only shrink apertures:
                // existing pier/spandrel thickness and roof clearances survive.
                let width = facade.side.span(size);
                let x = (opening.min.x + opening.max.x) / width;
                let available = ((opening.max.y - opening.min.y) - 0.6).max(0.);
                let shift = relief * available.min(1.4);
                opening.min.y += shift * (0.5 + 0.5 * (x * 2.5 + phase).sin());
                opening.max.y -= shift * (0.5 + 0.5 * (x * 1.7 - phase).sin());
                let clear_height = opening.max.y - opening.min.y - 2. * facade.frame_width;
                if clear_height > 1.2 && articulation.random_bool(0.32) {
                    let count = if clear_height > 2.1 && articulation.random_bool(0.4) {
                        3
                    } else {
                        2
                    };
                    opening.transom = 0.;
                    opening.transoms = (1..=count)
                        .map(|i| {
                            (i as f32 + articulation.random_range(-0.16..0.16)) / (count + 1) as f32
                        })
                        .collect();
                }
                opening.glazing = Some(super::super::materials::glazing::GlazingProgram::sample(
                    seed.wrapping_add(facade.side as u64 * 13007),
                    index,
                    opening.operable,
                ));
            }
        }
        Self {
            exposure_probability: exposure_probability as f32,
            facades,
        }
    }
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
            let Some(f) = &wall.facade else {
                return false;
            };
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
            min.z < 0.30
                && max.z > -0.24
                && f.openings.iter().any(|o| {
                    let (sill, horn) = sill_clearance(f, o);
                    min.x < o.max.x + margin + horn
                        && max.x > o.min.x - margin - horn
                        && min.y < o.max.y + margin
                        && max.y > o.min.y - margin - sill
                })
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
