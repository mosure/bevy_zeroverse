//! Partial-height privacy on glazed room dividers. One material and a
//! one-texel-wide profile serve every fitted pane in the installation.
use super::{filtered_map, glass::GlassRecipe, roughness_texel};
use crate::scene::procedural_indoor::{
    layout::{stream, IndoorManifest},
    materials::Surface,
    preparation::AssetStore,
    IndoorQuality,
};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

const INTRODUCED: u32 = 526;
const HEIGHT_M: f32 = 2.56;
const ROWS: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DividerPattern {
    Band,
    Fade,
    Lines { pitch_m: f32, duty: f32 },
    Twin { width_m: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DividerFilm {
    pub identity: u64,
    pub pattern: DividerPattern,
    /// Metric heights above the floor. A fade is fully frosted below the lower edge.
    pub band_m: Vec2,
    pub feather_m: f32,
    pub frost_roughness: f32,
}

impl DividerFilm {
    pub(crate) fn install(scene: &mut IndoorManifest) {
        let Some(program) = &scene.program else {
            return;
        };
        if scene.generator_version < INTRODUCED || program.partitions.is_empty() {
            return;
        }
        let Some(film) = Self::sample(scene.seed) else {
            return;
        };
        // A clerestory or a short, low window can miss the markings entirely.
        // Fit after junction trimming, and never allocate a map for a solid wall.
        let visible = program.partitions.iter().any(|w| {
            w.fitted_panes(scene)
                .iter()
                .any(|p| film.overlaps(p.min.y, p.max.y))
        });
        if !visible {
            return;
        }
        if let Some(glazing) = scene
            .program
            .as_mut()
            .and_then(|p| p.finishes.as_mut())
            .and_then(|f| f.interior_glazing.as_mut())
        {
            glazing.divider_film = Some(film);
        }
    }

    fn sample(seed: u64) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"LiteFilm"));
        if !r.random_bool(0.46) {
            return None;
        }
        // Markings may screen seated or standing occupants. Both heights
        // occur across room types, independent of any occupants or cameras.
        let eye = if r.random_bool(0.45) {
            r.random_range(1.02..1.29)
        } else {
            r.random_range(1.29..1.62)
        };
        let choice = r.random_range(0..100);
        let (pattern, span, feather_m) = match choice {
            0..36 => (
                DividerPattern::Band,
                r.random_range(0.18..1.05),
                r.random_range(0.006..0.045),
            ),
            36..57 => (
                DividerPattern::Fade,
                r.random_range(0.38..1.03),
                r.random_range(0.006..0.045),
            ),
            57..82 => (
                DividerPattern::Lines {
                    pitch_m: r.random_range(0.075..0.18),
                    duty: r.random_range(0.30..0.68),
                },
                r.random_range(0.54..1.14),
                r.random_range(0.003..0.010),
            ),
            _ => (
                DividerPattern::Twin {
                    width_m: r.random_range(0.026..0.072),
                },
                r.random_range(0.21..0.54),
                r.random_range(0.003..0.009),
            ),
        };
        Some(Self {
            identity: r.random(),
            pattern,
            band_m: Vec2::new(eye - 0.5 * span, eye + 0.5 * span),
            feather_m,
            frost_roughness: r.random_range(0.275..0.48),
        })
    }

    pub(crate) fn validate(self) -> Result<(), String> {
        let span = self.band_m.y - self.band_m.x;
        let valid_pattern = match self.pattern {
            DividerPattern::Lines { pitch_m, duty } => {
                (0.06..=0.20).contains(&pitch_m)
                    && (0.25..=0.75).contains(&duty)
                    && pitch_m * duty >= self.feather_m * 2.
            }
            DividerPattern::Twin { width_m } => {
                (0.02..=0.09).contains(&width_m)
                    && width_m * 2. < span
                    && width_m >= self.feather_m * 2.
            }
            _ => true,
        };
        if !valid_pattern
            || !self.band_m.is_finite()
            || self.band_m.x < 0.
            || self.band_m.y > HEIGHT_M - 0.02
            || span < 0.15
            || !(0.002..=0.055).contains(&self.feather_m)
            || !(0.2..=0.55).contains(&self.frost_roughness)
        {
            return Err("invalid divider film dimensions or finish".into());
        }
        Ok(())
    }

    pub(crate) fn name(self) -> &'static str {
        match self.pattern {
            DividerPattern::Band => "Band",
            DividerPattern::Fade => "Fade",
            DividerPattern::Lines { .. } => "Lines",
            DividerPattern::Twin { .. } => "Twin",
        }
    }

    pub(crate) fn label(self) -> String {
        format!("window#glazing{}", self.identity)
    }

    pub(crate) fn v(self, y: f32) -> f32 {
        y / HEIGHT_M
    }

    fn overlaps(self, low: f32, high: f32) -> bool {
        let (a, b) = (self.band_m.x, self.band_m.y);
        let spans = |from: f32, to: f32| high.min(to) - low.max(from) >= 0.012;
        match self.pattern {
            DividerPattern::Fade => spans(0., b),
            DividerPattern::Twin { width_m } => spans(a, a + width_m) || spans(b - width_m, b),
            DividerPattern::Lines { pitch_m, duty } => {
                let start = a + ((low - a).max(0.) / pitch_m).floor() * pitch_m;
                [start, start + pitch_m]
                    .into_iter()
                    .any(|y| spans(y, b.min(y + duty * pitch_m)))
            }
            DividerPattern::Band => spans(a, b),
        }
    }

    fn coverage(self, height: f32) -> f32 {
        let smooth = |value: f32| {
            let t = value.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let a = height - self.band_m.x;
        let b = self.band_m.y - height;
        let strip = |distance| smooth(distance / self.feather_m);
        let band = strip(a.min(b));
        match self.pattern {
            DividerPattern::Band => band,
            DividerPattern::Fade => smooth(b / (self.band_m.y - self.band_m.x)),
            DividerPattern::Twin { width_m } => band * strip(width_m - a.min(b)),
            DividerPattern::Lines { pitch_m, duty } => {
                let line = a.rem_euclid(pitch_m);
                band * strip(line.min(duty * pitch_m - line))
            }
        }
    }

    /// Full PBR filters the GGX roughness moment. Portable has no refraction,
    /// so represent the same film with filtered coverage in its blend pass.
    fn image(self, clear: f32, portable: bool) -> Image {
        let moments = (0..ROWS)
            .map(|i| {
                (0..4)
                    .map(|s| {
                        let y = (i as f32 + (s as f32 + 0.5) * 0.25) * HEIGHT_M / ROWS as f32;
                        let r = clear.lerp(self.frost_roughness, self.coverage(y));
                        if portable {
                            (0.06 + 0.65 * r).min(0.40)
                        } else {
                            r.powi(4)
                        }
                    })
                    .sum::<f32>()
                    * 0.25
            })
            .collect();
        filtered_map::<ROWS>(1, 1, moments, |m| {
            if portable {
                [255, 255, 255, (m * 255.).round() as u8]
            } else {
                [255, roughness_texel(m), 0, 255]
            }
        })
    }

    pub(super) fn material(
        self,
        seed: u64,
        quality: IndoorQuality,
        images: &mut impl AssetStore<Image>,
    ) -> StandardMaterial {
        let mut clear = GlassRecipe::sample(seed, Surface::GlassInterior);
        // Film is applied to clear stock. Keep the room's absorption and IOR.
        clear.roughness = clear.roughness.min(0.045);
        let mut m = StandardMaterial::default();
        clear.apply(&mut m, quality);
        let map = images.add(self.image(clear.roughness, !quality.specular_transmission()));
        if quality.specular_transmission() {
            m.perceptual_roughness = 1.;
            m.metallic_roughness_texture = Some(map);
        } else {
            m.base_color.set_alpha(1.);
            m.base_color_texture = Some(map);
        }
        m
    }
}

#[cfg(test)]
mod tests;
