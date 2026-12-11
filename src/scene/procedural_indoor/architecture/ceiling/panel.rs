//! Suspended absorbers and slats cut from a common product within a finish group.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudOutline {
    Rectangle,
    ClippedCorners,
    RoundedCorners,
    Oval,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BladeEdge {
    Straight,
    Raked,
    Faceted,
    Undulating,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PanelCut {
    Cloud {
        outline: CloudOutline,
        /// Corner cut or radius, as a fraction of the short dimension.
        corner_fraction: f32,
    },
    Blades {
        edge: BladeEdge,
        /// Offset from a uniform grid, in units of the fitted blade pitch.
        pair_offset: f32,
        /// Maximum end setback, in units of the full bay length.
        end_setback: f32,
        /// Deepest blade section, in units of the reserved bay height.
        depth_fraction: f32,
    },
}

impl CeilingModule {
    /// Construction used by the renderer, derived independently of placement.
    /// Older manifests use their original longitudinal loft.
    pub fn panel_cut(&self, scene: &IndoorManifest) -> Option<PanelCut> {
        let detail = self.detail.as_ref()?;
        if scene.generator_version < 445 || !matches!(detail.shape, CeilingShape::Panel { .. }) {
            return None;
        }
        let tag = match self.system {
            CeilingSystem::AcousticCloud => *b"CloudCut",
            CeilingSystem::TimberSlats => *b"SlatCuts",
            CeilingSystem::Baffles => *b"FeltCuts",
            _ => return None,
        };
        let mut r = stream(
            scene.seed,
            u64::from_le_bytes(tag) ^ u64::from(detail.finish),
        );
        if self.system == CeilingSystem::AcousticCloud {
            let outline = match r.random_range(0..100) {
                0..34 => CloudOutline::Rectangle,
                34..55 => CloudOutline::ClippedCorners,
                55..80 => CloudOutline::RoundedCorners,
                _ => CloudOutline::Oval,
            };
            return Some(PanelCut::Cloud {
                outline,
                corner_fraction: match outline {
                    CloudOutline::Rectangle | CloudOutline::Oval => 0.,
                    CloudOutline::ClippedCorners => r.random_range(0.075..0.24),
                    CloudOutline::RoundedCorners => r.random_range(0.10..0.43),
                },
            });
        }
        let timber = self.system == CeilingSystem::TimberSlats;
        let draw = r.random_range(0..100);
        let edge = match (timber, draw) {
            (true, 0..65) | (false, 0..30) => BladeEdge::Straight,
            (true, 65..84) | (false, 30..51) => BladeEdge::Raked,
            (true, 84..96) | (false, 51..74) => BladeEdge::Faceted,
            _ => BladeEdge::Undulating,
        };
        Some(PanelCut::Blades {
            edge,
            pair_offset: if r.random_bool(0.40) {
                r.random_range(0.055..0.21)
            } else {
                0.
            },
            end_setback: if r.random_bool(0.55) {
                r.random_range(0.027..0.13)
            } else {
                0.
            },
            depth_fraction: if timber {
                r.random_range(0.22..0.54)
            } else {
                r.random_range(0.40..0.70)
            },
        })
    }
}
