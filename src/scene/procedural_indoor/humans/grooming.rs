//! Rest-space construction of short facial hair on the fitted face.
use super::{stream, Deserialize, Rng, Serialize};
use bevy::prelude::Vec2;

/// Both coordinates refer to the same cut edge in the wearer's rest mesh.
/// Stubble runs from lip to chin. Skin wraps around the head at eye level.
#[derive(Clone, Copy)]
pub(crate) struct CutEdge {
    pub stubble: [Vec2; 2],
    pub skin: [Vec2; 2],
}
pub(crate) type BeardLine = std::sync::Arc<[CutEdge]>;

/// Small UV guides can outlive the assemblies when mesh packing and
/// pigment generation run concurrently. No skinning data is retained.
#[derive(Default)]
pub(crate) struct GroomLines {
    pub clippers: super::hair::ClipperLines,
    pub beards: std::collections::BTreeMap<usize, BeardLine>,
}
impl GroomLines {
    pub fn record(&mut self, id: usize, binding: &super::hair::GroomBinding) {
        if let Some(line) = &binding.clipper_line {
            self.clippers.insert(id, line.clone());
        }
        if let Some(line) = &binding.beard_line {
            self.beards.insert(id, line.clone());
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacialHairStyle {
    Stubble,
    Boxed,
    Goatee,
    Moustache,
    Chinstrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacialGroom {
    pub style: FacialHairStyle,
    /// Half-width of the moustache relative to the fitted mouth.
    pub mouth_span: f32,
    /// Upper edge of the sideburn relative to the top of the mouth, in head-space metres.
    pub cheek_rise: f32,
    pub trim_width: f32,
    /// Fraction of additional grey blended into the person's hair pigment.
    pub silver: f32,
    /// Variation in trim taper and pigment coverage. Earlier cuts have a square end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feather: Option<f32>,
}
impl FacialGroom {
    pub fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, 0x4245415244435554);
        let style = match rng.random_range(0..100) {
            0..37 => FacialHairStyle::Stubble,
            37..62 => FacialHairStyle::Boxed,
            62..78 => FacialHairStyle::Goatee,
            78..92 => FacialHairStyle::Moustache,
            _ => FacialHairStyle::Chinstrap,
        };
        Self {
            style,
            mouth_span: rng.random_range(0.86..1.22),
            cheek_rise: rng.random_range(0.032..0.062),
            trim_width: rng.random_range(0.006..0.018),
            silver: rng.random::<f32>().powi(3) * 0.44,
            feather: Some(rng.random_range(0.15..0.95)),
        }
    }
    const CHART_SIZE: f32 = 0.164;
    pub(crate) fn uv(point: Vec2) -> Vec2 {
        Vec2::splat(0.5) + Vec2::new(point.x, -point.y) / Self::CHART_SIZE
    }
    pub(crate) fn chart_point(uv: Vec2) -> Vec2 {
        (uv - Vec2::splat(0.5)) * Vec2::new(Self::CHART_SIZE, -Self::CHART_SIZE)
    }
    /// Signed distance proxy in a chart anchored to the individual's mouth and
    /// chin. Both the mesh boundary and the optical pigment use this exact cut.
    pub(crate) fn field(self, point: Vec2) -> f32 {
        let x = point.x.abs();
        let y = point.y;
        let width = 0.025 * self.mouth_span;
        let side = ((x - 0.0215) / 0.043).clamp(0., 1.);
        let cheek = side * side * (3. - 2. * side);
        let wing = (x / width).min(1.).powi(2);
        let moustache = if let Some(feather) = self.feather {
            // Two softly tapered wings, with less density at the philtrum.
            let groove = (1. - (x / 0.006).min(1.).powi(2)).powi(2);
            let half = (0.0035 + self.trim_width * 0.18) * (1. - groove * feather * 0.58);
            let center = 0.0008 - wing * (0.005 + self.trim_width * 0.32);
            ((x / width).powi(2) + ((y - center) / half).powi(2) - 1.) * (0.5 * half)
        } else {
            (x - width)
                .max(y - (0.0045 + self.trim_width * 0.14 - wing * 0.008))
                .max(-0.004 - wing * 0.010 - y)
        };
        let jaw = -0.05 + 0.042 * (x / 0.067).min(1.13).powi(2);
        let jaw_patch = (x - width * (0.65 + self.trim_width * 18.)).max(y + 0.014 + 0.004 * wing);
        let field = match self.style {
            FacialHairStyle::Stubble | FacialHairStyle::Boxed => {
                let line = if self.style == FacialHairStyle::Boxed {
                    -0.015
                } else {
                    0.003
                };
                moustache.min(y - (line + self.cheek_rise * cheek))
            }
            FacialHairStyle::Goatee => moustache.min(jaw_patch),
            FacialHairStyle::Moustache => moustache,
            FacialHairStyle::Chinstrap => y - (jaw + self.trim_width + 0.011 * cheek),
        };
        let nose = (0.02325 - x).min(y - 0.007);
        field.max(nose).max(jaw - 0.013 - y).max(x - 0.073)
    }
    pub(super) fn valid(self) -> bool {
        (0.75..=1.35).contains(&self.mouth_span)
            && (0.025..=0.07).contains(&self.cheek_rise)
            && (0.004..=0.022).contains(&self.trim_width)
            && (0.0..=1.0).contains(&self.silver)
            && self.feather.is_none_or(|v| (0.0..=1.0).contains(&v))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{appearance::FaceProgram, garments::GarmentProgram};
    use super::*;
    use std::collections::BTreeMap;
    #[test]
    fn independent_groom_and_pocket_streams_cover_present_and_archived_actors() {
        let mut styles = BTreeMap::new();
        let mut cuts = BTreeMap::new();
        let mut joint = 0;
        let mut paired = 0;
        for seed in 0..2048 {
            let face = FaceProgram::sample(seed);
            let garment = GarmentProgram::sample(seed);
            assert_eq!(face.groom.is_some(), face.stubble > 0.);
            assert_eq!(garment.pocket_cut.is_some(), garment.pocket);
            if let Some(g) = face.groom {
                assert!(g.valid());
                assert_eq!(g, FacialGroom::sample(seed));
                *styles.entry(format!("{:?}", g.style)).or_insert(0) += 1;
                joint += usize::from(garment.pocket);
            }
            if let Some(p) = garment.pocket_cut {
                assert!(p.valid());
                *cuts.entry(format!("{:?}", p.shape)).or_insert(0) += 1;
                paired += usize::from(p.paired);
            }
        }
        assert_eq!((styles.len(), cuts.len()), (5, 4));
        assert!(styles.values().all(|&n| n > 18));
        assert!(cuts.values().all(|&n| n > 80));
        assert!((135..265).contains(&joint));
        assert!((180..385).contains(&paired));
        let archived: FaceProgram = serde_json::from_str(r#"{"stubble":0.8}"#).unwrap();
        let old_shirt: GarmentProgram = serde_json::from_str(r#"{"pocket":true}"#).unwrap();
        assert!(archived.groom.is_none() && old_shirt.pocket_cut.is_none());
        assert!(!serde_json::to_value(archived)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("groom"));
        println!("2048 people: facial hair {styles:?}; pocket cuts {cuts:?}; both {joint}; paired-cut requests {paired}");
    }
}
