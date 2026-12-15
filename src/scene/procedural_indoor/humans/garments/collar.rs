//! Sewn shirt and polo collars fitted to the neckline of each garment.
use super::{super::HumanOutfit, GarmentCut};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollarStyle {
    Point,
    Spread,
    Camp,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShirtCollar {
    TurnDown {
        style: CollarStyle,
        fall_m: f32,
        tip_fraction: f32,
        roll_m: f32,
    },
    Band {
        height_m: f32,
    },
}

impl ShirtCollar {
    pub(super) fn sample(seed: u64, outfit: HumanOutfit) -> Option<Self> {
        let (band, point, spread) = match outfit {
            HumanOutfit::Shirt => (0.15, 0.52, 0.86),
            HumanOutfit::Polo => (0.08, 0.43, 0.75),
            _ => return None,
        };
        let mut r = super::super::stream(seed, u64::from_le_bytes(*b"NeckFold"));
        let draw: f32 = r.random();
        if draw < band {
            return Some(Self::Band {
                height_m: r.random_range(0.019..0.035),
            });
        }
        let (style, fall, tips) = if draw < point {
            (CollarStyle::Point, 0.035..0.067, 0.33..0.55)
        } else if draw < spread {
            (CollarStyle::Spread, 0.023..0.043, 0.66..0.91)
        } else {
            (CollarStyle::Camp, 0.031..0.056, 0.91..1.13)
        };
        Some(Self::TurnDown {
            style,
            fall_m: r.random_range(fall),
            tip_fraction: r.random_range(tips),
            roll_m: r.random_range(0.006..0.014),
        })
    }

    pub(crate) fn valid(self) -> bool {
        match self {
            Self::Band { height_m } => (0.017..=0.037).contains(&height_m),
            Self::TurnDown {
                fall_m,
                tip_fraction,
                roll_m,
                ..
            } => {
                (0.020..=0.070).contains(&fall_m)
                    && (0.30..=1.15).contains(&tip_fraction)
                    && (0.005..=0.015).contains(&roll_m)
            }
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Band { .. } => "band",
            Self::TurnDown {
                style: CollarStyle::Point,
                ..
            } => "point",
            Self::TurnDown {
                style: CollarStyle::Spread,
                ..
            } => "spread",
            Self::TurnDown {
                style: CollarStyle::Camp,
                ..
            } => "camp",
        }
    }

    /// Two shoulders share one pattern. Each wing follows the actual V opening
    /// from the placket to the lateral neck and folds down onto the shirt front.
    pub(super) fn wing(self, cut: &GarmentCut, side: f32) -> Option<([Vec2; 4], f32)> {
        let Self::TurnDown {
            style,
            fall_m,
            tip_fraction,
            roll_m,
        } = self
        else {
            return None;
        };
        let width = cut.program.neckline_width;
        let inner = cut.program.placket_width * 0.65;
        let outer = width * 0.79;
        let depth = cut.program.neckline_depth;
        let seam = |x| cut.neck - depth * (1. - x / width) - 0.002;
        let shoulder = match style {
            CollarStyle::Point => 0.91,
            CollarStyle::Spread => 1.06,
            CollarStyle::Camp => 1.24,
        };
        Some((
            [
                Vec2::new(side * inner, seam(inner)),
                Vec2::new(side * outer, seam(outer)),
                Vec2::new(side * width * shoulder, seam(outer) - 0.38 * fall_m),
                Vec2::new(side * width * tip_fraction, seam(inner) - fall_m),
            ],
            roll_m,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{fastenings, program::GarmentProgram, tests::test_cut};
    use super::*;
    use crate::scene::procedural_indoor::humans::finishes::LayerFinishes;
    use std::collections::BTreeMap;

    #[test]
    fn shirt_and_polo_cuts_replay_and_fasteners_land_on_cloth_across_the_sampled_range() {
        let mut cut = test_cut();
        for outfit in [HumanOutfit::Shirt, HumanOutfit::Polo] {
            let mut styles = BTreeMap::new();
            let mut clearance = f32::INFINITY;
            for seed in 0..2048 {
                cut.program = GarmentProgram::sample_for(seed, outfit);
                let collar = cut.program.collar.unwrap();
                assert_eq!(Some(collar), ShirtCollar::sample(seed, outfit));
                assert!(collar.valid());
                *styles.entry(collar.name()).or_insert(0) += 1;
                if let Some((right, _)) = collar.wing(&cut, 1.) {
                    let (left, _) = collar.wing(&cut, -1.).unwrap();
                    for i in 0..4 {
                        assert_eq!(left[i], right[i] * Vec2::new(-1., 1.));
                        let p = right[i].extend(cut.depth_center - 0.12);
                        assert!(cut.program.neckline(p, cut.neck, cut.depth_center) < -0.001);
                        let edge = right[(i + 1) % 4] - right[i];
                        let next = right[(i + 2) % 4] - right[(i + 1) % 4];
                        assert!(edge.perp_dot(next) < -1e-6, "folded/crossed {right:?}");
                    }
                }
                let finish = LayerFinishes::sample(seed);
                let (end, first) = fastenings::placket_top(&cut);
                let edge = cut.neck - cut.program.neckline_depth;
                assert!(end < edge && first < end);
                for (p, r) in fastenings::buttons(&cut, outfit, &finish) {
                    clearance = clearance.min(edge - p.y - r);
                    assert!(p.y + r < end && p.y - r > cut.waist);
                }
            }
            assert_eq!(styles.len(), 4);
            assert!(styles.values().all(|&n| n > 85));
            println!("{outfit:?}, 2048 patterns {styles:?}, minimum clearance from bare neckline to upper button rim {clearance:.4} m");
        }
        for outfit in [
            HumanOutfit::Knitwear,
            HumanOutfit::Blazer,
            HumanOutfit::Cardigan,
            HumanOutfit::Tee,
        ] {
            assert_eq!(ShirtCollar::sample(12, outfit), None);
        }
    }

    #[test]
    fn missing_collar_replays_the_original_placket_and_stand_height() {
        let mut cut = test_cut();
        cut.program = GarmentProgram::sample_for(93, HumanOutfit::Shirt);
        let mut json = serde_json::to_value(&cut.program).unwrap();
        json.as_object_mut().unwrap().remove("collar");
        cut.program = serde_json::from_value(json).unwrap();
        assert!(cut.program.collar.is_none());
        assert_eq!(
            fastenings::placket_top(&cut),
            (cut.neck - 0.040, cut.neck - 0.052)
        );
        let side = Vec3::new(
            cut.program.neckline_width,
            cut.neck,
            cut.depth_center - 0.12,
        );
        assert_eq!(cut.program.neckline(side, cut.neck, cut.depth_center), 0.);
        cut.program.collar = Some(ShirtCollar::Band { height_m: 0.03 });
        assert!((cut.program.neckline(side, cut.neck, cut.depth_center) + 0.0165).abs() < 1e-6);
    }
}
