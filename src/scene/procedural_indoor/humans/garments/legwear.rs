//! Lower garments are cut on the wearer's articulated thigh or shin. A negative
//! hem coordinate runs from the knee toward the hip, a positive one toward the ankle.
use super::GarmentProgram;
use crate::scene::procedural_indoor::humans::{stream, HumanOutfit, HumanPoseKind};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LegCut {
    Trousers,
    Cropped,
    WalkingShorts,
    TrainingShorts,
    Tights,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Legwear {
    pub cut: LegCut,
    /// Turned hem width, measured on the rest garment. Zero is a flat hem.
    pub turnup_m: f32,
    /// Width of the sewn band exposed below a fully tucked shirt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waistband_m: Option<f32>,
    /// Visible hosiery above the shoe; wholly covered hosiery is omitted.
    pub socks: Option<Socks>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Socks {
    /// Level above the ankle, in fractions of the fitted shin.
    pub shin_fraction: f32,
    pub dye: [f32; 3],
}

impl LegCut {
    pub(crate) fn knitted(self) -> bool {
        matches!(self, Self::TrainingShorts | Self::Tights)
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Trousers => "trousers",
            Self::Cropped => "cropped",
            Self::WalkingShorts => "walking_shorts",
            Self::TrainingShorts => "training_shorts",
            Self::Tights => "tights",
        }
    }
}

impl Legwear {
    pub(crate) fn valid(self) -> bool {
        (0.0..=0.045).contains(&self.turnup_m)
            && self
                .waistband_m
                .is_none_or(|w| (0.020..=0.068).contains(&w))
            && self.socks.is_none_or(|s| {
                (0.08..=0.64).contains(&s.shin_fraction)
                    && s.dye.into_iter().all(|v| (0.0..=1.0).contains(&v))
            })
    }
}

impl GarmentProgram {
    pub(in crate::scene::procedural_indoor::humans) fn fit_legwear(
        &mut self,
        seed: u64,
        outfit: HumanOutfit,
        pose: Option<HumanPoseKind>,
    ) {
        use HumanPoseKind::{CourtPractice, Cycling, StandingStretching, TreadmillWalking};
        use LegCut::*;
        let mut r = stream(seed, u64::from_le_bytes(*b"LegStyle"));
        let pick = r.random_range(0..100_u32);
        let cut = match pose {
            Some(Cycling) => match pick {
                0..57 => TrainingShorts,
                57..88 => Tights,
                _ => Cropped,
            },
            Some(TreadmillWalking) => match pick {
                0..49 => TrainingShorts,
                49..78 => Tights,
                78..91 => Cropped,
                _ => Trousers,
            },
            Some(StandingStretching) => match pick {
                0..54 => Tights,
                54..73 => TrainingShorts,
                73..89 => Cropped,
                _ => Trousers,
            },
            Some(CourtPractice) => match pick {
                0..71 => TrainingShorts,
                71..84 => Tights,
                84..90 => Cropped,
                _ => Trousers,
            },
            _ => {
                let (short, crop) = match outfit {
                    HumanOutfit::Blazer => (2, 13),
                    HumanOutfit::Shirt | HumanOutfit::Cardigan => (7, 16),
                    HumanOutfit::Knitwear => (11, 20),
                    HumanOutfit::Polo | HumanOutfit::Tee => (22, 19),
                };
                if pick < short {
                    WalkingShorts
                } else if pick < short + crop {
                    Cropped
                } else {
                    Trousers
                }
            }
        };
        let coverage = match cut {
            WalkingShorts => r.random_range(-0.45..-0.035),
            TrainingShorts if pose == Some(CourtPractice) => r.random_range(-0.40..0.04),
            TrainingShorts => r.random_range(-0.58..-0.15),
            Tights if r.random_bool(0.34) => r.random_range(0.36..0.72),
            Tights => r.random_range(0.81..0.98),
            Cropped => r.random_range(0.30..0.81),
            Trousers => r.random_range(0.82..0.99),
        };
        self.trouser_coverage = coverage;
        if cut == Tights || (cut == TrainingShorts && pose == Some(Cycling)) {
            self.trouser_ease = r.random_range(0.002..0.006);
            self.leg_straightness = r.random_range(0.04..0.22);
            self.hem_width = r.random_range(0.72..0.91);
        } else if matches!(cut, WalkingShorts | TrainingShorts) {
            self.trouser_ease = r.random_range(0.008..0.021);
            self.leg_straightness = r.random_range(0.32..0.82);
        }
        let turnup_m = match cut {
            WalkingShorts if r.random_bool(0.46) => r.random_range(0.018..0.039),
            Trousers | Cropped if r.random_bool(0.30) => r.random_range(0.016..0.041),
            _ => 0.,
        };
        let mut sock_rng = stream(seed, u64::from_le_bytes(*b"SockDyes"));
        let socks = (coverage < 0.82
            && sock_rng.random_bool(if pose.is_some() { 0.77 } else { 0.58 }))
        .then(|| Socks::sample(&mut sock_rng));
        // Cut a straight band only where the whole waist is exposed.
        // Following a loose shirt tail would bend a belt over the lap.
        let waistband_m = self
            .tuck
            .filter(|t| t.front_offset_m.is_none())
            .filter(|_| r.random_bool(0.87))
            .map(|_| {
                if cut.knitted() {
                    r.random_range(0.034..0.062)
                } else {
                    r.random_range(0.026..0.047)
                }
            });
        self.legwear = Some(Legwear {
            cut,
            turnup_m,
            waistband_m,
            socks,
        });
    }

    pub(in crate::scene::procedural_indoor::humans) fn leg_cuff(
        &self,
        hip: Vec3,
        knee: Vec3,
        ankle: Vec3,
    ) -> (Vec3, Vec3) {
        let t = self.trouser_coverage;
        if self.legwear.is_some() && t < 0. {
            (knee.lerp(hip, -t), (knee - hip).normalize())
        } else {
            (knee.lerp(ankle, t), (ankle - knee).normalize())
        }
    }
}

impl Socks {
    fn sample(r: &mut impl Rng) -> Self {
        let shin_fraction = if r.random_bool(0.52) {
            r.random_range(0.09..0.21)
        } else {
            r.random_range(0.22..0.59)
        };
        let dye = match r.random_range(0..100) {
            0..40 => Vec3::new(0.93, 0.92, 0.89) * r.random_range(0.72..0.99),
            40..79 => Vec3::new(0.21, 0.22, 0.24) * r.random_range(0.28..1.25),
            _ => {
                let dyes = [
                    Vec3::new(0.18, 0.30, 0.42),
                    Vec3::new(0.40, 0.20, 0.22),
                    Vec3::new(0.25, 0.33, 0.25),
                    Vec3::new(0.43, 0.31, 0.17),
                ];
                dyes[r.random_range(0..dyes.len())] * r.random_range(0.62..1.35)
            }
        };
        Self {
            shin_fraction,
            dye: dye.to_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_cuts_follow_activity_and_replay_without_changing_the_top() {
        use HumanPoseKind::{CourtPractice, Cycling, StandingStretching, TreadmillWalking};
        for (outfit, pose, short_range) in [
            (HumanOutfit::Blazer, None, 15..70),
            (HumanOutfit::Tee, None, 380..530),
            (HumanOutfit::Tee, Some(Cycling), 1070..1270),
            (HumanOutfit::Tee, Some(TreadmillWalking), 900..1120),
            (HumanOutfit::Tee, Some(StandingStretching), 300..480),
            (HumanOutfit::Tee, Some(CourtPractice), 1200..1485),
        ] {
            let mut counts = [0; 5];
            let mut hems = Vec::new();
            let (mut socks, mut turned, mut above) = (0, 0, 0);
            for seed in 0..2048 {
                let original = GarmentProgram::sample_for(seed, outfit);
                let mut p = original.clone();
                p.fit_legwear(seed, outfit, pose);
                let wear = p.legwear.unwrap();
                assert!(wear.valid());
                assert_eq!(p.collar, original.collar);
                assert_eq!(p.hem, original.hem);
                assert_eq!(p.upper_panels, original.upper_panels);
                if pose.is_none() {
                    assert_eq!(p, original);
                }
                if seed == 0 {
                    let json = serde_json::to_value(&p).unwrap();
                    assert_eq!(
                        serde_json::from_value::<GarmentProgram>(json.clone()).unwrap(),
                        p
                    );
                    let base = GarmentProgram::sewn_base(seed, outfit);
                    let mut old = serde_json::to_value(&base).unwrap();
                    old.as_object_mut().unwrap().remove("legwear");
                    let previous: GarmentProgram = serde_json::from_value(old).unwrap();
                    assert_eq!(previous, base);
                    assert!(previous.legwear.is_none() && previous.trouser_coverage > 0.);
                }
                counts[wear.cut as usize] += 1;
                above += usize::from(p.trouser_coverage < 0.);
                socks += usize::from(wear.socks.is_some());
                turned += usize::from(wear.turnup_m > 0.);
                hems.push(p.trouser_coverage);
            }
            hems.sort_by(f32::total_cmp);
            assert!(short_range.contains(&above), "{pose:?} {above}");
            assert!(socks > 80 && socks < 1600);
            println!("{outfit:?} {pose:?}, 2048 people, cuts [full, cropped, walking shorts, training shorts, tights] {counts:?}; {above} above knee, {socks} socks, {turned} turned hems, signed hem P05/50/95 {:.3}/{:.3}/{:.3}",hems[102],hems[1024],hems[1945]);
        }
        let mut p = GarmentProgram::sample_for(12, HumanOutfit::Polo);
        let w = p.legwear.as_mut().unwrap();
        w.turnup_m = f32::NAN;
        assert!(!w.valid());
        w.turnup_m = 0.03;
        w.socks = Some(Socks {
            shin_fraction: -0.1,
            dye: [0.4; 3],
        });
        assert!(!w.valid());
    }

    #[test]
    fn straight_waistbands_replay_only_on_exposed_waists() {
        let mut tucked = 0;
        let mut widths = Vec::new();
        for seed in 0..512 {
            let program = GarmentProgram::sample_for(seed, HumanOutfit::Shirt);
            let mut wear = program.legwear.unwrap();
            if program.tuck.is_none_or(|t| t.front_offset_m.is_some()) {
                assert!(wear.waistband_m.is_none());
                continue;
            }
            tucked += 1;
            if let Some(width) = wear.waistband_m.take() {
                widths.push(width);
                let old = serde_json::to_value(wear).unwrap();
                assert!(old.get("waistband_m").is_none());
                assert_eq!(serde_json::from_value::<Legwear>(old).unwrap(), wear);
                wear.waistband_m = Some(f32::NAN);
                assert!(!wear.valid());
            }
        }
        widths.sort_by(f32::total_cmp);
        assert!(widths.len() > 160 && widths.len() < tucked);
        assert!(widths[0] < 0.028 && *widths.last().unwrap() > 0.045);
    }

    #[test]
    fn a_short_hem_follows_the_fitted_thigh_and_a_long_hem_the_shin() {
        let hip = Vec3::new(-0.19, 0.96, 0.16);
        let knee = Vec3::new(-0.15, 0.52, -0.10);
        let ankle = Vec3::new(-0.11, 0.06, 0.13);
        let mut p = GarmentProgram::sample_for(87, HumanOutfit::Polo);
        for (t, direction, end) in [
            (-0.55, knee - hip, hip),
            (-0.15, knee - hip, hip),
            (0.12, ankle - knee, ankle),
            (0.50, ankle - knee, ankle),
            (0.95, ankle - knee, ankle),
        ] {
            p.trouser_coverage = t;
            let (q, n) = p.leg_cuff(hip, knee, ankle);
            assert!(
                q.distance(knee.lerp(end, t.abs())) < 1e-6
                    && n.dot(direction.normalize()) > 0.99999
            );
            if t < 0. {
                assert!(q.distance(knee.lerp(ankle, t)) > 0.02);
            }
        }
    }
}
