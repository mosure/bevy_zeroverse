//! The outer front, roll line, notch and buttons use a common fitted opening.
use super::super::{stream, HumanOutfit};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OuterFront {
    /// Height of the roll break between the hem and the base of the neck.
    pub break_fraction: f32,
    pub collar_half_gap_m: f32,
    pub break_half_gap_m: f32,
    pub hem_half_gap_m: f32,
    pub lapel_width_m: f32,
    pub gorge_fraction: f32,
    pub notch_m: f32,
    pub plain_underlayer: bool,
}

impl OuterFront {
    pub(super) fn sample(seed: u64, outfit: HumanOutfit) -> Option<Self> {
        if !outfit.open_front() {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"CoatRoll"));
        let close = r.random_bool(if outfit == HumanOutfit::Blazer {
            0.66
        } else {
            0.34
        });
        Some(Self {
            break_fraction: r.random_range(0.22..0.58),
            collar_half_gap_m: r.random_range(0.051..0.087),
            break_half_gap_m: if close {
                r.random_range(0.002..0.013)
            } else {
                r.random_range(0.025..0.061)
            },
            hem_half_gap_m: if close {
                r.random_range(0.009..0.030)
            } else {
                r.random_range(0.034..0.076)
            },
            lapel_width_m: r.random_range(0.044..0.084),
            gorge_fraction: r.random_range(0.746..0.858),
            notch_m: r.random_range(0.006..0.018),
            plain_underlayer: r.random_bool(0.78),
        })
    }
    pub(crate) fn valid(self) -> bool {
        (0.20..=0.60).contains(&self.break_fraction)
            && (0.048..=0.090).contains(&self.collar_half_gap_m)
            && (0.001..=0.065).contains(&self.break_half_gap_m)
            && (0.006..=0.080).contains(&self.hem_half_gap_m)
            && (0.040..=0.090).contains(&self.lapel_width_m)
            && (0.72..=0.88).contains(&self.gorge_fraction)
            && (0.004..=0.020).contains(&self.notch_m)
    }
    pub(super) fn half_width(self, t: f32) -> f32 {
        if t < self.break_fraction {
            let a = 1. - t / self.break_fraction;
            self.break_half_gap_m + a * a * (self.hem_half_gap_m - self.break_half_gap_m)
        } else {
            let a = (t - self.break_fraction) / (1. - self.break_fraction);
            self.break_half_gap_m
                + a * (0.65 + 0.35 * a) * (self.collar_half_gap_m - self.break_half_gap_m)
        }
    }

    /// Two folded pattern pieces. They touch at the gorge's inner end and
    /// leave a notch on its outer edge, with the jacket body visible below.
    pub(super) fn lapel(self, waist: f32, neck: f32, side: f32) -> [[Vec2; 4]; 2] {
        let edge = |t: f32, width: f32, dy: f32| {
            Vec2::new(
                side * (self.half_width(t) + width),
                waist + (neck - waist) * t + dy,
            )
        };
        let g = self.gorge_fraction;
        let w = self.lapel_width_m;
        let notch = edge(g, w * 0.34, 0.);
        [
            [
                edge(self.break_fraction, 0.002, 0.),
                edge(self.break_fraction, 0.006, 0.),
                edge(g, w, -self.notch_m),
                notch,
            ],
            [
                notch,
                edge(g, w * 0.92, self.notch_m),
                edge(0.965, w * 0.47, 0.),
                edge(0.990, 0., 0.),
            ],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jacket_panels_share_the_opening_and_form_a_notch_on_both_sides() {
        for outfit in [HumanOutfit::Blazer, HumanOutfit::Cardigan] {
            let mut narrow = 0;
            let mut plain = 0;
            for seed in 0..1024 {
                let front = OuterFront::sample(seed, outfit).unwrap();
                assert!(front.valid());
                assert_eq!(Some(front), OuterFront::sample(seed, outfit));
                assert!((front.half_width(0.) - front.hem_half_gap_m).abs() < 1e-6);
                assert_eq!(
                    front.half_width(front.break_fraction),
                    front.break_half_gap_m
                );
                assert!((front.half_width(1.) - front.collar_half_gap_m).abs() < 1e-6);
                for side in [-1., 1.] {
                    let [blade, collar] = front.lapel(0., 0.48, side);
                    assert_eq!(blade[3], collar[0]);
                    assert!(blade[2].y < blade[3].y && collar[1].y > collar[0].y);
                    for p in blade.into_iter().chain(collar) {
                        assert!(side * p.x >= front.half_width(p.y / 0.48) - 0.004);
                        assert!((0.0..0.18).contains(&(side * p.x)));
                    }
                }
                narrow += usize::from(front.break_half_gap_m < 0.013);
                plain += usize::from(front.plain_underlayer);
            }
            assert!((230..800).contains(&narrow) && (710..875).contains(&plain));
            println!("{outfit:?}: {narrow} closely fastened, {plain} plain inner shirts per 1024");
        }
    }
}
