//! Shared nursery stock for rooted trees in courtyards and exterior garden plots.
use super::*;
use bed::Collection;
mod crown;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod optical;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[repr(u8)]
pub(crate) enum Habit {
    Spreading = 0,
    Vase = 1,
    FlatTopped = 2,
    Conifer = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Canopy {
    pub habit: Habit,
    pub root: Vec3,
    pub height: f32,
    pub radius: f32,
    pub narrow: f32,
    pub clear_stem: f32,
    pub yaw: f32,
    pub seed: u64,
    /// Earlier sites grew a single upright leader with sparse foliage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planting: Option<Collection>,
}

impl Habit {
    pub(crate) fn sample(collection: Collection, r: &mut impl Rng) -> Self {
        let mix = r.random::<f32>();
        match collection {
            Collection::Woodland if mix < 0.36 => Habit::Conifer,
            Collection::Woodland if mix < 0.75 => Habit::Spreading,
            Collection::DryGarden if mix < 0.68 => Habit::FlatTopped,
            Collection::Tropical if mix < 0.57 => Habit::Spreading,
            Collection::Tropical if mix < 0.71 => Habit::FlatTopped,
            _ => Habit::Vase,
        }
    }

    pub(crate) fn radius_ratio(self, r: &mut impl Rng) -> f32 {
        r.random_range(match self {
            Self::Spreading => 0.30..0.47,
            Self::Vase => 0.21..0.33,
            Self::FlatTopped => 0.35..0.54,
            Self::Conifer => 0.18..0.32,
        })
    }

    pub(crate) fn first_branch_fraction(self, r: &mut impl Rng) -> f32 {
        r.random_range(match self {
            Self::Spreading => 0.29..0.43,
            Self::Vase => 0.31..0.48,
            Self::FlatTopped => 0.36..0.55,
            Self::Conifer => 0.16..0.32,
        })
    }
}

impl Canopy {
    pub(crate) fn build(&self, a: &mut Assembly) {
        crown::build(self, a);
    }
}
