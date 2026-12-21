//! Whole-room proposals for Mixed/All. Profile choices have their own random
//! streams so changing the mix does not also re-roll the furnishings.
use super::{stream, ChaCha8Rng, IndoorLayout};
use rand::Rng;

impl IndoorLayout {
    pub(super) fn resolve_profile(self, seed: u64, rng: &mut ChaCha8Rng) -> Self {
        match self {
            Self::Mixed => Self::sample_profile(seed, &Self::PROFILES, rng),
            profile => profile,
        }
    }

    pub(super) fn sample_profile(seed: u64, profiles: &[Self], rng: &mut ChaCha8Rng) -> Self {
        let original = profiles.len().min(Self::INITIAL_MIXED_COUNT);
        let base = profiles[rng.random_range(0..original)];
        if profiles.len() == original {
            return base;
        }

        // Reserve one eighth of draws for workplaces. Keep an already drawn
        // workplace, otherwise split the draw 4:3:2 across the three types.
        let workplace = match stream(seed, u64::from_le_bytes(*b"WorkRoom")).random_range(0..72u32)
        {
            0..4 => Some(Self::OpenOffice),
            4..7 => Some(Self::Conference),
            7..9 => Some(Self::Coworking),
            _ => None,
        };
        if let Some(workplace) = workplace {
            return match base {
                Self::OpenOffice | Self::Conference | Self::Coworking => base,
                _ => workplace,
            };
        }

        // Each appended program gets its own reservoir draw. Passing over a
        // specialist venue restores the actual earlier choice for that seed.
        let mut selected = base;
        for (i, &profile) in profiles.iter().enumerate().skip(original) {
            let mut venue = stream(seed, 0x5645_4e55_4500 + i as u64);
            if venue.random_range(0..=i) != 0 {
                continue;
            }
            let keep = match profile {
                Self::Laundromat | Self::RehearsalRoom => venue.random_bool(0.5),
                Self::LockerRoom => venue.random_bool(0.75),
                _ => true,
            };
            if keep {
                selected = profile;
            }
        }

        let keep = match selected {
            Self::CyclingStudio => 3,
            Self::Gymnasium => 4,
            Self::YogaStudio => 6,
            _ => return selected,
        };
        let draw = stream(seed, u64::from_le_bytes(*b"RecPrior")).random_range(0..12);
        if draw < keep {
            selected
        } else if draw < keep + (12 - keep) / 3 && profiles.contains(&Self::FitnessRoom) {
            Self::FitnessRoom
        } else {
            base
        }
    }
}

// Reconstruct the previous selection independently to guard seed continuity.
// A changed prior may select a different profile; drawing furnishings must
// resume at exactly the same RNG position either way.
#[cfg(test)]
pub(super) fn previous_profile(
    seed: u64,
    profiles: &[IndoorLayout],
    rng: &mut ChaCha8Rng,
) -> IndoorLayout {
    let original = profiles.len().min(IndoorLayout::INITIAL_MIXED_COUNT);
    let base = profiles[rng.random_range(0..original)];
    let mut selected = base;
    for (i, &profile) in profiles.iter().enumerate().skip(original) {
        if stream(seed, 0x5645_4e55_4500 + i as u64).random_range(0..=i) == 0 {
            selected = profile;
        }
    }
    let keep = match selected {
        IndoorLayout::CyclingStudio => 3,
        IndoorLayout::Gymnasium => 4,
        IndoorLayout::YogaStudio => 6,
        _ => return selected,
    };
    let ticket = stream(seed, u64::from_le_bytes(*b"RecPrior")).random_range(0..12);
    if ticket < keep {
        selected
    } else if ticket < keep + (12 - keep) / 3 && profiles.contains(&IndoorLayout::FitnessRoom) {
        IndoorLayout::FitnessRoom
    } else {
        base
    }
}

#[cfg(test)]
impl IndoorLayout {
    /// Rounded analytical probabilities for the complete mixed catalog.
    /// Check the cheap sampler and actual furnished rooms against the same
    /// population, independently of the observed frequencies in either run.
    pub(in crate::scene::procedural_indoor) fn mixed_percent(self) -> f64 {
        use IndoorLayout::*;
        match self {
            OpenOffice => 8.29,
            Conference => 7.11,
            Coworking => 5.93,
            FitnessRoom => 4.37,
            LockerRoom => 1.99,
            RehearsalRoom => 1.34,
            Laundromat => 1.36,
            CyclingStudio => 0.69,
            Gymnasium => 0.92,
            YogaStudio => 1.38,
            Restaurant | GroceryStore | ClothingStore | Hallway | StairHall | Courtyard => 2.76,
            Lounge | Training | Breakroom | Reception | Library | Workshop | Studio
            | Kitchenette | Kitchen | ElevatorLanding | Cafe | Cafeteria | Classroom
            | LectureHall | Showroom | Gallery | PublicSuite => 2.94,
            Mixed => unreachable!(),
        }
    }
}
