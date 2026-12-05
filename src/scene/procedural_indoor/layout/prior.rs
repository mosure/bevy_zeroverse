//! Whole-room proposals for Mixed/All. Profile choices have their own random
//! streams so changing the mix does not also re-roll the furnishings.
use super::{stream, ChaCha8Rng, IndoorLayout};
use rand::Rng;

impl IndoorLayout {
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
