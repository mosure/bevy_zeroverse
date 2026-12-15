//! Vision openings in the wall between the room and its adjoining circulation.
//! Intervals run away from the entry jamb on each side, so a sidelight stays
//! attached to its own door even when the entrance changes position.
use super::*;
use crate::scene::procedural_indoor::materials::glazing::GlazingProgram;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SharedOpenings {
    /// Horizontal intervals from each jamb. Wall runs use fractions of the
    /// available frontage. Door sidelights use metres and follow the door head.
    pub jamb_intervals: [Vec2; 2],
    /// Vertical interval between the sill and the installation head.
    pub height_interval: Vec2,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub door_sidelights: bool,
}

/// Fixed vision panels along the entry wall. Heights and privacy film follow
/// one installation across the doorway. End bays can be cut to fit each run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionPanelStock {
    pub glass: GlazingProgram,
    /// For each side of the entry, widths at the jamb and corner in nominal bays.
    pub end_modules: [Vec2; 2],
}

impl VisionPanelStock {
    fn sample_glass(seed: u64) -> GlazingProgram {
        let mut r = stream(seed, u64::from_le_bytes(*b"visnfilm"));
        let mut glass = GlazingProgram::sample(r.random(), 0, false);
        // Every opening in this installation has the same sill and head. A
        // height-only finish can therefore share one material at any bay width.
        glass.treatment = match r.random_range(0..20) {
            0..=7 => 0,   // clear, including tinted substrates
            8..=9 => 1,   // full frost
            10..=14 => 2, // eye-level privacy band
            15..=16 => 3, // graded privacy
            17..=18 => 5, // etched stripes
            _ => 6,       // opaque ceramic markings
        };
        glass
    }

    /// A material-only intervention can change substrate tint and frost
    /// strength. The cut glass, opaque markings and mullion layout stay fitted.
    pub(crate) fn apply_material_seed(&mut self, seed: u64) {
        let sampled = Self::sample_glass(seed);
        self.glass.installation = sampled.installation;
        self.glass.frost_roughness = sampled.frost_roughness;
    }

    pub(super) fn sample(seed: u64) -> Self {
        let glass = Self::sample_glass(seed);
        let mut r = stream(seed, u64::from_le_bytes(*b"visnbays"));
        let end_modules = std::array::from_fn(|_| {
            if r.random_bool(0.30) {
                return Vec2::ONE;
            }
            let end = r.random_range(0.60..1.40);
            let other = if r.random_bool(0.55) {
                1.
            } else {
                r.random_range(0.60..1.40)
            };
            if r.random() {
                Vec2::new(end, other)
            } else {
                Vec2::new(other, end)
            }
        });
        Self { glass, end_modules }
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        self.glass.validate()?;
        if self.glass.opening != 0.
            || self.glass.treatment == 4
            || self
                .end_modules
                .iter()
                .flat_map(|m| m.to_array())
                .any(|v| !(0.60..=1.40).contains(&v))
        {
            return Err("invalid fixed vision panel stock".into());
        }
        Ok(())
    }

    /// Fraction along an ordered run. The first side runs from corner to jamb.
    pub(super) fn boundary(&self, side: usize, i: usize, count: usize) -> f32 {
        if i == 0 {
            return 0.;
        }
        if i == count {
            return 1.;
        }
        let ends = self.end_modules[side];
        let first = if side == 0 { ends.y } else { ends.x };
        (first + (i - 1) as f32) / (ends.x + ends.y + (count - 2) as f32)
    }
}

impl SharedOpenings {
    pub(super) fn sample(seed: u64, layout: super::super::layout::IndoorLayout) -> Self {
        use super::super::layout::IndoorLayout::*;
        // Opaque walls, door sidelights, and larger glazed runs all occur
        // across uses. A service wall more often protects work or storage.
        let (opaque, sidelights, high_run, broad_run) = match layout {
            Kitchen | Kitchenette | Workshop | RehearsalRoom => (0.43, 0.30, 0.52, 0.18),
            LockerRoom => (0.60, 0.0, 1.0, 0.25),
            Classroom | LectureHall | Gallery | GroceryStore => (0.27, 0.37, 0.42, 0.32),
            Reception | ElevatorLanding | Showroom | Cafe | ClothingStore => {
                (0.09, 0.22, 0.17, 0.66)
            }
            OpenOffice | Coworking | Conference => (0.15, 0.31, 0.23, 0.68),
            _ => (0.20, 0.33, 0.30, 0.46),
        };
        let profile = (layout as u64) << 56;
        let mut r = stream(seed, profile | u64::from_le_bytes(*b"entrlit\0"));
        let kind = r.random::<f32>();
        let mut jamb_intervals = [Vec2::ZERO; 2];
        let primary = usize::from(r.random::<bool>());
        if kind < opaque {
            return Self {
                jamb_intervals,
                height_interval: Vec2::Y,
                door_sidelights: false,
            };
        }
        if kind < opaque + sidelights {
            let width = r.random_range(0.46..1.08);
            let offset = r.random_range(0.025..0.16);
            jamb_intervals[primary] = Vec2::new(offset, offset + width);
            if r.random_bool(0.42) {
                let other_width = width * r.random_range(0.78..1.14);
                jamb_intervals[1 - primary] = Vec2::new(offset, offset + other_width);
            }
            let head = if r.random_bool(0.68) {
                1.0
            } else {
                r.random_range(0.86..1.)
            };
            return Self {
                jamb_intervals,
                height_interval: Vec2::new(r.random_range(0.0..0.19), head),
                door_sidelights: true,
            };
        }
        // A lobby or office can have a nearly glazed frontage. A long run
        // can also be a high ribbon, independently of how far it extends.
        let broad =
            stream(seed, profile | u64::from_le_bytes(*b"viswide\0")).random_bool(broad_run);
        let height_interval = if r.random_bool(high_run) {
            Vec2::new(r.random_range(0.42..0.74), r.random_range(0.9..1.0))
        } else if broad {
            Vec2::new(r.random_range(0.0..0.025), r.random_range(0.94..1.0))
        } else {
            Vec2::new(r.random_range(0.0..0.14), r.random_range(0.78..1.0))
        };
        let one_side = r.random_bool(if broad { 0.10 } else { 0.25 });
        for (i, interval) in jamb_intervals.iter_mut().enumerate() {
            if one_side && i != primary {
                continue;
            }
            let width = if broad {
                r.random_range(0.83..1.)
            } else {
                r.random_range(0.33..1.)
            };
            let offset = (1. - width) * r.random::<f32>();
            *interval = Vec2::new(offset, offset + width);
        }
        Self {
            jamb_intervals,
            height_interval,
            door_sidelights: false,
        }
    }

    pub(super) fn valid(self) -> bool {
        let bounded = |v: Vec2, max| v.is_finite() && v.x >= 0. && v.y <= max && v.x <= v.y;
        let limit = if self.door_sidelights { 1.5 } else { 1. };
        self.jamb_intervals.into_iter().all(|v| bounded(v, limit))
            && bounded(self.height_interval, 1.)
            && self.height_interval.y > self.height_interval.x
    }
}
