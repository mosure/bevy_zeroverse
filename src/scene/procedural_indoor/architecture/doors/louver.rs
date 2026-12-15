//! Door transfer grilles are cut inside the fitted stiles. Optical coverage and
//! the renderer use the same blade centers, section, and signed rake.
use super::*;
mod sight;

/// Fractions of the available panel field after hinge and handle clearances.
/// Vertical position is measured from the bottom of the remaining travel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DoorLouver {
    pub width_fraction: f32,
    pub height_fraction: f32,
    pub vertical_position: f32,
    pub pitch_m: f32,
    pub rake_rad: f32,
    pub gauge_m: f32,
    pub chord_to_pitch: f32,
    /// An inserted metal grille can differ from the surrounding door finish.
    pub metal_insert: bool,
    /// Width of the flush metal perimeter on each face. Zero fits a plain throat.
    #[serde(default)]
    pub rim_m: f32,
}

impl DoorLouver {
    pub(super) fn sample(seed: u64, panel: DoorPanel, version: u32) -> Option<Self> {
        if version < 441 || panel != DoorPanel::Louvered {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"DoorVent"));
        // Overlapping size ranges allow mid-height vents in each mounting family.
        let family = r.random_range(0..100);
        let u = r.random::<f32>();
        let (height, position) = match family {
            0..38 => (0.57 + 0.43 * u.sqrt(), r.random_range(0.15..0.85)),
            38..76 => (0.13 + 0.59 * u * u, r.random_range(0.035..0.37)),
            _ => (0.16 + 0.58 * u * u, r.random_range(0.59..0.97)),
        };
        let span = ((height - 0.22) / 0.72).clamp(0., 1.);
        let metal_insert = r.random_bool(f64::from(0.73 - 0.46 * span));
        let rake = r.random_range(0.38..0.95);
        Some(Self {
            width_fraction: r.random_range((0.45 + 0.36 * span)..=1.),
            height_fraction: height,
            vertical_position: position,
            pitch_m: if metal_insert {
                r.random_range(0.033..0.073)
            } else {
                r.random_range(0.046..0.097)
            },
            rake_rad: if r.random_bool(0.5) { rake } else { -rake },
            gauge_m: if metal_insert {
                r.random_range(0.0024..0.0055)
            } else {
                r.random_range(0.0045..0.0095)
            },
            chord_to_pitch: r.random_range(0.65..1.23),
            metal_insert,
            rim_m: if metal_insert && r.random_bool(0.83) {
                r.random_range(0.009..0.028)
            } else {
                0.
            },
        })
    }

    pub(super) fn valid(self) -> bool {
        (0.35..=1.).contains(&self.width_fraction)
            && (0.10..=1.).contains(&self.height_fraction)
            && (0.0..=1.).contains(&self.vertical_position)
            && (0.03..=0.10).contains(&self.pitch_m)
            && (0.30..=1.0).contains(&self.rake_rad.abs())
            && (0.002..=0.010).contains(&self.gauge_m)
            && (0.60..=1.25).contains(&self.chord_to_pitch)
            && (0.0..=0.03).contains(&self.rim_m)
            && (self.metal_insert || self.rim_m == 0.)
    }

    pub(super) fn opening(self, field: Rect) -> Rect {
        let size = field.size() * Vec2::new(self.width_fraction, self.height_fraction);
        let bottom = field.min.y + (field.height() - size.y) * self.vertical_position;
        Rect::from_center_size(Vec2::new(field.center().x, bottom + size.y * 0.5), size)
    }

    pub(super) fn fit(self, cut: Rect, thickness: f32) -> FittedLouver {
        let rim = Vec2::splat(self.rim_m.min(cut.size().min_element() * 0.2));
        let opening = Rect::from_corners(cut.min + rim, cut.max - rim);
        let count = (opening.height() / self.pitch_m).round().clamp(1., 96.) as usize;
        let pitch = opening.height() / count as f32;
        let (sin, cos) = self.rake_rad.sin_cos();
        // Keep the blades inside the door skins and inside their own pitch
        // cell even in a thin telescoping leaf. The slot remains physically open.
        let chord = (pitch * self.chord_to_pitch)
            .min((0.94 * thickness - self.gauge_m * cos) / sin.abs())
            .min((0.965 * pitch - self.gauge_m * sin.abs()) / cos);
        FittedLouver {
            opening,
            pitch,
            chord,
            gauge: self.gauge_m,
            sin,
            cos,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FittedLouver {
    pub(super) opening: Rect,
    pub(super) pitch: f32,
    pub(super) chord: f32,
    pub(super) gauge: f32,
    sin: f32,
    cos: f32,
}

impl FittedLouver {
    pub(super) fn count(self) -> usize {
        // Pitch is fitted to an integer number of rows (at most 96). Recovering
        // it here keeps the whole vent in the space of one collider triangle.
        (self.opening.height() / self.pitch).round() as usize
    }

    pub(super) fn center(self, i: usize) -> Vec3 {
        Vec3::new(
            self.opening.center().x,
            self.opening.min.y + (i as f32 + 0.5) * self.pitch,
            0.,
        )
    }
}

pub(super) fn blade_bevel(gauge: f32) -> f32 {
    gauge * 0.5 * 0.57
}
