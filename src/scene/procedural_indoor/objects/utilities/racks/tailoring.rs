//! Sewn proportions for a personal garment or one graded retail collection.
//! The size, hanger, physical support and dye are assigned independently.
use super::{dressing::*, *};

#[derive(Debug, Copy, Clone, serde::Serialize)]
pub(crate) enum Neck {
    Round,
    V,
    Square,
}
#[derive(Debug, Copy, Clone, serde::Serialize)]
pub(crate) struct Tailoring {
    pub neck: Neck,
    pub neck_drop: f32,
    pub hem: f32,
    pub waist: f32,
    pub chest: f32,
    pub cuff: f32,
    pub elbow: f32,
    pub hem_wave_m: f32,
    pub pocket_rise: f32,
    pub lapel: f32,
}

impl Garment {
    pub(crate) fn tailoring(&self, seed: u64, version: u32) -> Option<Tailoring> {
        use GarmentKind::*;
        if version < PERSONAL_ITEMS_VERSION || self.kind == Scarf {
            return None;
        }
        let mut r = stream(
            seed,
            u64::from_le_bytes(*b"Tailored") ^ self.support_index as u64,
        );
        let neck = match (self.kind, r.random_range(0..6)) {
            (Dress, 0 | 1) => Neck::Square,
            (Dress | Shirt, 2 | 3) | (Jacket | Overcoat, 0..=3) => Neck::V,
            _ => Neck::Round,
        };
        // Widths relative to the wire shoulder. A long sleeve needs an
        // unobstructed channel down the outside of the body to the cuff.
        let (hem, waist, chest, neck_drop) = match self.kind {
            Dress => (
                r.random_range(0.84..1.256),
                r.random_range(0.66..0.85),
                r.random_range(0.82..0.96),
                r.random_range(0.15..0.32),
            ),
            Shirt => (
                r.random_range(0.82..1.06),
                r.random_range(0.76..0.94),
                r.random_range(0.85..0.97),
                r.random_range(0.11..0.238),
            ),
            _ => (
                r.random_range(0.77..0.875),
                r.random_range(0.71..0.855),
                r.random_range(0.81..0.88),
                r.random_range(0.12..0.235),
            ),
        };
        Some(Tailoring {
            neck,
            neck_drop,
            hem,
            waist,
            chest,
            cuff: r.random_range(0.48..0.86),
            elbow: r.random_range(0.008..0.028),
            hem_wave_m: r.random_range(0.003..0.020),
            pocket_rise: r.random_range(-0.077..0.080),
            lapel: r.random_range(0.72..1.18),
        })
    }
}

impl Tailoring {
    pub(super) fn shape(self, u: f32, v: f32, face: f32) -> (f32, f32, f32) {
        let width = if v < 0.48 {
            self.hem.lerp(self.waist, v / 0.48)
        } else if v < 0.68 {
            self.waist.lerp(self.chest, (v - 0.48) / 0.20)
        } else {
            self.chest.lerp(1., (v - 0.68) / 0.32)
        };
        let x = (u.abs() * 3.).min(1.);
        let collar = if face < 0. {
            0.065 * (1. - x * x)
        } else {
            self.neck_drop
                * match self.neck {
                    Neck::Round => 1. - x * x,
                    Neck::V => 1. - x,
                    Neck::Square => 1. - (x * x).powi(2),
                }
        };
        (width, collar, self.hem_wave_m)
    }
}
