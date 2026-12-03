//! Actor-local pigmentation coordinates. Geometry and projection use the same
//! fitted eye landmarks in a standing, seated or motion-rest build.
use super::{finishes::Complexion, stream};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacePigment {
    pub cheek_flush: f32,
    pub nose_flush: f32,
    pub under_eye: f32,
    /// Share of the maximum number of individually placed marks.
    pub freckles: f32,
    pub brow_density: f32,
    pub cheek_height_m: f32,
}

impl FacePigment {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"FaceTone"));
        Self {
            cheek_flush: rng.random_range(0.13..0.93),
            nose_flush: rng.random_range(0.06..0.79),
            under_eye: rng.random_range(0.12..0.88),
            freckles: if rng.random_bool(0.43) {
                rng.random::<f32>().powf(1.3)
            } else {
                0.
            },
            brow_density: rng.random_range(0.36..0.94),
            cheek_height_m: rng.random_range(-0.035..-0.021),
        }
    }
    pub(super) fn valid(self) -> bool {
        [
            self.cheek_flush,
            self.nose_flush,
            self.under_eye,
            self.freckles,
            self.brow_density,
        ]
        .into_iter()
        .all(|v| (0.0..=1.).contains(&v))
            && (-0.040..=-0.015).contains(&self.cheek_height_m)
    }
}

/// The front of a head occupies the upper portion of the chart. The last
/// column is neutral skin along its full height. The brow strip is inset.
pub(crate) fn face_uv(angle: f32, height: f32) -> Vec2 {
    Vec2::new(
        0.5 + angle / 3.20,
        (0.34 - 3.45 * height).clamp(0.015, 0.765),
    )
}

pub(crate) fn brow_uv(outward: f32, across: f32) -> Vec2 {
    Vec2::new(0.04 + 0.92 * outward, 0.80 + 0.17 * across)
}

#[derive(Clone, Copy)]
pub(super) struct SkinMapping {
    eyes: Vec3,
    inv_scale: f32,
    repeat: f32,
    phase: Vec2,
}
impl SkinMapping {
    pub(super) fn new(eyes: [Vec3; 2], tone: &Complexion) -> Self {
        Self {
            eyes: (eyes[0] + eyes[1]) * 0.5,
            inv_scale: 0.064 / eyes[0].distance(eyes[1]),
            repeat: tone.pore_repeat,
            phase: Vec2::from_array(tone.pore_phase),
        }
    }

    pub(super) fn facial(self, p: Vec3) -> bool {
        let d = (p - self.eyes) * self.inv_scale;
        // The nape must not mirror a frontal face. All transitions fall
        // outside the compact pigment fields in the atlas.
        (-0.122..0.102).contains(&d.y) && d.z < 0.078 && d.x.abs() < 0.12
    }

    pub(super) fn uv(self, rest: Vec3, original: Vec2, facial: bool) -> Vec2 {
        if facial {
            let q = (rest - self.eyes) * self.inv_scale;
            face_uv(q.x.atan2(0.072 - q.z), q.y)
        } else {
            // Albedo clamps to the neutral border. The independent pore
            // normal and roughness samplers repeat at their original scale.
            original * self.repeat + self.phase + Vec2::new(32., 0.)
        }
    }
}
