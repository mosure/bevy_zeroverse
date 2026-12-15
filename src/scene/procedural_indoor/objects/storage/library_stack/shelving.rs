//! Shelves on opposite sides of a structural spine can occupy different slots.
use super::*;

pub(super) const INTRODUCED: u32 = 440;

#[derive(Debug, serde::Serialize)]
pub struct ShelfFace {
    pub bay: usize,
    pub side: i8,
    /// Board centres in metres, including the fixed bottom and top decks.
    pub centers_m: Vec<f32>,
    #[serde(skip)]
    uniform_rise: Option<f32>,
}

impl ShelfFace {
    pub(super) fn cell(&self, stack: &Stack, size: Vec3, level: usize) -> Cell {
        let t = stack.board_m;
        let bay_width = (size.x - t) / stack.bays as f32;
        // Recorded uniform racks used the nominal rise before rounding each
        // installed centre. Keep that arithmetic when replaying their books.
        let rise = self
            .uniform_rise
            .unwrap_or_else(|| self.centers_m[level + 1] - self.centers_m[level]);
        Cell {
            left: -size.x * 0.5 + t + self.bay as f32 * bay_width,
            width: bay_width - t,
            floor: self.centers_m[level] + t * 0.5,
            height: rise - t,
            depth: (size.z - t) * 0.5,
            outer: size.z * 0.5,
            side: self.side,
            next_edition_probability: 0.48,
        }
    }
}

impl Stack {
    pub(super) fn shelf_faces(&self, o: &IndoorObject, version: u32) -> Vec<ShelfFace> {
        let t = self.board_m;
        let bottom = self.base_m + t * 0.5;
        let span = o.size.y - t - self.base_m;
        let rise = span / self.levels as f32;
        let uniform = || {
            let centers: Vec<_> = (0..=self.levels)
                .map(|i| bottom + i as f32 * rise)
                .collect();
            (0..self.bays)
                .flat_map(|bay| {
                    [-1, 1].map(|side| ShelfFace {
                        bay,
                        side,
                        centers_m: centers.clone(),
                        uniform_rise: Some(rise),
                    })
                })
                .collect()
        };
        if version < INTRODUCED {
            return uniform();
        }
        let mut fitting = stream(o.seed, u64::from_le_bytes(*b"LibRefit"));
        if !fitting.random_bool(0.75) {
            return uniform();
        }
        let mut hardware = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"LibSlots"),
        );
        let pitch = [0.016, 0.025, 0.032, 0.038][hardware.random_range(0..4)];
        let min_clearance = 0.185;
        if rise < min_clearance + t + pitch {
            return uniform();
        }

        let shared = fitting.random_range(0.10..0.80);
        let mut faces = Vec::with_capacity(2 * self.bays);
        for bay in 0..self.bays {
            let bay_setting = if fitting.random_bool(shared) {
                0
            } else {
                1 + bay as u64
            };
            for side in [-1, 1] {
                let setting = if fitting.random_bool(shared) {
                    bay_setting
                } else {
                    8 + 2 * bay as u64 + u64::from(side > 0)
                };
                let mut r = stream(o.seed, u64::from_le_bytes(*b"LibHoles") + setting);
                let fewer = self.levels >= 3 && rise < 0.44 && r.random_bool(0.24);
                let count = self.levels - usize::from(fewer);
                let slots = (span / pitch).floor() as i32;
                let min_step = ((min_clearance + t) / pitch).ceil() as i32;
                let spread = r.random_range(0.16..0.52) * span / count as f32;
                let mut last = 0;
                let mut centers_m = Vec::with_capacity(count + 1);
                centers_m.push(bottom);
                for j in 1..count {
                    let y = span * j as f32 / count as f32 + r.random_range(-spread..spread);
                    // Keep enough mounting slots for all remaining decks.
                    last = ((y / pitch).round() as i32)
                        .clamp(last + min_step, slots - (count - j) as i32 * min_step);
                    centers_m.push(bottom + last as f32 * pitch);
                }
                centers_m.push(o.size.y - t * 0.5);
                faces.push(ShelfFace {
                    bay,
                    side,
                    centers_m,
                    uniform_rise: None,
                });
            }
        }
        faces
    }
}
