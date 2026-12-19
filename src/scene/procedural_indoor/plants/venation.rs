//! Fit a region of a shared leaf map to each blade. The midrib stays
//! on its geometry and the grain always runs toward the tip.
use super::*;
use crate::scene::procedural_indoor::{domain::seed_unit, geometry::Geometry};

pub(super) const VERSION: u32 = 507;

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Atlas(Option<Windows>);

#[derive(Clone, Copy, Debug)]
struct Windows {
    shift: Vec3,
    key: u64,
    young: bool,
}

impl Atlas {
    pub(super) fn for_plant(seed: u64, version: u32) -> Self {
        Self((version >= VERSION).then(|| {
            let key = seed ^ u64::from_le_bytes(*b"LeafDyes");
            Windows {
                shift: Vec3::new(
                    seed_unit(key) as f32,
                    seed_unit(key ^ 1) as f32,
                    seed_unit(key ^ 2) as f32,
                ),
                key,
                young: false,
            }
        }))
    }

    // A different material batch starts again at vertex zero. Use the
    // other half of the sequence for a flush of new growth.
    pub(super) fn batch(mut self, surface: Surface) -> Self {
        if let Some(w) = self.0.as_mut() {
            match surface {
                Surface::LeafLight => w.young = true,
                Surface::LeafVariegated => w.shift += STEP * 256.,
                _ => (),
            }
        }
        self
    }

    pub(super) fn blade(
        self,
        a: &mut Assembly,
        surface: Surface,
        positions: [Vec3; 23],
        uvs: [[f32; 2]; 23],
    ) {
        self.batch(surface)
            .strip::<_, 84>(a.part(surface, "other_prop"), positions, uvs);
    }

    pub(super) fn strip<const V: usize, const N: usize>(
        self,
        mesh: &mut Geometry,
        positions: [Vec3; V],
        mut uvs: [[f32; 2]; V],
    ) {
        if let Some(w) = self.0 {
            // A strip has a fixed number of vertices in this local mesh,
            // before batching or view selection. No new growth draws.
            w.remap(&mut uvs, mesh.uvs.len() / V);
        }
        leaf::append_strip::<V, N>(mesh, positions, uvs);
    }

    // Stagger the crop along the crown by a golden angle. On a
    // folded, emerging frond the lobes vary less than on an open fan.
    pub(super) fn frond(self, ordinal: usize, youth: f32) -> Option<Fan> {
        let w = self.0?;
        const MAX_START: f32 = 31.8 / 100.;
        Some(Fan {
            key: w.key,
            start: MAX_START * (w.shift.x + ordinal as f32 * 0.381_966).fract(),
            spread: 1. - 0.42 * youth,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Fan {
    key: u64,
    start: f32,
    spread: f32,
}

impl Fan {
    // A fan is a single leaf up to the notch. Sweep the width and the
    // tip through a smooth cycle across the pleats. Duplicate edges must
    // agree on both coordinates for the entire joined part of the blade.
    pub(super) fn pleats(self, frond: u64, uvs: &mut [[f32; 2]]) {
        let key = self.key ^ frond;
        let (fingers, rest) = uvs.as_chunks_mut::<14>();
        debug_assert!(rest.is_empty());
        let turn = std::f32::consts::TAU;
        let mut phase = turn * seed_unit(key) as f32;
        let step = turn / (fingers.len() as f32 + 1. + 2. * seed_unit(key ^ 1) as f32);
        let start = self.start;
        let span = 0.916 - start;
        let width = |cos: f32| 0.78 + 0.216 * self.spread * cos;
        let mut left = width(phase.cos());
        for finger in fingers {
            phase += step;
            let (sin, cos) = phase.sin_cos();
            let right = width(cos).copysign(left);
            let split = finger[4][1].max(finger[6][1]);
            // Only the detached tip can sample a different length of
            // vein. Keep a positive gradient even for very shallow cuts.
            let bend = sin * (0.077 * self.spread / (1. - split)).min(0.55 * span);
            for [u, v] in finger {
                *u = 0.5 + (*u - 0.5) * if *u < 0.5 { left } else { right };
                *v = start + *v * span + (*v - split).max(0.) * bend;
            }
            left = -right;
        }
    }
}

// Rank-one lattice in base crop, tip crop and signed width. The steps
// separate windows over the first several hundred leaflets of a fern.
// Random shifts per plant avoid a fixed menu of crops across the room.
const STEP: Vec3 = Vec3::new(0.222_516_39, 0.269_617_56, 0.395_140_35);

impl Windows {
    fn remap(self, uvs: &mut [[f32; 2]], index: usize) {
        // Shuffle each run of 32 with an odd stride to break stripes
        // along a stem while keeping each point available exactly once.
        let run = index & !31;
        let bits =
            (seed_unit(self.key ^ u64::from_le_bytes(*b"LeafRun!") ^ run as u64) * 65536.) as usize;
        let local = (index ^ bits) & 31;
        let slot = run | ((local * ((bits >> 5) | 1)) & 31);
        let n = if self.young {
            -1. - slot as f32
        } else {
            slot as f32
        };
        let p = self.shift + n * STEP;
        let unit = p - p.floor();
        let start = 0.24 * unit.x;
        let span = 1. - 0.24 * unit.y - start;
        let width = 2. * unit.z - 1.;
        let scale = (0.59 + width.abs() * 0.41).copysign(width);
        for [u, v] in uvs {
            *u = 0.5 + (*u - 0.5) * scale;
            *v = start + *v * span;
        }
    }
}

#[cfg(test)]
mod tests;
