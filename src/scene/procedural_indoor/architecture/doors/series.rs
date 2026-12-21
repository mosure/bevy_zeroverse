//! Related door sets along internal partitions. A shared order can match
//! trim, leaf stock, or hardware without duplicating the fitted installation.
use super::*;

pub(super) const INTRODUCED: u32 = 524;
pub(super) const FINISHES: [Surface; 4] = [
    Surface::Wood,
    Surface::WoodEdge,
    Surface::Plastic,
    Surface::Metal,
];
pub(super) const FRAMES: [Surface; 3] = [Surface::WoodEdge, Surface::Metal, Surface::Plastic];
pub(super) const FITTINGS: [Surface; 3] = [Surface::Chrome, Surface::Metal, Surface::Ink];

pub(super) fn partition_seed(seed: u64, index: usize, version: u32) -> u64 {
    if version < INTRODUCED {
        // Historically slot zero and the *next* scene used the same stock.
        return seed.wrapping_add(index as u64 * 3571 + 1);
    }
    stream(seed, u64::from_le_bytes(*b"SideDoor") ^ index as u64).random()
}

pub(super) struct Order {
    strength: f32,
    frame: Surface,
    finish: Surface,
    fittings: Surface,
    variant: u8,
    panel: DoorPanel,
    swing: DoorHandle,
    slide: DoorHandle,
    profile_seed: u64,
}

impl Order {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"DoorLine"));
        Self {
            strength: r.random(),
            frame: FRAMES[r.random_range(0..FRAMES.len())],
            finish: FINISHES[r.random_range(0..FINISHES.len())],
            fittings: FITTINGS[r.random_range(0..FITTINGS.len())],
            variant: r.random_range(0..super::super::super::materials::variants::COUNT) as u8,
            // Grilles and crash bars still occur, but are less likely
            // than flush or glazed doors as a suite-wide specification.
            panel: match r.random_range(0..100) {
                0..34 => DoorPanel::Flush,
                34..57 => DoorPanel::Glazed,
                57..78 => DoorPanel::VisionLite,
                78..94 => DoorPanel::Recessed,
                _ => DoorPanel::Louvered,
            },
            swing: match r.random_range(0..100) {
                0..48 => DoorHandle::Lever,
                48..70 => DoorHandle::Knob,
                70..92 => DoorHandle::Pull,
                _ => DoorHandle::PanicBar,
            },
            slide: if r.random_bool(0.5) {
                DoorHandle::Pull
            } else {
                DoorHandle::Recessed
            },
            profile_seed: r.random(),
        }
    }

    /// Finish before sampling any dependent parts. Return the seed for the
    /// machined pattern only. Each door retains its own veneer cuts, thickness,
    /// handing, opening, mounting heights and moving hardware.
    pub(super) fn fit(&self, seed: u64, p: &mut DoorProgram) -> u64 {
        let [frame, leaf, hardware, pattern] =
            stream(seed, u64::from_le_bytes(*b"DoorPick")).random::<[f32; 4]>();
        let match_frame = frame < 0.44 + 0.55 * self.strength;
        let match_leaf = leaf < 0.21 + 0.77 * self.strength;
        if match_frame {
            p.frame_finish = self.frame;
        }
        if match_leaf {
            p.finish = self.finish;
        }
        if match_frame || match_leaf {
            p.finish_variant = self.variant;
        }
        if hardware < 0.27 + 0.71 * self.strength {
            p.hardware_finish = self.fittings;
            p.handle = match p.mechanism {
                DoorMechanism::Hinged | DoorMechanism::Paired => self.swing,
                DoorMechanism::Sliding | DoorMechanism::Telescoping => self.slide,
                DoorMechanism::Revolving => DoorHandle::PanicBar,
            };
        }
        if pattern < 0.13 + 0.82 * self.strength && p.mechanism != DoorMechanism::Revolving {
            p.panel = self.panel;
            self.profile_seed
        } else {
            seed
        }
    }
}

#[cfg(test)]
mod tests;
