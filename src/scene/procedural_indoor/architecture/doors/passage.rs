//! Face-specific hardware for single-acting commercial passage doors.
use super::*;

pub(super) const INTRODUCED: u32 = 364;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PullForm {
    Straight,
    /// The grip bends toward the middle of the leaf, away from the meeting edge.
    Offset {
        inset_m: f32,
    },
    Bow,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PassageSet {
    pub pull: PullForm,
    pub grip_radius_m: f32,
    pub plate_finish: Surface,
    pub plate_width_m: f32,
    pub plate_height_m: f32,
    /// Offset of the plate centre above the opposite grip centre.
    pub plate_rise_m: f32,
    pub plate_gauge_m: f32,
    pub corner_clip_m: f32,
}

impl PassageSet {
    pub(super) fn eligible(p: &DoorProgram) -> bool {
        p.handle == DoorHandle::Pull
            && matches!(p.mechanism, DoorMechanism::Hinged | DoorMechanism::Paired)
    }

    pub(super) fn sample(seed: u64, p: &DoorProgram) -> Option<Self> {
        if !Self::eligible(p) {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"PassGrip"));
        if !r.random_bool(0.74) {
            return None;
        }
        let pull = match r.random_range(0..10) {
            0..=3 => PullForm::Straight,
            4..=6 => PullForm::Offset {
                inset_m: r.random_range(0.026..0.065),
            },
            _ => PullForm::Bow,
        };
        let plate_finish = match r.random_range(0..10) {
            0..=5 => p.hardware_finish,
            6..=8 => Surface::Metal,
            _ => Surface::Plastic,
        };
        Some(Self {
            pull,
            grip_radius_m: r.random_range(0.008..0.012),
            plate_finish,
            plate_width_m: r.random_range(0.076..0.155),
            plate_height_m: r.random_range(0.30..0.51),
            plate_rise_m: r.random_range(-0.032..0.065),
            plate_gauge_m: if plate_finish == Surface::Plastic {
                r.random_range(0.0020..0.0032)
            } else {
                r.random_range(0.0012..0.0020)
            },
            corner_clip_m: r.random_range(0.002..0.010),
        })
    }

    pub(super) fn valid(self, p: &DoorProgram) -> bool {
        Self::eligible(p)
            && matches!(
                self.plate_finish,
                Surface::Metal | Surface::Ink | Surface::Chrome | Surface::Plastic
            )
            && (0.008..=0.012).contains(&self.grip_radius_m)
            && (0.07..=0.16).contains(&self.plate_width_m)
            && (0.28..=0.52).contains(&self.plate_height_m)
            && (-0.04..=0.07).contains(&self.plate_rise_m)
            && (0.001..=0.0035).contains(&self.plate_gauge_m)
            && (0.002..=0.010).contains(&self.corner_clip_m)
            && match self.pull {
                PullForm::Offset { inset_m } => (0.02..=0.07).contains(&inset_m),
                _ => true,
            }
    }

    pub(super) fn fit(
        self,
        p: &DoorProgram,
        leaf: Leaf,
        index: usize,
        hinge: f32,
        mount: Vec2,
        opening: Option<Rect>,
    ) -> Option<FittedDoorPlate> {
        if !Self::eligible(p) {
            return None;
        }
        let half = leaf.size.truncate() * 0.5;
        let latch = -hinge;
        // Distances inward from the latch edge. Keep the whole footprint on one
        // stile, including on narrow paired leaves.
        let outer = p
            .swing_hanging
            .map_or(0.017, |h| h.stop_projection_m + 0.005);
        let inner = opening.map_or(leaf.size.x - 0.017, |hole| {
            let latch_edge = if latch > 0. { hole.max.x } else { hole.min.x };
            half.x - latch * latch_edge - 0.005
        });
        let width = self.plate_width_m.min(inner - outer);
        if width < 0.038 {
            return None;
        }
        let edge =
            (half.x - latch * mount.x - width * 0.5).clamp(outer, (inner - width).max(outer));
        let center = Vec2::new(
            latch * (half.x - edge - width * 0.5),
            mount.y + self.plate_rise_m,
        );
        let bounds = Rect::from_center_size(center, Vec2::new(width, self.plate_height_m));
        if bounds.min.y < -half.y + 0.01 || bounds.max.y > half.y - 0.01 {
            return None;
        }
        Some(FittedDoorPlate {
            leaf_index: index,
            leaf_transform: leaf.transform,
            side: -p.swing_side,
            bounds,
            base_z: -p.swing_side * leaf.size.z * 0.5,
            gauge_m: self.plate_gauge_m,
            corner_clip_m: self.corner_clip_m,
            finish: self.plate_finish,
        })
    }
}
