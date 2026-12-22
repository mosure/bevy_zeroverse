//! Closely spaced veneered battens and fabric ribs on an acoustic backing.
//! Store their actual pitch and joint profile in the existing wall cut list.
//! Only the main elevation of a run takes this more detailed treatment.
use super::*;

const VERSION: u32 = 568;
const FITTED_JOINTS: u32 = 574;
const MIN_PITCH: f32 = 0.078;
const MAX_PITCH: f32 = 0.213;
const MAX_RIBS: f32 = 94.;

fn joint_dimensions(r: &mut impl Rng, pitch: f32, wood: bool, version: u32) -> (f32, f32) {
    let (fraction, width_limit) = if wood {
        (0.105_f32..0.195, 0.027)
    } else {
        (0.14..0.255, 0.035)
    };
    if version < FITTED_JOINTS {
        let width = (pitch * r.random_range(fraction)).min(width_limit);
        return (
            width,
            (width * r.random_range(0.46..1.08)).clamp(0.004, 0.0155),
        );
    }
    // Wide battens need a narrower range of gaps. Sample inside that
    // range so widening the pitch doesn't pin most gaps to one dimension.
    let width = r.random_range(pitch * fraction.start..(pitch * fraction.end).min(width_limit));
    // A thin felt lining can sit closer to the face than a timber batten.
    // Narrow gaps still limit how deep a bevel can run into the backing.
    let shallow = (width * 0.46).clamp(0.004, if wood { 0.011 } else { 0.0085 });
    let deep = (width * 1.08).min(0.0155);
    (width, r.random_range(shallow..deep))
}

impl WallLining {
    /// Narrow vertical stock has a deeper, wider joint than sheet cladding.
    /// The shortest original panel module is 0.24 m. Brick and block keep
    /// their own smaller dimensions and their recorded horizontal courses.
    pub fn is_ribbed(&self) -> bool {
        matches!(
            self.stock,
            LiningStock::Veneer | LiningStock::AcousticFabric
        ) && self.module_width_m < 0.24
    }

    pub(in super::super) fn valid_installation(&self, version: u32, span: f32) -> bool {
        self.valid()
            && (!self.is_ribbed()
                || (version >= VERSION && span <= MAX_RIBS * self.module_width_m + 1e-5))
    }

    pub(super) fn valid_ribs(&self) -> bool {
        self.courses.is_none()
            && (0.72..=4.20).contains(&self.height_m)
            && (MIN_PITCH..=MAX_PITCH).contains(&self.module_width_m)
            && (0.008..=0.036).contains(&self.joint_width_m)
            && self.joint_width_m <= self.module_width_m * 0.27
            && (0.004..=0.016).contains(&self.joint_depth_m)
            && self.joint_depth_m <= self.joint_width_m * 1.20
            && (0.0..1.).contains(&self.phase)
            && self.finish_slot < variants::COUNT
    }

    pub(super) fn upright(
        mut self,
        scene: &IndoorManifest,
        e: &EnvelopeProgram,
        wall: &EnvelopeWall,
    ) -> Self {
        if scene.generator_version < VERSION || e.courtyard.is_some() {
            return self;
        }
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"WallRibs"));
        let wood = match self.stock {
            LiningStock::Veneer if r.random_bool(0.37) => true,
            LiningStock::AcousticFabric if r.random_bool(0.30) => false,
            _ => return self,
        };
        let a = e.footprint[wall.edge];
        let b = e.footprint[(wall.edge + 1) % e.footprint.len()];
        let length = a.distance(b);
        let height = e
            .ceiling_height(scene.room_size, a)
            .min(e.ceiling_height(scene.room_size, b));
        let normal = (b - a).perp() / length;
        let across = e
            .footprint
            .iter()
            .map(|p| (p - a).dot(normal).abs())
            .fold(0., f32::max);
        // Broaden the pitch in large spaces. Bound both the number of
        // physical grooves and the spatial frequency seen across the room.
        let min_pitch = MIN_PITCH.max(length / MAX_RIBS).max(across / 132.);
        if min_pitch >= MAX_PITCH || height < 1.40 {
            return self;
        }
        let pitch = r.random_range(min_pitch..MAX_PITCH);
        let (gap, depth) = joint_dimensions(&mut r, pitch, wood, scene.generator_version);
        self.module_width_m = pitch;
        self.joint_width_m = gap;
        self.joint_depth_m = depth;
        self.courses = None;
        self.height_m = match r.random_range(0..10) {
            0..=2 => r.random_range(0.83..1.38),
            3..=5 => r.random_range(1.40..2.43),
            _ => height.min(4.2),
        }
        .min(height);
        self
    }
}

#[cfg(test)]
mod tests;
