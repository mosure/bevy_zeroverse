//! Cubic tracks shared by single-camera and joint endpoint search.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Bend {
    Bow,
    CompactBow,
    SCurve,
}

impl Bend {
    fn offset(self, [a, b]: [Vec3; 2], delta: Vec3) -> [Vec3; 2] {
        match self {
            Self::Bow | Self::CompactBow => [a + delta, b + delta],
            Self::SCurve => [a + delta, b - delta],
        }
    }
}

impl Search<'_> {
    pub(super) fn controls(
        &self,
        camera: &mut IndoorCamera,
        motion: &mut CameraMotion,
        bend: Bend,
        directions: usize,
    ) -> impl Iterator<Item = [Vec3; 2]> {
        let (a, b) = (camera.start, camera.end);
        let chord = a.distance(b);
        let along = (b - a) / chord;
        let side = along.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = side.cross(along);
        // Opposing tangents keep the midpoint on the chord. With a reach
        // below one, projected velocity stays positive throughout the track.
        if matches!(bend, Bend::SCurve) {
            motion.control = [a.lerp(b, 0.8), b.lerp(a, 0.8)];
        }
        let base = motion.control;
        let offset = if chord < self.distance {
            self.bend(camera, motion, side, bend)
        } else {
            0.
        };
        let step = std::f32::consts::TAU / directions as f32;
        (0..if offset > 0. { directions } else { 1 }).map(move |i| {
            let (sin, cos) = (i as f32 * step).sin_cos();
            bend.offset(base, (side * cos + up * sin) * offset)
        })
    }

    // Translating both interior Bezier knots normal to the chord increases
    // length monotonically. Rotation about that chord preserves length.
    // Fit against the same sampled length used by the admission policy.
    fn bend(
        &self,
        camera: &mut IndoorCamera,
        motion: &mut CameraMotion,
        side: Vec3,
        bend: Bend,
    ) -> f32 {
        let base = motion.control;
        let (mut lo, mut hi) = (0., self.distance * 0.75);
        for _ in 0..18 {
            let offset = (lo + hi) * 0.5;
            motion.control = bend.offset(base, side * offset);
            camera.motion = Some(motion.clone());
            if camera.path_length() < self.distance {
                lo = offset;
            } else {
                hi = offset;
            }
        }
        hi
    }
}
