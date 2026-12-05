//! Low-resolution first-surface proposals. The mounting envelope also contains
//! open air under the bowl, between spouts and above the draining surface.
use super::*;

impl Washbasin {
    pub(crate) fn sight_triangles(&self, size: Vec3, mut emit: impl FnMut([Vec3; 3])) {
        let rings = mesh::sections(self, size);
        // Omit the small rolled-edge bevels, retaining the shell's exterior,
        // deck, inner wall and waste elevation. Use every other angular station.
        for pair in [1, 2, 3, 5, 6, 8, 9, 10].windows(2) {
            let (lower, upper) = (&rings[pair[0]], &rings[pair[1]]);
            for i in (0..32).step_by(2) {
                let j = (i + 2) % 32;
                emit([lower[i], upper[i], upper[j]]);
                emit([lower[i], upper[j], lower[j]]);
            }
        }
        // Both broad faces close toward the drain, including the recessed strainer.
        for k in [1, 10] {
            for i in (2..30).step_by(2) {
                emit([rings[k][0], rings[k][i], rings[k][i + 2]]);
            }
        }
    }

    pub(crate) fn sight_boxes(
        &self,
        size: Vec3,
        mut emit: impl FnMut(Transform, Vec3, &'static str),
    ) {
        let t = self.deck_m;
        let low = t - self.depth_m;
        let back = -size.z * 0.5;
        emit(
            Transform::from_xyz(0., t + (self.backsplash_m - 0.035) * 0.5, back + 0.012),
            Vec3::new(size.x * 0.415, (self.backsplash_m + 0.035) * 0.5, 0.012),
            "sink",
        );
        let mut rod = |a: Vec3, b: Vec3, radius, class| {
            let d = b - a;
            emit(
                Transform::from_translation((a + b) * 0.5)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Y, d.normalize())),
                Vec3::new(radius, d.length() * 0.5, radius),
                class,
            );
        };
        for k in 0..self.taps {
            let at = self.tap_mount(size, k);
            let path = self.spout_path(size, at);
            for pair in path.windows(2) {
                rod(pair[0], pair[1], self.tube_radius_m, "faucet");
            }
            let head = *path.last().unwrap();
            rod(
                head,
                head - Vec3::Y * self.tap.head_length_m,
                self.tube_radius_m * self.tap.head_radius_ratio,
                "faucet",
            );
        }
        for side in [-1., 1.] {
            let x = side * size.x * 0.252;
            rod(
                Vec3::new(x, 0.027, back + 0.01),
                Vec3::new(x, low - 0.009, size.z * 0.075),
                0.011,
                "sink",
            );
        }
        let (x, z) = (self.waste_center_m.x, self.waste_center_m.y);
        rod(
            Vec3::new(x, 0.055, z),
            Vec3::new(x, low - 0.018, z),
            0.016,
            "sink",
        );
        rod(
            Vec3::new(x, low * 0.60, z - 0.123),
            Vec3::new(x, low * 0.60, back + 0.005),
            0.016,
            "sink",
        );
        if let Some(x) = self.soap_x_m {
            let base = Vec3::new(x, t, -0.375 * size.z);
            rod(base, base + Vec3::Y * 0.076, 0.011, "soap_dispenser");
        }
    }
}
