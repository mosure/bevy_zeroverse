//! Break long, level rooflines with an occasional chimney or roof plant.
//! Stay within the shallow strip already occupied by the far building.
use super::*;

impl Plot {
    pub(super) fn roofline(
        &self,
        a: &mut Assembly,
        face: &Face,
        half: f32,
        depth: f32,
        clearance: f32,
    ) {
        if clearance < 0.71 || depth < 0.56 || half < 1.21 {
            return;
        }
        let mut r = stream(self.seed, u64::from_le_bytes(*b"FarVents"));
        if r.random_bool(0.54) {
            return;
        }
        let chimney = r.random_bool(if self.wall == Surface::Terracotta {
            0.72
        } else {
            0.38
        });
        let width = if chimney {
            r.random_range(0.46..1.14)
        } else {
            r.random_range(1.12..1.92)
        };
        let length = r.random_range(0.38_f32..0.83).min(depth - 0.18);
        let x = r.random_range(-1.0..1.0) * (half - width * 0.5 - 0.14);
        let setback = 0.5 * depth;
        let center = |height| Vec3::new(x, self.top + height, setback);
        let size = |h| Vec3::new(width, h, length);
        let trim = finish(Surface::Metal, "other_structure", self.seed);
        if chimney {
            let h = r.random_range(0.56_f32..1.31).min(clearance - 0.35);
            face.block(
                a.part(self.wall, &self.body),
                center(0.5 * h - 0.015),
                size(h + 0.03),
            );
            let g = a.part(Surface::Metal, &trim);
            face.block(
                g,
                center(h + 0.021),
                size(0.068) + Vec3::new(0.092, 0., 0.092),
            );
            let count = if width > 0.76 && r.random_bool(0.67) {
                2
            } else {
                1
            };
            for i in 0..count {
                let chimney_x = x + width
                    * if count == 1 {
                        0.
                    } else {
                        i as f32 * 0.47 - 0.235
                    };
                let radius = r.random_range(0.081..0.144);
                let pot = r.random_range(0.143..0.286);
                let base = face.point(Vec2::new(chimney_x, self.top + h + 0.05), setback);
                g.lathe(
                    &[(0., 0.), (radius, 0.), (0.84 * radius, pot), (0., pot)],
                    7,
                    Transform::from_translation(base),
                );
            }
        } else {
            let h = r.random_range(0.39_f32..1.).min(clearance - 0.18);
            face.block(
                a.part(self.wall, &self.body),
                center(0.044),
                size(0.126) + Vec3::new(0.084, 0., 0.074),
            );
            let g = a.part(Surface::Metal, &trim);
            face.block(g, center(h * 0.5 + 0.091), size(h));
            face.block(g, center(h + 0.113), size(0.06) + Vec3::new(0.07, 0., 0.06));
        }
    }
}
