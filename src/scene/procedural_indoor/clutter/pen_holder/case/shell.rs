use super::*;

impl Case {
    pub(super) fn pouch(&self, a: &mut Assembly, label: &str, size: Vec3) {
        let half = size.xz() * 0.5;
        let h = size.y - 0.0046;
        let crest = Vec2::new(self.taper * half.x, (0.26 * half.y).max(0.009));
        let outline = housing_outline_at::<24>(self.shape);
        a.part(self.stock, label).padded_housing_outline(
            &[
                (0., half * Vec2::new(0.76, 0.53)),
                (0.064 * h, half * Vec2::new(0.89, 0.81)),
                (0.23 * h, half * Vec2::new(0.98, 0.98)),
                (0.48 * h, half),
                (
                    0.83 * h,
                    Vec2::new((0.91 + self.taper) * half.x * 0.5, 0.74 * half.y),
                ),
                (0.963 * h, Vec2::new(1.018 * crest.x, 1.41 * crest.y)),
                (h, crest),
            ],
            &outline,
            Transform::IDENTITY,
        );
        // A single track and welt at this scale. Individual metal teeth
        // would be subpixel even at typical close-up distances.
        let run = crest.x * 0.85;
        a.box_part(
            Surface::Rubber,
            label,
            Vec3::Y * h,
            Vec3::new(run * 2., 0.0022, 0.009),
            0.0007,
        );
        let line = h + 0.0011;
        let hardware = if self.tab < 0.64 {
            Surface::Chrome
        } else {
            Surface::Metal
        };
        a.part(hardware, label)
            .rod(Vec3::new(-run, line, 0.), Vec3::new(run, line, 0.), 0.00085);
        let sign = if self.reverse { -1. } else { 1. };
        let x = sign * run * self.tab;
        a.box_part(
            hardware,
            label,
            Vec3::new(x, line + 0.00083, 0.),
            Vec3::new(0.010, 0.00225, 0.0074),
            0.0009,
        );
        // A flattened loop folds back over the slider.
        let y = h + 0.0038;
        let tab = Vec3::new(x, y, 0.);
        let tail = tab - sign * Vec3::X * 0.018;
        let step = Vec3::Z * 0.0021;
        a.part(hardware, label).tube(
            &[
                tab - step,
                tail - step,
                tail - sign * Vec3::X * 0.0014,
                tail + step,
                tab + step,
            ],
            0.0008,
            6,
        );
    }

    pub(super) fn closed(&self, a: &mut Assembly, label: &str, s: Vec3) {
        let half = s.xz() * 0.5 - Vec2::new(0., 0.002);
        let lip = half * 0.97;
        let line = s.y * self.split;
        let h = s.y;
        // Narrow reveal between the lid and shell. Both bands belong
        // to the same closed wall, with no stacked coincident decks.
        let outline = housing_outline_at::<24>(self.shape);
        let g = a.part(self.stock, label);
        g.housing_sections(
            &[
                (0., half * 0.91),
                (0.003, lip),
                (line - 0.0014, half),
                (line, lip),
                (line + 0.0014, half),
                (h - 0.0026, half * 0.984),
                (h, half * self.taper),
            ],
            &outline,
            Transform::IDENTITY,
            true,
            None,
            |_, _| true,
        );
        let x = if self.reverse {
            0.47 - self.tab
        } else {
            self.tab - 0.47
        } * half.x;
        let z = half.y;
        a.box_part(
            Surface::Rubber,
            label,
            Vec3::new(x, line, z - 0.0008),
            Vec3::new(0.026, 0.29 * h, 0.004),
            0.0012,
        );
        a.box_part(
            Surface::Metal,
            label,
            Vec3::new(x, line, z + 0.0009),
            Vec3::new(0.018, 0.18 * h, 0.002),
            0.0008,
        );
    }

    pub(super) fn open(&self, a: &mut Assembly, label: &str, s: Vec3) {
        let half = s.xz() * 0.5;
        let h = s.y;
        let floor = h * self.split;
        let lining = half - Vec2::splat(0.0016);
        let outline = housing_outline_at::<32>(self.shape);
        // The inverted lid forms a plinth. Step into the tray in
        // the same section, then return along the inside to its floor.
        a.part(self.stock, label).housing_sections(
            &[
                (0., half * 0.94),
                (floor * 0.30, half),
                (floor * 0.66, half),
                (floor * 0.86, lining),
                (h - 0.001, half),
                (h, half - Vec2::splat(0.0005)),
                (h, lining),
                (floor + 0.001, lining - Vec2::splat(0.0011)),
                (floor, lining - Vec2::splat(0.0023)),
            ],
            &outline,
            Transform::IDENTITY,
            true,
            None,
            |_, _| true,
        );
        for t in &self.tools {
            t.build(a, label);
        }
    }
}
