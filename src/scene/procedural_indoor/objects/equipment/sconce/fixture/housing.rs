//! The rolled edges, case and driver cover are adjoining bands on a single
//! profile. Only the circular lens inside the lower edge emits.
use super::*;

impl Fitting {
    pub(super) fn housing(&self, a: &mut Assembly, p: &SconceProgram, label: &str) {
        let radius = p.head_span.min_element() * 0.5;
        let aspect = p.head_span / (radius * 2.);
        let outline = if p.shade.shape == 3 {
            RevolvedOutline::round(p.sides(), 0.055, p.shade.pleats)
                .scaled(aspect)
                .faceted()
        } else {
            RevolvedOutline::superellipse(p.sides(), self.corner_power, aspect)
        };
        let frame = p.head_frame();
        let top = luminaires::upper_radius(&p.shade, radius, p.taper);
        let h = p.head_height;
        let low = h * self.skirt_fraction;
        let high = h * (1. - self.crown_fraction);
        let trim = a.part(p.shade.trim, label);
        let lip = radius * 0.96;
        p.bezel(trim, &outline, lip);
        let cut = |g: &mut Geometry, section: &[(f32, f32)]| {
            outline.sweep(g, section, ProfileJoints::Creased, frame);
        };
        cut(trim, &[(lip, 0.), (radius, low * 0.32), (radius, low)]);
        cut(
            trim,
            &[
                (top, high),
                (top, h - (h - high) * 0.31),
                (top * 0.91, h),
                (0., h),
            ],
        );
        match p.shade.shape {
            2 => {
                // A formed bell with a rolled flare and a narrower neck.
                let waist = high - low;
                let neck = top.min(radius * 0.78);
                outline.sweep(
                    a.part(p.shade.finish, label),
                    &[
                        (radius, low),
                        (radius * 0.92, low + waist * 0.11),
                        (neck, low + waist * p.shade.shoulder),
                        (neck * 0.95, low + waist * 0.81),
                        (top, high),
                    ],
                    ProfileJoints::Smooth,
                    frame,
                );
            }
            4 => {
                // Open guard. The lower and upper plates continue inwards
                // until the driver body. Rod ends land inside the plates.
                let core = top * 0.55;
                cut(trim, &[(radius, low), (core, low)]);
                cut(trim, &[(core, high), (top, high)]);
                for i in 0..self.guard_bars {
                    let v = outline.perimeter_point(i as f32 / self.guard_bars as f32);
                    let end = |r, y| frame.transform_point(Vec3::new(v.x * r, y, v.y * r));
                    let foot = end(radius * 0.88, low * 0.5);
                    let crown = end(top * 0.84, (high + h) * 0.5);
                    trim.tube(&[foot, crown], self.guard_radius_m, 8);
                }
                cut(a.part(p.shade.finish, label), &[(core, low), (core, high)]);
            }
            _ => cut(a.part(p.shade.finish, label), &[(radius, low), (top, high)]),
        }
    }
}
