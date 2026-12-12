//! One moulding from the visible face to the mounting plate. A ring light
//! replaces its portion of the cover instead of sitting on a second face.
use super::*;
use crate::scene::procedural_indoor::geometry::{ProfileJoints, RevolvedOutline};

#[derive(serde::Serialize)]
pub(crate) struct Cover {
    exponent: f32,
    face: f32,
    shoulder: f32,
    seam: f32,
    back: f32,
    taper: f32,
    gasket: f32,
    indicator_scale: f32,
    indicator_aspect: f32,
}

impl Cover {
    pub(crate) fn sample(o: &IndoorObject, stock: Stock) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WifiSkin"));
        let crowned = r.random_bool(if stock.form == Form::Disc { 0.67 } else { 0.27 });
        let back = r.random_range(0.64..0.91);
        let seam = back * r.random_range(0.53..0.8);
        Self {
            exponent: match stock.form {
                Form::Disc => 2.,
                Form::Square => r.random_range(3.3..9.),
                _ => r.random_range(2.5..6.5),
            },
            face: stock.face_fraction * if crowned { 0.72 } else { 1. },
            shoulder: seam
                * if crowned {
                    r.random_range(0.53..0.74)
                } else {
                    r.random_range(0.17..0.46)
                },
            seam,
            back,
            taper: r.random_range(0.65..0.93),
            gasket: r.random_range(0.032..0.079),
            indicator_scale: r.random_range(0.36..0.83),
            indicator_aspect: if r.random_bool(0.35) {
                1.
            } else {
                r.random_range(2.5..5.5)
            },
        }
    }

    pub(super) fn build(
        &self,
        shell: &mut Geometry,
        bezel: &mut Geometry,
        glass: &mut Geometry,
        stock: Stock,
        s: Vec3,
    ) {
        let half = s.xz() * 0.5;
        let radius = half.min_element();
        let mount = mount_radius(s);
        let h = s.y;
        let face_y = (h * 0.035).min(0.0014);
        let back_y = h * self.back;
        let seam = self.seam * h;
        let joint = self.gasket * h;
        let tf = Transform::IDENTITY;
        if stock.form == Form::Disc {
            const N: u32 = 28;
            let edge = radius * self.face;
            let start = if stock.annular_indicator {
                let inner = edge * self.indicator_scale;
                let outer = inner + radius * 0.045;
                shell.lathe(&[(0., face_y), (inner, face_y)], N, tf);
                glass.lathe(
                    &[
                        (inner, face_y),
                        (inner + radius * 0.013, 0.),
                        (outer, face_y),
                    ],
                    N,
                    tf,
                );
                outer
            } else {
                0.
            };
            shell.lathe(
                &[
                    (start, face_y),
                    (edge, face_y),
                    (radius * 0.956, h * self.shoulder),
                    (radius, seam - joint),
                    (radius * 0.965, seam),
                    (radius * 0.98, seam + joint),
                    (radius * self.taper, back_y),
                    (mount, back_y),
                    (mount, h),
                    (0., h),
                ],
                N,
                tf,
            );
        } else {
            // The same polygon bounds both edges of the visible compressible
            // seal. The two shells meet it without intersecting box corners.
            let outline = RevolvedOutline::superellipse(24, self.exponent, half / radius);
            let rings = [
                (0., face_y),
                (radius * self.face, face_y),
                (radius * 0.965, h * self.shoulder),
                (radius, seam - joint),
                (radius * 0.954, seam),
                (radius * 0.954, seam + joint),
                (radius * self.taper, back_y),
                (0., back_y),
            ];
            outline.sweep(shell, &rings[..=4], ProfileJoints::Smooth, tf);
            outline.sweep(bezel, &rings[4..=5], ProfileJoints::Creased, tf);
            outline.sweep(shell, &rings[5..], ProfileJoints::Creased, tf);
            // Bury the lower end in the back, leaving only the round sleeve
            // in contact with the ceiling reservation.
            shell.lathe(
                &[
                    (0., back_y - h * 0.04),
                    (mount, back_y - h * 0.04),
                    (mount, h),
                    (0., h),
                ],
                16,
                tf,
            );
        }
        if !stock.annular_indicator {
            let lens = radius * 0.026;
            let center = half
                * self.face
                * Vec2::new(stock.indicator_offset * 2., self.indicator_scale * 0.69);
            // A low, flat light pipe only needs its visible tip and chamfer.
            // Terminate inside the face and keep the underside at y = 0.
            glass.lathe(
                &[(0., 0.), (lens * 0.82, 0.), (lens, face_y * 1.25)],
                12,
                Transform::from_xyz(center.x, 0., center.y).with_scale(Vec3::new(
                    self.indicator_aspect,
                    1.,
                    1.,
                )),
            );
        }
    }
}
