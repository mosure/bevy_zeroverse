//! Fit the pickup head, mounting hardware and control to the same drop.
//! The grille is the actual front cap for both upright and inverted units.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline_at;

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Support {
    Mat,
    Feet,
    Stem,
    Pendant,
    Plate,
}

#[derive(serde::Serialize)]
pub(crate) struct Construction {
    support: Support,
    body_m: f32,
    back_scale: f32,
    shoulder: f32,
    rim: f32,
    spread: f32,
    key_scale: f32,
}

impl Construction {
    pub(crate) fn sample(o: &IndoorObject, p: Array) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"MicShell"));
        let h = o.size.y;
        let (support, body_m) = if o.kind == ObjectKind::TableMicrophoneArray {
            let mat = r.random_bool(0.61);
            let pad = h * r.random_range(if mat { 0.075..0.23 } else { 0.12..0.27 });
            (
                if mat { Support::Mat } else { Support::Feet },
                h - key_height(h) - pad,
            )
        } else if p.form == ArrayForm::BoundaryPanel {
            (Support::Plate, h * r.random_range(0.51..0.74))
        } else {
            let suspended = r.random_bool(if p.form == ArrayForm::Linear {
                0.83
            } else {
                0.42
            });
            let depth = o.size.z * r.random_range(0.11..0.27);
            (
                if suspended {
                    Support::Pendant
                } else {
                    Support::Stem
                },
                depth.clamp(0.025, 0.064).min(h * 0.54),
            )
        };
        Self {
            support,
            body_m,
            back_scale: r.random_range(0.61..0.95),
            shoulder: r.random_range(0.19..0.74),
            rim: p.rim_fraction * r.random_range(0.78..1.85),
            spread: r.random_range(0.43..0.69),
            key_scale: r.random_range(0.12..0.21),
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, p: Array) {
        let s = o.size;
        let ceiling = o.kind == ObjectKind::CeilingMicrophoneArray;
        let half = s.xz() * 0.5;
        let case = Housing::for_object(o);
        let shell = a.part(case.surface, &case.case_label(o));
        let mut grille = Geometry::default();
        let height = self.body_m;
        let foot = s.y - height - key_height(s.y);
        let tf = if ceiling {
            Transform::from_xyz(0., height, 0.).with_rotation(Quat::from_xyzw(1., 0., 0., 0.))
        } else {
            Transform::from_xyz(0., foot, 0.)
        };
        let lip = Vec2::splat(half.min_element() * self.rim);
        let rings = [
            (0., half * self.back_scale),
            (
                height * self.shoulder * 0.56,
                half * (0.5 + self.back_scale * 0.5),
            ),
            (height * self.shoulder, half),
            (height * (0.64 + self.shoulder * 0.36), half - lip * 0.19),
            (height, half - lip),
        ];
        shell.housing_with_top(&mut grille, &rings, p.corner_exponent, tf);
        if ceiling {
            self.hanger(shell, s);
        } else {
            self.base(a, o, p, foot);
        }
        a.append_part(
            p.facing,
            format!("{}#finish{}#uv_local", o.kind.class_name(), p.grille_slot),
            grille,
        );
    }

    fn hanger(&self, g: &mut Geometry, s: Vec3) {
        let r = super::super::super::ceiling_device::mount_radius(s);
        let bottom = s.y - (s.y * 0.19).min(0.032);
        let top = self.body_m;
        if matches!(self.support, Support::Pendant) {
            // The suspension terminates inside the canopy and rear deck. A
            // linear beam has two anchors, a round suspended head has three.
            g.lathe(
                &[(0., bottom), (r * 0.87, bottom), (r, s.y), (0., s.y)],
                16,
                Transform::IDENTITY,
            );
            let count = if s.x > s.z * 1.5 { 2 } else { 3 };
            for i in 0..count {
                let dir = Vec2::from_angle(std::f32::consts::TAU * i as f32 / count as f32);
                let a = dir * s.xz() * (self.spread * 0.40);
                let b = dir * r * 0.6;
                g.tube(
                    &[
                        Vec3::new(a.x, top - 0.003, a.y),
                        Vec3::new(b.x, bottom + 0.003, b.y),
                    ],
                    0.0019,
                    8,
                );
            }
        } else {
            let radius = if matches!(self.support, Support::Plate) {
                r * (0.34 + self.spread * 0.65)
            } else {
                (r * self.spread * 0.44).min(0.019)
            };
            g.lathe(
                &[
                    (0., top - 0.002),
                    (radius, top - 0.002),
                    (radius, bottom),
                    (r * 0.93, bottom),
                    (r, s.y),
                    (0., s.y),
                ],
                20,
                Transform::IDENTITY,
            );
        }
    }

    fn base(&self, a: &mut Assembly, o: &IndoorObject, p: Array, foot: f32) {
        let s = o.size;
        let half = s.xz() * 0.5;
        let pad = a.part(Surface::Rubber, o.kind.class_name());
        let back = half * self.back_scale;
        if matches!(self.support, Support::Mat) {
            let outline = housing_outline_at::<16>(p.corner_exponent);
            pad.housing_sections(
                &[
                    (0., back * (0.28 + self.spread * 0.85)),
                    (foot + 0.0005, back * 0.94),
                ],
                &outline,
                Transform::IDENTITY,
                true,
                None,
                |_, _| true,
            );
        } else {
            let w = (back.min_element() * 0.16).min(0.009);
            for x in [-1., 1.] {
                for z in [-1., 1.] {
                    let center = back * Vec2::new(x, z) * (0.27 + self.spread * 0.32);
                    pad.lathe(
                        &[(0., 0.), (w, 0.), (w, foot + 0.0005), (0., foot + 0.0005)],
                        8,
                        Transform::from_xyz(center.x, 0., center.y),
                    );
                }
            }
        }
        let h = key_height(s.y);
        let r = (half.min_element() * self.key_scale).clamp(0.004, 0.012);
        let key = Transform::from_xyz(
            p.mute_side * (half.x - half.min_element() * self.rim) * 0.62,
            s.y - h,
            0.,
        );
        // Both pieces meet at one rim. Keep the window recessed in the
        // control, with no coloured decal competing with the grille plane.
        pad.lathe(
            &[(r, -0.0002), (r, h * 0.52), (r * 0.81, h), (r * 0.42, h)],
            16,
            key,
        );
        let window = a.part(
            Surface::Plastic,
            &format!("{}#finish{}", o.kind.class_name(), LidStock::Lens.slot()),
        );
        window.lathe(
            &[(r * 0.42, h), (r * 0.32, h * 0.89), (0., h * 0.89)],
            16,
            key,
        );
    }
}

fn key_height(h: f32) -> f32 {
    (h * 0.075).min(0.0028)
}
