use super::*;
mod construction;
pub(crate) use construction::Construction;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrayForm {
    Disc,
    BoundaryPanel,
    Linear,
}

pub(super) fn stock(kind: ObjectKind, seed: u64) -> (ArrayForm, Vec3) {
    let mut r = stream(seed, u64::from_le_bytes(*b"ArrayDie"));
    let overhead = kind == ObjectKind::CeilingMicrophoneArray;
    let form = match r.random_range(0..10) {
        0..=3 => ArrayForm::Disc,
        4..=6 => ArrayForm::BoundaryPanel,
        _ => ArrayForm::Linear,
    };
    let x = r.random_range(match (form, overhead) {
        (ArrayForm::Linear, true) => 0.38..0.73,
        (ArrayForm::Linear, false) => 0.21..0.39,
        (_, true) => 0.235..0.425,
        (_, false) => 0.113..0.235,
    });
    let depth = x * match form {
        ArrayForm::Disc => 1.,
        ArrayForm::BoundaryPanel => r.random_range(0.77..1.),
        ArrayForm::Linear => r.random_range(0.22..0.39),
    };
    let h = if overhead && form != ArrayForm::BoundaryPanel {
        r.random_range(0.11..0.32)
    } else if overhead {
        r.random_range(0.04..0.075)
    } else {
        r.random_range(0.025..0.053)
    };
    (form, Vec3::new(x, h, depth))
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Array {
    pub form: ArrayForm,
    pub facing: Surface,
    pub grille_slot: usize,
    pub rim_fraction: f32,
    pub mute_side: f32,
    pub corner_exponent: f32,
}

impl Array {
    pub fn fit(o: &IndoorObject) -> Self {
        let form = stock(o.kind, o.seed).0;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"ArrayRim"));
        let mut f = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"ArrayTex"),
        );
        let pale = f.random_bool(if o.kind == ObjectKind::CeilingMicrophoneArray {
            0.75
        } else {
            0.28
        });
        Self {
            form,
            facing: if f.random_bool(0.49) {
                Surface::Fabric
            } else {
                Surface::Metal
            },
            grille_slot: speaker::grille_slot(pale, f.random_bool(0.5)),
            rim_fraction: r.random_range(0.045..0.135),
            mute_side: if r.random_bool(0.5) { 1. } else { -1. },
            corner_exponent: match form {
                ArrayForm::Disc => 2.,
                ArrayForm::BoundaryPanel => r.random_range(3.8..8.),
                ArrayForm::Linear => r.random_range(2.7..5.5),
            },
        }
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = Array::fit(o);
    if version >= FORMED_HOUSINGS {
        return Construction::sample(o, p).build(a, o, p);
    }
    let s = o.size;
    let ceiling = o.kind == ObjectKind::CeilingMicrophoneArray;
    let case = Housing::for_object(o);
    let shell = a.part(case.surface, &case.case_label(o));
    let half = s.xz() * 0.5;
    let body_h = if ceiling {
        if p.form == ArrayForm::BoundaryPanel {
            s.y * 0.66
        } else {
            (0.29 * s.y).clamp(0.027, 0.055)
        }
    } else {
        s.y * 0.86
    };
    let mut grille = Geometry::default();
    let key_height = if ceiling {
        0.
    } else {
        (s.y * 0.075).min(0.0028)
    };
    let body_h = body_h - key_height;
    let tf = if ceiling {
        Transform::from_xyz(0., body_h, 0.)
            .with_rotation(Quat::from_rotation_x(std::f32::consts::PI))
    } else {
        Transform::from_xyz(0., s.y - body_h - key_height, 0.)
    };
    let lip = p.rim_fraction * half.min_element();
    shell.housing_with_top(
        &mut grille,
        &[
            (0., half * 0.84),
            (body_h * 0.14, half * 0.96),
            (body_h * 0.54, half),
            (body_h * 0.88, half - Vec2::splat(lip * 0.25)),
            (body_h, half - Vec2::splat(lip)),
        ],
        p.corner_exponent,
        tf,
    );
    if ceiling {
        let r = super::super::ceiling_device::mount_radius(s);
        shell.lathe(
            &[(0., s.y * 0.81), (r, s.y * 0.81), (r, s.y), (0., s.y)],
            16,
            Transform::IDENTITY,
        );
        if p.form == ArrayForm::Linear {
            for side in [-1., 1.] {
                shell.rod(
                    Vec3::new(side * s.x * 0.31, body_h * 0.94, 0.),
                    Vec3::new(side * r * 0.65, s.y * 0.82, 0.),
                    0.0025,
                );
            }
        } else {
            shell.rod(
                Vec3::Y * body_h * 0.94,
                Vec3::Y * s.y * 0.82,
                r * if p.form == ArrayForm::Disc {
                    0.29
                } else {
                    0.85
                },
            );
        }
    } else {
        // The anti-slip foot defines the exact contact plane. The upper grille
        // and the case meet at an edge, even on the very shallow boundary pods.
        let pad = a.part(Surface::Rubber, o.kind.class_name());
        pad.housing(
            &[(0., half * 0.71), (s.y * 0.16, half * 0.77)],
            p.corner_exponent,
            Transform::IDENTITY,
        );
        let key_radius = (s.z * 0.081).clamp(0.006, 0.013);
        let key = Transform::from_xyz(p.mute_side * s.x * 0.265, s.y - key_height, 0.);
        pad.lathe(
            &[
                (key_radius, -0.0002),
                (key_radius, key_height * 0.44),
                (0.84 * key_radius, key_height),
                (0., key_height),
            ],
            16,
            key,
        );
        // A short recessed-looking status window sits on the perimeter of the
        // rubber mute control. Both are opaque in the aligned depth target.
        let window = a.part(
            Surface::Plastic,
            &format!("{}#finish{}", o.kind.class_name(), LidStock::Lens.slot()),
        );
        window.small_ellipsoid(
            Vec3::new(key_radius * 0.58, key_height * 0.36, key_radius * 0.14),
            Transform::from_xyz(
                key.translation.x,
                s.y - key_height * 0.96,
                key_radius * 1.55,
            ),
        );
    }
    a.part(
        p.facing,
        &format!("{}#finish{}#uv_local", o.kind.class_name(), p.grille_slot),
    )
    .append(grille);
}
