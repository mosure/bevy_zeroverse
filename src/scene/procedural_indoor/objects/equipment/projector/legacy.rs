//! Generator 441 and earlier. Preserve the original part order on replay.
use super::*;

pub(super) fn housing(a: &mut Assembly, p: &ProjectorProgram, l: &str) {
    let s = p.body;
    let half = s.xz() * 0.5;
    a.part(p.housing, l).housing(
        &[
            (p.foot, half * p.taper),
            (p.foot + s.y * 0.18, half),
            (p.foot + s.y * 0.80, half),
            (p.foot + s.y, half * p.taper),
        ],
        p.roundness,
        Transform::IDENTITY,
    );
}

pub(super) fn face(a: &mut Assembly, p: &ProjectorProgram, l: &str) {
    let s = p.body;
    let half = s.xz() * 0.5;
    // Partly recessed barrel follows the curved front; its glass and optical
    // origin share the same coordinates used by layout beam clearance.
    let lens = p.lens();
    let radius = p.lens_radius;
    let length = s.z * 0.09;
    let tf = Transform::from_translation(lens).with_rotation(Quat::from_rotation_x(FRAC_PI_2));
    a.part(Surface::Rubber, l).cylinder(radius, length, tf);
    a.part(Surface::Metal, l)
        .cylinder(radius * 0.82, length + 0.0006, tf);
    a.part(Surface::Ink, l).cylinder(
        radius * 0.72,
        0.001,
        tf.with_translation(lens + Vec3::Z * (length * 0.5 + 0.0005)),
    );
    a.part(Surface::ContainerGlass, l).ellipsoid(
        Vec3::new(radius * 0.68, radius * 0.68, 0.001),
        Transform::from_translation(p.optical_origin() - Vec3::Z * 0.001),
    );
    for i in 0..p.vents {
        let z = s.z * ((i as f32 + 0.5) / p.vents as f32 - 0.5) * 0.54;
        let x = half.x * (1. - (z.abs() / half.y).powf(p.roundness)).powf(1. / p.roundness);
        a.box_part(
            Surface::Ink,
            l,
            Vec3::new(x, p.foot + s.y * 0.50, z),
            Vec3::new(0.0008, s.y * 0.33, (s.z / p.vents as f32 * 0.20).min(0.004)),
            0.0002,
        );
    }
    for i in 0..p.controls {
        a.box_part(
            Surface::Rubber,
            l,
            Vec3::new(
                s.x * ((i as f32 + 0.5) / p.controls as f32 - 0.5) * 0.45,
                p.foot + s.y + 0.0007,
                -s.z * 0.15,
            ),
            Vec3::new(s.x * 0.035, 0.001, s.z * 0.045),
            0.0003,
        );
    }
}
