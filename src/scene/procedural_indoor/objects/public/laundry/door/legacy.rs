//! Parked porthole geometry used by archived manifests through generator 333.
use super::*;

pub(in super::super) fn front(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &Pocket,
    tf: Transform,
    steel: &str,
) {
    let c = o.kind.class_name();
    let r = p.radius_m;
    let g = a.part(Surface::Metal, steel);
    g.lathe(
        &[
            (r, 0.),
            (r, 0.019),
            (r * 0.97, 0.029),
            (r * 0.875, 0.032),
            (r * 0.854, 0.026),
        ],
        N,
        tf,
    );
    a.part(Surface::Rubber, c).lathe(
        &[
            (r * 0.854, 0.026),
            (r * 0.82, 0.021),
            (r * 0.795, 0.018),
            (r * 0.785, -0.019),
            (r * 0.798, -0.043),
        ],
        N,
        tf,
    );
    let glass = format!("{c}#finish65");
    // Pressed door glass dishes into the boot. A single optical interface uses
    // the renderer's five-millimetre stock thickness and avoids double refraction.
    a.part(Surface::ContainerGlass, &glass).lathe(
        &[
            (r * 0.795, 0.018),
            (r * 0.74, 0.014),
            (r * 0.63, -0.004),
            (r * 0.49, -0.023),
            (r * 0.29, -0.034),
            (0., -0.036),
        ],
        N,
        tf,
    );
}

pub(in super::super) fn hardware(
    a: &mut Assembly,
    o: &IndoorObject,
    m: &Machine,
    p: &Pocket,
    steel: &str,
) {
    let c = o.kind.class_name();
    let r = p.radius_m;
    let at = |x, y, z| Vec3::new(x, p.center_y_m + y, m.front_z_m + z);
    let sign = if m.hinge_right { 1. } else { -1. };
    for dy in [-0.17, 0.17] {
        a.box_part(
            Surface::Metal,
            steel,
            at(sign * r * 0.974, dy * r, 0.012),
            Vec3::new(0.030, 0.029, 0.028),
            0.003,
        );
    }
    let grip_z = 0.039;
    a.part(Surface::Rubber, c).tube(
        &[
            at(-sign * r * 0.939, -r * 0.30, 0.018),
            at(-sign * r * 0.94, -r * 0.23, grip_z),
            at(-sign * r * 0.94, r * 0.23, grip_z),
            at(-sign * r * 0.939, r * 0.30, 0.018),
        ],
        0.005,
        8,
    );
}
