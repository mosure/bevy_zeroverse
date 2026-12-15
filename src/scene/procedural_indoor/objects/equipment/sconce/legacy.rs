//! Geometry retained for replay of rooms generated before the fitted lamp.
use super::*;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject) {
    let p = parameters(o);
    let mut product = Assembly::default();
    build_product(&mut product, o, &p);
    super::super::public::append_at(
        a,
        product,
        Transform::from_translation(p.mount_translation).with_rotation(p.mount_rotation),
    );
}

fn build_product(a: &mut Assembly, o: &IndoorObject, p: &SconceProgram) {
    let label = o.kind.class_name();
    let rear = -o.size.z * 0.5;
    let plate_center = Vec3::new(0., p.product_height * 0.5, rear + p.plate_thickness * 0.5);
    if p.plate_round {
        // Cylinder axis is local Y; transform into a vertical oval wall plate.
        a.part(p.shade.trim, label).cylinder(
            0.5,
            p.plate_thickness,
            Transform::from_translation(plate_center)
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2))
                .with_scale(Vec3::new(p.plate_span.x, 1., p.plate_span.y)),
        );
    } else {
        a.box_part(
            p.shade.trim,
            label,
            plate_center,
            Vec3::new(p.plate_span.x, p.plate_span.y, p.plate_thickness),
            p.plate_thickness * 0.24,
        );
    }
    let top = p.head_bottom + Vec3::Y * p.head_height;
    let start = Vec3::new(
        0.,
        plate_center.y,
        rear + p.plate_thickness + p.arm_radius * 0.8,
    );
    let high = top.y.max(start.y) + p.arm_radius * 2.;
    let elbow = Vec3::new(
        if p.arm_style == 2 { top.x } else { 0. },
        high,
        if p.arm_style == 0 {
            top.z
        } else {
            start.z + o.size.z * 0.13
        },
    );
    for (from, to) in [
        (start, elbow),
        (elbow, Vec3::new(top.x, high, top.z)),
        (Vec3::new(top.x, high, top.z), top),
    ] {
        if from.distance_squared(to) > 1e-10 {
            a.part(p.shade.trim, label).rod(from, to, p.arm_radius);
        }
    }
    // Build shared shade geometry in an elliptical local frame. Correct the
    // normals with inverse scale; metric UVs use the mean perimeter stretch.
    let radius = p.head_span.y * 0.5;
    let mut shade = Assembly::default();
    luminaires::shade(
        &mut shade,
        label,
        &p.shade,
        Vec3::ZERO,
        radius,
        p.head_height,
        p.taper,
    );
    let scale = Vec3::new(p.head_span.x / p.head_span.y, 1., 1.);
    for ((surface, l), mut g) in shade.parts {
        for point in &mut g.positions {
            *point = (Vec3::from_array(*point) * scale + p.head_bottom).to_array();
        }
        for n in &mut g.normals {
            *n = (Vec3::from_array(*n) / scale).normalize().to_array();
        }
        for uv in &mut g.uvs {
            uv[0] *= (scale.x + 1.) * 0.5;
        }
        a.part(surface, &l).append(g);
    }
    // Cross supports physically connect the arm/socket to the upper shade rim.
    let taper = if matches!(p.shade.shape, 1 | 3) {
        p.taper.max(0.88)
    } else {
        p.taper
    };
    // The spoke ends must enter the actual rim wall, including when the shade
    // is shallow/elliptical. Oversized spokes stopped short of that inner edge.
    let wall = (radius * 0.018).clamp(0.001, 0.004);
    let rib = p.arm_radius.min(wall * 0.40 * scale.x.min(1.));
    for side in [-1., 1.] {
        a.part(p.shade.trim, label).rod(
            top - Vec3::Y * rib,
            top + Vec3::new(side * (p.head_span.x * 0.5 * taper - rib), -rib, 0.),
            rib,
        );
    }
    a.part(Surface::Light, label).cylinder(
        p.diffuser_radius,
        p.diffuser_thickness,
        Transform::from_translation(p.head_bottom + Vec3::Y * p.diffuser_thickness * 0.5),
    );
    for direction in [
        Vec3::X * (p.head_span.x * 0.5 - rib),
        Vec3::Z * (radius - rib),
    ] {
        a.part(p.shade.trim, label).rod(
            p.head_bottom - direction + Vec3::Y * rib,
            p.head_bottom + direction + Vec3::Y * rib,
            rib,
        );
    }
    let bulb_radius = (p.head_height * 0.14).min(p.head_span.min_element() * 0.17);
    let bulb_center = p.head_bottom + Vec3::Y * p.head_height * 0.52;
    let mut bulb = Assembly::default();
    luminaires::bulb(&mut bulb, label, &p.shade, Vec3::ZERO, bulb_radius);
    super::super::public::append_at(
        a,
        bulb,
        Transform::from_translation(bulb_center).with_rotation(Quat::from_rotation_x(PI)),
    );
    a.part(p.shade.trim, label).rod(
        top,
        bulb_center
            + Vec3::Y * (luminaires::bulb_radii(&p.shade, bulb_radius).y + bulb_radius * 0.25),
        rib,
    );
}
