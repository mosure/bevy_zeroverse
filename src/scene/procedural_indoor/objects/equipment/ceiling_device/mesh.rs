use super::*;

pub(in super::super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let stock = Stock::sample(o.kind, o.seed);
    let case = Housing::for_object(o);
    let s = o.size;
    let d = s.x.min(s.z);
    let shell = a.part(case.surface, &case.case_label(o));
    let mount = mount_radius(s);
    let mut bezel = Geometry::default();
    let mut glass = Geometry::default();
    if version >= FORMED_HOUSINGS && o.kind == ObjectKind::WirelessAccessPoint {
        Cover::sample(o, stock).build(shell, &mut bezel, &mut glass, stock, s);
        return finish(a, o, bezel, glass);
    }
    // The upper straight sleeve seats against plaster or the face of a lay-in tile.
    shell.lathe(
        &[
            (0., s.y * 0.73),
            (mount, s.y * 0.73),
            (mount, s.y),
            (0., s.y),
        ],
        16,
        Transform::IDENTITY,
    );
    match stock.form {
        Form::Disc | Form::Square | Form::Oblong => {
            access_point(shell, &mut bezel, &mut glass, stock, s)
        }
        Form::Dome | Form::Turret => {
            let h = s.y;
            let joint = if stock.form == Form::Dome { 0.53 } else { 0.59 };
            shell.lathe(
                &[
                    (d * 0.30, h * joint),
                    (d * 0.42, h * joint),
                    (d * 0.487, h * 0.65),
                    (d * 0.46, h * 0.75),
                    (d * 0.34, h * 0.845),
                    (0., h * 0.845),
                ],
                24,
                Transform::IDENTITY,
            );
            let direction = stock.forward();
            let (nose, radius) = if stock.form == Form::Dome {
                let r = d * 0.41;
                let y = h * 0.59;
                let drop = h * 0.49;
                glass.lathe(
                    &[
                        (0., y - drop),
                        (r * 0.38, y - drop * 0.92),
                        (r * 0.71, y - drop * 0.70),
                        (r * 0.92, y - drop * 0.38),
                        (r, y),
                    ],
                    24,
                    Transform::IDENTITY,
                );
                let reach = ((direction.z / r).powi(2) + (direction.y / drop).powi(2))
                    .sqrt()
                    .recip();
                (Vec3::Y * y + direction * (reach * 0.99), d * 0.091)
            } else {
                let r = (d * 0.36).min(h * 0.38);
                // At shallow pitch the lower corner of the angled face projects
                // below the nominal ball radius. Keep it inside the mount bounds.
                let center = Vec3::Y * (h * 0.44);
                let tf = Transform::from_translation(center)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Y, direction));
                shell.lathe(
                    &[
                        (0., -r),
                        (r * 0.69, -r * 0.72),
                        (r * 0.94, -r * 0.35),
                        (r, 0.),
                        (r * 0.92, r * 0.39),
                        (r * stock.face_fraction, r * 0.66),
                        (r * 0.49, r * 0.73),
                    ],
                    20,
                    tf,
                );
                (center + direction * (r * 0.73), r * 0.49)
            };
            lens(&mut bezel, &mut glass, nose, direction, radius);
        }
        Form::Bullet => {
            let axis = stock.forward();
            let r = (s.x * 0.44).min(s.y * 0.21).min(s.z * 0.25);
            let length = ((s.z * 0.94 - 2. * r * axis.y.abs()) / axis.z)
                .min((s.y * 0.72 - 2. * r * axis.z) / axis.y.abs());
            let center = Vec3::Y * (length * 0.5 * axis.y.abs() + r * axis.z + s.y * 0.02);
            let socket = center - axis * (0.19 * length);
            shell.rod(Vec3::Y * (s.y * 0.78), socket, r * 0.27);
            shell.small_ellipsoid(Vec3::splat(r * 0.48), Transform::from_translation(socket));
            let tf = Transform::from_translation(center)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, axis));
            let tip = length * 0.45;
            shell.lathe(
                &[
                    (0., -length * 0.5),
                    (r * 0.76, -length * 0.5),
                    (r, -length * 0.39),
                    (r, tip - length * 0.05),
                    (r * 0.89, tip),
                    (r * 0.70, tip),
                ],
                20,
                tf,
            );
            lens(&mut bezel, &mut glass, center + axis * tip, axis, r * 0.70);
        }
    }
    finish(a, o, bezel, glass);
}

fn finish(a: &mut Assembly, o: &IndoorObject, bezel: Geometry, glass: Geometry) {
    let class = o.kind.class_name();
    if !bezel.indices.is_empty() {
        a.part(
            Surface::Plastic,
            &format!("{class}#finish{}", LidStock::Bonded.slot()),
        )
        .append(bezel);
    }
    a.part(
        Surface::Plastic,
        &format!("{class}#finish{}", LidStock::Lens.slot()),
    )
    .append(glass);
}

fn access_point(
    shell: &mut Geometry,
    bezel: &mut Geometry,
    glass: &mut Geometry,
    stock: Stock,
    s: Vec3,
) {
    let d = s.x.min(s.z);
    let h = s.y;
    if stock.form == Form::Disc {
        let radius = d * 0.49;
        let start_radius = if stock.annular_indicator {
            let inner = radius * stock.face_fraction * 0.55;
            let outer = inner + radius * 0.048;
            shell.lathe(
                &[(0., h * 0.045), (inner, h * 0.045)],
                28,
                Transform::IDENTITY,
            );
            glass.lathe(
                &[
                    (inner, h * 0.045),
                    (inner + radius * 0.009, h * 0.025),
                    (outer, h * 0.045),
                ],
                28,
                Transform::IDENTITY,
            );
            outer
        } else {
            0.
        };
        shell.lathe(
            &[
                (start_radius, h * 0.045),
                (radius * stock.face_fraction, h * 0.045),
                (radius * 0.97, h * 0.23),
                (radius, h * 0.47),
                (radius * 0.95, h * 0.69),
                (radius * 0.78, h * 0.77),
                (0., h * 0.77),
            ],
            28,
            Transform::IDENTITY,
        );
    } else {
        // A shallow gasket sits between two separate injection-molded shells.
        let lower = Vec3::new(s.x * 0.97, h * 0.39, s.z * 0.97);
        shell.cuboid(lower, h * 0.18, Transform::from_xyz(0., h * 0.24, 0.));
        bezel.cuboid(
            Vec3::new(s.x * 0.92, h * 0.08, s.z * 0.92),
            h * 0.032,
            Transform::from_xyz(0., h * 0.46, 0.),
        );
        if stock.form == Form::Oblong {
            let count = (s.x / 0.028).round().clamp(4., 8.) as usize;
            for i in 0..count {
                let x = ((i as f32 + 0.5) / count as f32 - 0.5) * s.x * 0.69;
                shell.cuboid(
                    Vec3::new(0.004, h * 0.13, s.z * 0.94),
                    0.,
                    Transform::from_xyz(x, h * 0.47, 0.),
                );
            }
        }
        shell.cuboid(
            Vec3::new(s.x * 0.95, h * 0.36, s.z * 0.95),
            h * 0.16,
            Transform::from_xyz(0., h * 0.65, 0.),
        );
    }
    // A small tinted status window on the downward face, with no point light.
    if !stock.annular_indicator {
        glass.small_ellipsoid(
            Vec3::new(d * 0.082, h * 0.040, d * 0.018),
            Transform::from_xyz(s.x * stock.indicator_offset, h * 0.045, s.z * 0.19),
        );
    }
}

pub(in super::super) fn lens(
    bezel: &mut Geometry,
    glass: &mut Geometry,
    origin: Vec3,
    axis: Vec3,
    r: f32,
) {
    let tf =
        Transform::from_translation(origin).with_rotation(Quat::from_rotation_arc(Vec3::Y, axis));
    bezel.split_lathe(
        glass,
        &[
            (r, 0.),
            (r, r * 0.16),
            (r * 0.69, r * 0.21),
            (r * 0.59, r * 0.11),
            (r * 0.36, r * 0.18),
            (0., r * 0.21),
        ],
        3,
        16,
        tf,
    );
}
