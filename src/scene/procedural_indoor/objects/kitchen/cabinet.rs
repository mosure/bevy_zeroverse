//! Panel construction with visible interiors; glazed leaves contain real apertures.
use super::*;
pub(super) mod fronts;
pub(super) use fronts::front_panel;

pub(crate) fn shell(
    a: &mut Assembly,
    size: Vec3,
    bottom: f32,
    z: f32,
    finish: Surface,
    label: &str,
) {
    open_shell(a, size, bottom, z, finish, label);
    let t = 0.018_f32.min(size.min_element() * 0.08);
    a.box_part(
        finish,
        label,
        Vec3::new(0., bottom + size.y - t * 0.5, z),
        Vec3::new(size.x - 2. * t, t, size.z),
        0.002,
    );
}

/// Sink bases must leave the basin aperture open all the way into the cabinet.
/// Returns the inner face of the backboard, in local Z.
pub(super) fn open_shell(
    a: &mut Assembly,
    size: Vec3,
    bottom: f32,
    z: f32,
    finish: Surface,
    label: &str,
) -> f32 {
    let t = 0.018_f32.min(size.min_element() * 0.08);
    let h = size.y;
    for x in [-1., 1.] {
        a.box_part(
            finish,
            label,
            Vec3::new(x * (size.x - t) * 0.5, bottom + h * 0.5, z),
            Vec3::new(t, h, size.z),
            0.003,
        );
    }
    a.box_part(
        finish,
        label,
        Vec3::new(0., bottom + t * 0.5, z),
        Vec3::new(size.x - 2. * t, t, size.z),
        0.002,
    );
    a.box_part(
        finish,
        label,
        Vec3::new(0., bottom + h * 0.5, z - size.z * 0.5 + t * 0.5),
        Vec3::new(size.x - 2. * t, h - 2. * t, t),
        0.001,
    );
    z - size.z * 0.5 + t
}

pub(super) fn panel(
    a: &mut Assembly,
    size: Vec2,
    tf: Transform,
    finish: Surface,
    label: &str,
    glass: bool,
) {
    panel_with_back(a, size, tf, finish, finish, label, glass);
}

pub(super) fn panel_with_back(
    a: &mut Assembly,
    size: Vec2,
    tf: Transform,
    front: Surface,
    back: Surface,
    label: &str,
    glass: bool,
) {
    let t = 0.022;
    let mut stock = |center: Vec3, dimensions: Vec3| {
        if front == back {
            box_at(a, front, label, center, dimensions, tf);
            return;
        }
        let at = Transform::from_translation(tf.transform_point(center)).with_rotation(tf.rotation);
        let bevel = dimensions.min_element().min(0.008) * 0.20;
        a.part(front, label)
            .cuboid_faces(dimensions, bevel, at, |n| n != Vec3::NEG_Z);
        a.part(back, label)
            .cuboid_faces(dimensions, bevel, at, |n| n == Vec3::NEG_Z);
    };
    if glass {
        let edge = (size.min_element() * 0.12).clamp(0.018, 0.045);
        for x in [-1., 1.] {
            stock(
                Vec3::new(x * (size.x - edge) * 0.5, 0., 0.),
                Vec3::new(edge, size.y, t),
            );
        }
        for y in [-1., 1.] {
            stock(
                Vec3::new(0., y * (size.y - edge) * 0.5, 0.),
                Vec3::new(size.x - 2. * edge, edge, t),
            );
        }
        box_at(
            a,
            Surface::GlassInterior,
            label,
            Vec3::ZERO,
            Vec3::new(
                size.x - 2. * edge - 0.002,
                size.y - 2. * edge - 0.002,
                0.004,
            ),
            tf,
        );
    } else {
        stock(Vec3::ZERO, Vec3::new(size.x, size.y, t));
        // A raised centre field leaves a real reveal, without coincident faces.
        box_at(
            a,
            front,
            label,
            Vec3::new(0., 0., 0.013),
            Vec3::new(size.x * 0.79, size.y * 0.83, 0.004),
            tf,
        );
    }
}

/// Fill a built-in appliance surround around door apertures. Disjoint cells
/// avoid the hidden solid facade and coincident overlaid panels of a box model.
pub(super) fn aperture_front(
    a: &mut Assembly,
    surface: Surface,
    label: &str,
    bounds: [Vec2; 2],
    apertures: &[[Vec2; 2]],
    z: f32,
) {
    let [lo, hi] = bounds;
    let mut xs = vec![lo.x, hi.x];
    let mut ys = vec![lo.y, hi.y];
    for [a, b] in apertures {
        xs.extend([a.x.clamp(lo.x, hi.x), b.x.clamp(lo.x, hi.x)]);
        ys.extend([a.y.clamp(lo.y, hi.y), b.y.clamp(lo.y, hi.y)]);
    }
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    ys.sort_by(f32::total_cmp);
    ys.dedup();
    for x in xs.windows(2) {
        for y in ys.windows(2) {
            let c = Vec2::new((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5);
            if apertures
                .iter()
                .any(|[a, b]| c.cmpge(*a).all() && c.cmple(*b).all())
            {
                continue;
            }
            if x[1] - x[0] < 0.001 || y[1] - y[0] < 0.001 {
                continue;
            }
            a.box_part(
                surface,
                label,
                Vec3::new(c.x, c.y, z),
                Vec3::new(x[1] - x[0], y[1] - y[0], 0.022),
                0.0005,
            );
        }
    }
}
pub(super) const PULL_RADIUS: f32 = 0.005;
const PULL_Z: f32 = 0.036;

pub(super) fn bar_half_span(style: u8) -> f32 {
    if style == 2 {
        0.033
    } else {
        0.055
    }
}

pub(super) fn drawer_pitch(o: &IndoorObject, p: &KitchenProgram) -> f32 {
    let toe = (o.size.y * 0.08).min(0.11);
    (o.size.y - toe - 0.06) / p.shelves as f32
}
pub(super) fn handle(
    a: &mut Assembly,
    tf: Transform,
    x: f32,
    y: f32,
    p: &KitchenProgram,
    horizontal: bool,
    label: &str,
) {
    let style = p.handles;
    let label = if label == "cabinet" {
        "cabinet_hardware"
    } else {
        label
    };
    let s = p.hardware;
    if style == 4 {
        return;
    }
    if style == 3 {
        box_at(
            a,
            Surface::Metal,
            label,
            Vec3::new(x, y, 0.019),
            Vec3::new(
                if horizontal { 0.11 } else { 0.024 },
                if horizontal { 0.024 } else { 0.11 },
                0.012,
            ),
            tf,
        );
    } else if style == 1 {
        // A turned knob has a supported neck, unlike a floating ellipsoid.
        // Six profile spans also cost less than a full sphere per tiny handle.
        a.part(s, label).lathe(
            &[
                (0., 0.),
                (0.005, 0.),
                (0.005, 0.008),
                (0.010, 0.014),
                (0.012, 0.022),
                (0.009, 0.030),
                (0., 0.034),
            ],
            16,
            tf.mul_transform(
                Transform::from_xyz(x, y, 0.011).with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
            ),
        );
    } else {
        let delta = if horizontal { Vec3::X } else { Vec3::Y } * bar_half_span(style);
        let c = Vec3::new(x, y, PULL_Z);
        pipe(
            a,
            s,
            label,
            &[
                tf.transform_point(c - delta - Vec3::Z * 0.018),
                tf.transform_point(c - delta),
                tf.transform_point(c + delta),
                tf.transform_point(c + delta - Vec3::Z * 0.018),
            ],
            PULL_RADIUS,
        );
    }
}
pub(super) fn doors(
    a: &mut Assembly,
    width: f32,
    bottom: f32,
    height: f32,
    front: Vec2,
    p: &KitchenProgram,
    version: u32,
) {
    let label = "cabinet";
    if p.door_style == 2 {
        return;
    }
    let sliding = p.cabinet_motion == 1;
    let lift = p.cabinet_motion == 2 && bottom > 1.0;
    let count = if sliding {
        2
    } else if lift {
        1
    } else if p.paired {
        2
    } else {
        1
    };
    let leaf = (width - 0.045) / count as f32;
    for i in 0..count {
        let side = if i == 0 { -1. } else { 1. };
        let tf = if sliding {
            let x = (i as f32 - 0.5) * leaf
                + if i == 0 {
                    leaf * p.opening_radians / 1.35
                } else {
                    0.
                };
            Transform::from_xyz(
                front.x + x,
                bottom + height * 0.5,
                front.y + 0.014 + i as f32 * 0.035,
            )
        } else if lift {
            let q = Quat::from_rotation_x(-p.opening_radians);
            Transform::from_translation(
                Vec3::new(front.x, bottom + height - 0.022, front.y + 0.014)
                    + q * Vec3::NEG_Y * (height - 0.045) * 0.5,
            )
            .with_rotation(q)
        } else {
            let hinge = Vec3::new(
                front.x + side * (width * 0.5 - 0.022),
                bottom + height * 0.5,
                front.y + 0.014,
            );
            let q = Quat::from_rotation_y(side * p.opening_radians);
            Transform::from_translation(hinge + q * Vec3::new(-side * leaf * 0.5, 0., 0.))
                .with_rotation(q)
        };
        use super::super::super::motion::{construction as motion, MotionKind};
        let seed = (width.to_bits() as u64) ^ ((bottom.to_bits() as u64) << 32) ^ i as u64;
        let moving = a.motion_selected(MotionKind::Cabinet, seed);
        let mut part = Assembly::default();
        let dest = if moving { &mut part } else { &mut *a };
        let panel_size = Vec2::new(leaf - 0.005, height - if lift { 0.045 } else { 0.006 });
        front_panel(dest, panel_size, tf, p, version);
        let pull = fronts::edge_pull(panel_size, p, side, lift);
        let mut hardware = Assembly::default();
        if sliding {
            // Bypass doors use thin pulls on the same 22 mm frame, never a
            // raised knob or a pull floating over the recessed field/glass.
            if p.handles != 4 {
                let framed = p.door_style == 1 || p.front_profile != 0;
                let width = if framed {
                    p.front.frame_widths(panel_size).x * 0.70
                } else {
                    0.026
                };
                box_at(
                    &mut hardware,
                    p.hardware,
                    "cabinet_hardware",
                    Vec3::new(pull.x, pull.y, 0.012),
                    Vec3::new(width, 0.11, 0.002),
                    tf,
                );
                box_at(
                    &mut hardware,
                    Surface::Ink,
                    "cabinet_hardware",
                    Vec3::new(pull.x, pull.y, 0.0133),
                    Vec3::new(width * 0.62, 0.087, 0.0004),
                    tf,
                );
            }
        } else {
            handle(&mut hardware, tf, pull.x, pull.y, p, lift, label);
        }
        for ((surface, label), g) in hardware.parts {
            dest.part(if sliding { surface } else { p.hardware }, &label)
                .append(g);
        }
        // Visible hinge barrels only on hinged fronts; short cylinders have
        // finite thickness and stay attached when the leaf is open.
        if !sliding && !lift {
            for y in [-0.32, 0.32] {
                dest.part(p.hardware, "cabinet_hardware").cylinder(
                    0.005,
                    0.035,
                    Transform::from_translation(tf.transform_point(Vec3::new(
                        side * leaf * 0.5,
                        y * height,
                        -0.008,
                    )))
                    .with_rotation(tf.rotation),
                );
            }
        }
        if moving {
            let end = motion::endpoint(seed, p.opening_radians, 1.35);
            let delta = end - p.opening_radians;
            let (pivot, axis, angle, translation) = if sliding {
                (
                    Vec3::ZERO,
                    Vec3::Y,
                    0.,
                    Vec3::X * if i == 0 { leaf * delta / 1.35 } else { 0. },
                )
            } else if lift {
                (
                    Vec3::new(front.x, bottom + height - 0.022, front.y + 0.014),
                    Vec3::X,
                    -delta,
                    Vec3::ZERO,
                )
            } else {
                (
                    Vec3::new(
                        front.x + side * (width * 0.5 - 0.022),
                        bottom + height * 0.5,
                        front.y + 0.014,
                    ),
                    Vec3::Y,
                    side * delta,
                    Vec3::ZERO,
                )
            };
            if angle.abs() + translation.length() > 1e-5 {
                let mut joint =
                    motion::rigid(MotionKind::Cabinet, seed, pivot, axis, angle, translation);
                joint.frame = tf;
                a.articulated(part, joint);
            } else {
                a.append_assembly(part);
            }
        }
    }
}

/// Open-topped drawer box, inset from its front's edges and attached to the
/// back face. Geometry exists in static builds too, avoiding hollow facades.
pub(crate) fn drawer_tray(
    a: &mut Assembly,
    width: f32,
    height: f32,
    depth: f32,
    tf: Transform,
    label: &str,
) {
    let w = width - 0.060;
    let d = depth * 0.75;
    let h = height * 0.62;
    let board = 0.012_f32.min(height * 0.12);
    let y = -height * 0.5 + (height * 0.16).clamp(0.006, 0.025);
    let z = -0.011 - d * 0.5;
    // Extruded, chamfered sheet goods need 32 triangles rather than a full
    // rounded cuboid's 108. Keep real thickness and edge highlights within
    // the existing island mesh budget even with complete drawer interiors.
    let mut panel = |center: Vec3, extent: Vec2, thickness: f32, rotation: Quat| {
        let h = extent * 0.5;
        a.part(Surface::WoodEdge, label).profile_slab(
            &[
                Vec2::new(-h.x, -h.y),
                Vec2::new(h.x, -h.y),
                Vec2::new(h.x, h.y),
                Vec2::new(-h.x, h.y),
            ],
            thickness,
            thickness.min(0.008) * 0.20,
            tf.mul_transform(Transform::from_translation(center).with_rotation(rotation)),
        );
    };
    panel(Vec3::new(0., y, z), Vec2::new(w, d), board, Quat::IDENTITY);
    for side in [-1., 1.] {
        panel(
            Vec3::new(side * (w - 0.012) * 0.5, y + board * 0.5 + h * 0.5, z),
            Vec2::new(h, d),
            0.012,
            Quat::from_rotation_z(FRAC_PI_2),
        );
    }
    panel(
        Vec3::new(0., y + board * 0.5 + h * 0.5, z - d * 0.5 + 0.006),
        Vec2::new(w - 0.024, h),
        0.012,
        Quat::from_rotation_x(-FRAC_PI_2),
    );
}

/// The catalogue can enumerate shelf finishes before building the shell.
/// Both paths need the same toe kick, side clearances and bearing planes.
pub(super) fn case_size(o: &IndoorObject, depth: f32) -> (Vec3, f32) {
    let toe = (o.size.y * 0.08).min(0.11);
    (Vec3::new(o.size.x - 0.012, o.size.y - toe, depth), toe)
}

pub(super) fn levels(bottom: f32, h: f32, count: u32) -> impl Iterator<Item = (u32, f32)> {
    (0..count).map(move |i| (i, bottom + 0.018 + i as f32 * (h - 0.05) / count as f32))
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &KitchenProgram, version: u32) {
    let (d, z) = body(o, p);
    let (size, toe) = case_size(o, d);
    let w = size.x;
    let h = o.size.y;
    a.box_part(
        Surface::Rubber,
        "cabinet",
        Vec3::new(0., toe * 0.5, z - 0.025),
        Vec3::new(w - 0.07, toe, d - 0.06),
        0.004,
    );
    if o.kind == ObjectKind::KitchenCounter {
        let slab = worktop::RUN_THICKNESS;
        shell(
            a,
            Vec3::new(w, h - slab - toe, d),
            toe,
            z,
            p.finish,
            "cabinet",
        );
        worktop::solid(
            a,
            o,
            p.top,
            Vec3::new(0., h - slab * 0.5, z),
            Vec3::new(o.size.x, slab, d + 0.012),
            0.004,
            h,
        );
        let front = z + d * 0.5;
        if p.counter_doors {
            shelves(a, o, p, Vec3::new(w, h - toe - 0.04, d), toe, z, version);
            doors(a, w, toe, h - toe - 0.045, Vec2::new(0., front), p, version);
            return;
        }
        let rows = p.shelves;
        for row in 0..rows {
            let rh = drawer_pitch(o, p);
            let tf = Transform::from_xyz(0., toe + rh * (row as f32 + 0.5), front + 0.014);
            use super::super::super::motion::{construction as motion, MotionKind};
            let seed = o.seed ^ row as u64 ^ 0x44524157;
            motion::hinged(
                a,
                MotionKind::Cabinet,
                seed,
                || {
                    motion::rigid(
                        MotionKind::Cabinet,
                        seed,
                        Vec3::ZERO,
                        Vec3::Y,
                        0.,
                        Vec3::Z * d * 0.65,
                    )
                },
                |a| {
                    front_panel(a, Vec2::new(w - 0.014, rh - 0.006), tf, p, version);
                    drawer_tray(a, w - 0.014, rh - 0.006, d, tf, "cabinet");
                    let pull = fronts::top_pull(Vec2::new(w - 0.014, rh - 0.006), p);
                    handle(a, tf, pull.x, pull.y, p, true, "cabinet");
                    if row + 1 == rows && supplies::towels::has_drying_towel(o, p) {
                        let bar = tf.transform_point(Vec3::new(pull.x, pull.y, PULL_Z));
                        if version >= supplies::towels::VERSION {
                            supplies::towels::Drape::sample(o, p, rh).build(a, bar, o.size.z * 0.5);
                        } else {
                            let width = if p.handles == 2 { 0.058 } else { 0.095 };
                            props::legacy_hanging_towel(a, bar, width, rh * 0.80);
                        }
                    }
                },
            );
        }
        return;
    }
    if o.kind == ObjectKind::KitchenCupboard {
        // A fitted dresser: supported base run, backsplash, and mounted upper cabinet.
        let case_top = h * 0.425;
        let slab = worktop::CUPBOARD_THICKNESS;
        let work_surface = case_top + slab;
        shell(
            a,
            Vec3::new(w, case_top - toe, d),
            toe,
            z,
            p.finish,
            "cabinet",
        );
        worktop::solid(
            a,
            o,
            p.top,
            Vec3::new(0., case_top + slab * 0.5, z),
            Vec3::new(w, slab, d),
            0.003,
            work_surface,
        );
        doors(
            a,
            w,
            toe,
            case_top - toe - 0.02,
            Vec2::new(0., z + d * 0.5),
            p,
            version,
        );
        let upper = h * p.upper_bottom_fraction;
        let ud = d * p.upper_depth_fraction;
        let uz = z - d * 0.5 + ud * 0.5;
        a.box_part(
            Surface::Ceramic,
            "cabinet",
            Vec3::new(0., (upper + work_surface) * 0.5, z - d * 0.5 + 0.012),
            Vec3::new(w, upper - work_surface, 0.024),
            0.002,
        );
        let uw = w * p.upper_width_fraction;
        let shift = (w - uw) * p.upper_offset_fraction;
        let mut upper_assembly = Assembly::default();
        shell(
            &mut upper_assembly,
            Vec3::new(uw, h - upper, ud),
            upper,
            uz,
            p.finish,
            "cabinet",
        );
        shelves(
            &mut upper_assembly,
            o,
            p,
            Vec3::new(uw, h - upper, ud),
            upper,
            uz,
            version,
        );
        for ((surface, label), mut g) in upper_assembly.parts {
            for v in &mut g.positions {
                v[0] += shift;
            }
            a.part(surface, &label).append(g);
        }
        // Build the leaves at their installed offset on the parent: the rigid
        // hinge, handle and swept bounds must all share the actual hinge frame.
        doors(
            a,
            uw,
            upper,
            h - upper,
            Vec2::new(shift, uz + ud * 0.5),
            p,
            version,
        );
    } else {
        shell(a, size, toe, z, p.finish, "cabinet");
        shelves(a, o, p, size, toe, z, version);
        doors(a, w, toe, h - toe, Vec2::new(0., z + d * 0.5), p, version);
    }
}
fn shelves(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &KitchenProgram,
    size: Vec3,
    bottom: f32,
    z: f32,
    version: u32,
) {
    let Vec3 { x: w, y: h, z: d } = size;
    for (level, y) in levels(bottom, h, p.shelves) {
        if level > 0 {
            a.box_part(
                p.finish,
                "cabinet",
                Vec3::new(0., y - 0.008, z),
                Vec3::new(w - 0.04, 0.016, d - 0.025),
                0.001,
            );
        }
        if p.contents {
            let items = contents::case_shelf(o, level, size, y, z, p.shelves, version);
            contents::build(a, &items, version);
        }
    }
}
