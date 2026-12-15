//! Static recliner construction with connected back hinges and footrest links.
//! The full posed footprint is reserved before placement, not extended afterward.
use super::*;
use crate::scene::procedural_indoor::geometry::CushionProfile;

pub fn selected(seed: u64) -> bool {
    stream(seed, 6439).random_bool(0.40)
}

fn trim(p: &SofaProgram) -> Option<&tailoring::ReclinerTrim> {
    p.tailoring.as_ref()?.recliner_trim.as_ref()
}

pub(super) fn base_depth(p: &SofaProgram) -> f32 {
    trim(p).map_or(0.49, |t| t.seat_depth_m) + 0.08
}

// Hold the rear bearing under the hinge as the usable seat depth changes.
fn seat_center(back_z: f32, p: &SofaProgram) -> f32 {
    trim(p).map_or(back_z - 0.19, |t| back_z + 0.055 - 0.5 * t.seat_depth_m)
}

fn back_dimensions(o: &IndoorObject, p: &SofaProgram) -> (f32, f32, f32) {
    let height = (o.size.y - p.seat_height - 0.06).min(0.72);
    let angle = 0.10 + p.recliner_extension * 0.46;
    let back_z = 0.22_f32.min(o.size.z * 0.5 - 0.12 - height * angle.sin());
    (height, angle, back_z)
}

pub(super) fn base_center_z(o: &IndoorObject, p: &SofaProgram) -> f32 {
    seat_center(back_dimensions(o, p).2, p) + 0.015
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &SofaProgram) {
    let label = o.kind.class_name();
    let width = o.size.x - p.arm_width * 2.;
    let (height, angle, back_z) = back_dimensions(o, p);
    let seat_z = seat_center(back_z, p);
    let cut = trim(p);
    let seat_depth = cut.map_or(0.49, |t| t.seat_depth_m);
    let base_top = p.seat_height - p.cushion;
    foundation::Foundation::new(o, p, &[width]).build(a, o, p);
    p.pad(
        a.part(p.upholstery, label),
        o,
        Vec3::new(width - 0.012, p.cushion, seat_depth),
        CushionProfile {
            roundness: 4.0,
            crown: p.cushion_crown,
            dish: p.cushion_dish_m,
        },
        Transform::from_xyz(0., p.seat_height - p.cushion * 0.5, seat_z),
    );
    let pivot = Vec3::new(0., p.seat_height - 0.025, back_z);
    let tf = Transform::from_translation(pivot).with_rotation(Quat::from_rotation_x(angle));
    back(a, o, p, width, height, tf);
    let foot_angle = 1.20 * (1. - p.recliner_extension);
    let foot_pivot = Vec3::new(0., p.seat_height - 0.05, seat_z - seat_depth * 0.5);
    let length = (0.32 + p.recliner_extension * 0.10)
        .min((o.size.z * 0.5 + foot_pivot.z - 0.055) / foot_angle.cos().max(0.10))
        .max(0.16);
    let along = Vec3::new(0., -foot_angle.sin(), -foot_angle.cos());
    let foot_center = foot_pivot + along * length * 0.5;
    let foot_tf = |distance| {
        Transform::from_translation(foot_pivot + along * distance)
            .with_rotation(Quat::from_rotation_x(-foot_angle))
    };
    let profile = CushionProfile {
        roundness: 3.8,
        crown: 3.,
        dish: 0.,
    };
    let split = cut.is_some_and(|t| t.split_footrest);
    if split {
        let calf = length * (0.55 + 0.20 * p.back_division);
        p.pad(
            a.part(p.upholstery, label),
            o,
            Vec3::new(width * 0.90, 0.075, calf - 0.004),
            profile,
            foot_tf(calf * 0.5),
        );
        p.pad(
            a.part(p.case_cover(), label),
            o,
            Vec3::new(width * 0.78, 0.064, length - calf - 0.004),
            profile,
            foot_tf((length + calf) * 0.5),
        );
    } else {
        p.pad(
            a.part(p.upholstery, label),
            o,
            Vec3::new(width * 0.88, 0.075, length),
            profile,
            Transform::from_translation(foot_center)
                .with_rotation(Quat::from_rotation_x(-foot_angle)),
        );
    }
    for side in [-1., 1.] {
        let x = side * width * 0.35;
        a.part(Surface::Metal, label).rod(
            Vec3::new(x, base_top - 0.025, seat_z),
            Vec3::new(x, pivot.y, back_z),
            0.013,
        );
        for (offset, drop) in [(0., 0.045), (0.025, 0.070)] {
            a.part(Surface::Metal, label).rod(
                Vec3::new(x + side * offset, base_top - drop, seat_z - 0.05),
                (foot_center + along * length * 0.22).with_x(x + side * offset) - Vec3::Y * 0.032,
                0.009,
            );
        }
        if split {
            // The toe and calf pads share a pair of continuous backplates.
            let under = foot_tf(0.).rotation * (Vec3::NEG_Y * 0.025);
            a.part(Surface::Metal, label).rod(
                (foot_pivot + along * length * 0.22).with_x(x) + under,
                (foot_pivot + along * length * 0.87).with_x(x) + under,
                0.011,
            );
        }
        if let Some(t) = cut {
            if t.control_left == (side < 0.) {
                arm_control(a, o, p, side, seat_z, t.powered_control);
            }
            continue;
        }
        let arm_x = side * (o.size.x - p.arm_width) * 0.5;
        // Lever is recessed inside the reserved outer arm width.
        a.part(Surface::Metal, label).rod(
            Vec3::new(arm_x, base_top, seat_z - 0.16),
            Vec3::new(arm_x, base_top + 0.09, seat_z - 0.21),
            0.008,
        );
        a.box_part(
            Surface::Plastic,
            label,
            Vec3::new(arm_x, base_top + 0.09, seat_z - 0.21),
            Vec3::new(0.035, 0.025, 0.055),
            0.008,
        );
    }
    let mut compact = o.clone();
    compact.size.z = seat_depth + 0.12;
    let mut arms = Assembly::default();
    structure::arms(&mut arms, &compact, p, compact.size.z);
    for ((surface, label), mut g) in arms.parts {
        for v in &mut g.positions {
            v[2] += seat_z + 0.025;
        }
        a.part(surface, &label).append(g);
    }
}

fn back(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &SofaProgram,
    width: f32,
    height: f32,
    tf: Transform,
) {
    let label = o.kind.class_name();
    let cut = trim(p);
    // The upholstered back case follows the shoulder line and supports each pad.
    let (case, shell) = if let Some(t) = cut {
        let taper = match t.back {
            tailoring::ReclinerBack::Waterfall => 0.14,
            tailoring::ReclinerBack::LumbarSplit => 0.07,
            tailoring::ReclinerBack::Headrest => 0.23,
        };
        (p.case_cover(), [0.023, taper, 0., 0.031, 0.018, 0.045])
    } else {
        (Surface::Plastic, [0.025, 0.08, 0., 0.028, 0.014, 0.04])
    };
    a.part(case, label)
        .chair_back_contour(width, height, shell, tf);
    if let Some(t) = cut {
        // Broad lower panels wrap the lumbar shell. A fitted headrest tapers
        // toward the neck. The lengths partition one back on a common hinge.
        use tailoring::ReclinerBack::*;
        let split = p.back_division;
        let head = (split * 0.58).clamp(0.19, 0.29);
        let ends: &[f32] = match t.back {
            Waterfall => &[1.],
            LumbarSplit => &[split, 1.],
            Headrest => &[split, 1. - head, 1.],
        };
        let mut previous = 0.;
        for &end in ends {
            let head_pad = t.back == Headrest && end == 1.;
            let taper = if head_pad { 0.80 } else { 0.98 };
            let thickness = if head_pad {
                0.16
            } else {
                p.back_padding_m.clamp(0.10, 0.17)
            };
            let mid = (end + previous) * height * 0.5;
            p.pad(
                a.part(
                    if head_pad {
                        p.case_cover()
                    } else {
                        p.upholstery
                    },
                    label,
                ),
                o,
                Vec3::new(width * taper, thickness, height * (end - previous) - 0.008),
                CushionProfile {
                    roundness: if head_pad { 2.5 } else { p.arm_roundness },
                    crown: p.cushion_crown,
                    dish: 0.,
                },
                Transform::from_translation(tf.transform_point(Vec3::new(
                    0.,
                    mid,
                    0.009 - 0.32 * thickness,
                )))
                .with_rotation(tf.rotation * Quat::from_rotation_x(-FRAC_PI_2)),
            );
            previous = end;
        }
    } else {
        for (y, h) in [
            (height * 0.23, height * 0.43),
            (height * 0.73, height * 0.51),
        ] {
            p.pad(
                a.part(p.upholstery, label),
                o,
                Vec3::new(width - 0.020, 0.12, h),
                CushionProfile {
                    roundness: 3.0,
                    crown: 3.2,
                    dish: 0.,
                },
                Transform::from_translation(tf.transform_point(Vec3::new(0., y, -0.035)))
                    .with_rotation(tf.rotation * Quat::from_rotation_x(-FRAC_PI_2)),
            );
        }
    }
}

/// Fit one reachable control to the outer casing below the arm cap. The
/// control penetrates its mounting face and stays inside the arm silhouette.
fn arm_control(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &SofaProgram,
    side: f32,
    seat_z: f32,
    powered: bool,
) {
    let label = o.kind.class_name();
    let face = o.size.x * 0.5 - 0.11 * p.arm_width;
    let position = |out, y, z| {
        Vec3::new(
            side * (face + out),
            p.seat_height - 0.05 + y,
            seat_z - 0.15 + z,
        )
    };
    a.box_part(
        Surface::Plastic,
        label,
        position(0., 0., 0.),
        Vec3::new(0.005, 0.058, 0.098),
        0.002,
    );
    if powered {
        for z in [-0.022, 0.022] {
            a.box_part(
                Surface::Metal,
                label,
                position(0.0035, 0., z),
                Vec3::new(0.004, 0.022, 0.030),
                0.0018,
            );
        }
    } else {
        a.part(Surface::Metal, label).rod(
            position(0.002, -0.015, 0.028),
            position(0.003, 0.012, -0.028),
            0.0035,
        );
    }
}
