//! Seat, arm and headrest constructions, fitted to a shared occupant datum.
use super::*;
use crate::scene::procedural_indoor::geometry::CushionProfile;

pub(super) fn seat(a: &mut Assembly, p: &ChairProgram, width: f32, depth: f32, padding: f32) {
    let profile = CushionProfile {
        roundness: p.seat_roundness,
        crown: p.seat_crown,
        dish: p.seat_dish_m,
    };
    let center = Vec3::new(0., p.seat_height_m - padding * 0.5, -0.015);
    let g = a.part(p.seat_surface, "chair");
    if p.seat_style == 2 {
        // Replaceable front bolster, with a real seam and a common support pan.
        let front = depth * p.front_bolster_fraction;
        g.cushion(
            Vec3::new(width, padding, depth - front - 0.003),
            profile,
            Transform::from_translation(center + Vec3::Z * (front + 0.003) * 0.5),
        );
        g.cushion(
            Vec3::new(width, padding * 0.92, front - 0.003),
            CushionProfile {
                roundness: 3.0,
                dish: 0.,
                ..profile
            },
            Transform::from_translation(
                center - Vec3::Z * (depth - front + 0.003) * 0.5 - Vec3::Y * padding * 0.04,
            ),
        );
    } else {
        let first = g.positions.len();
        g.cushion(
            Vec3::new(width, padding, depth),
            profile,
            Transform::from_translation(center),
        );
        if p.seat_style == 1 {
            // Continuous waterfall lip. Inverse-transpose normals follow the
            // same smooth deformation; no displaced surface or duplicate plane.
            for i in first..g.positions.len() {
                let v = Vec3::from_array(g.positions[i]);
                let t = ((center.z - v.z) / depth * 2.).max(0.);
                let slope = if t > 0. {
                    6. * p.waterfall_drop_m * t * t / depth
                } else {
                    0.
                };
                let normal = Vec3::from_array(g.normals[i]);
                g.positions[i][1] -= p.waterfall_drop_m * t * t * t;
                g.normals[i] = Vec3::new(normal.x, normal.y, normal.z - slope * normal.y)
                    .normalize()
                    .to_array();
            }
        }
    }
}

pub(super) fn headrest(
    a: &mut Assembly,
    p: &ChairProgram,
    width: f32,
    height: f32,
    tf: Transform,
    crown: Option<[Vec3; 2]>,
) {
    let w = width * p.headrest_width_fraction;
    if crown.is_none() {
        for side in [-1., 1.] {
            let x = side * w * p.headrest_post_span * 0.5;
            // Terminate the post inside the actual curved shell (or pad), rather
            // than at a fixed depth that can miss a strongly cupped headrest.
            let v = 0.55_f32;
            let end_z = if p.headrest_style == 0 {
                let factor = 1. + 0.05 * (PI * v).sin();
                let t = x / (w * 0.5 * factor);
                p.headrest_curvature_m * (1. - t * t) + p.headrest_height_m * v * 0.05
                    - 0.008 * (PI * v).sin()
                    + 0.015
            } else {
                0.025
            };
            a.part(Surface::Chrome, "chair").rod(
                tf.transform_point(Vec3::new(x, height - 0.04, 0.045)),
                tf.transform_point(Vec3::new(
                    x,
                    height + p.headrest_gap_m + p.headrest_height_m * 0.55,
                    end_z,
                )),
                0.008,
            );
        }
    }
    // Keep the head pad in line with the actual upper edge when the back
    // is strongly cupped or reclined. Posts bridge only the open neck gap.
    let tf = if let Some([left, right]) = crown {
        let local = tf.rotation.inverse() * ((left + right) * 0.5 - tf.translation);
        tf.with_translation(tf.transform_point(Vec3::Z * (local.z - 0.025)))
    } else {
        tf
    };
    let mut sockets = [Vec3::ZERO; 2];
    if p.headrest_style == 0 {
        let g = a.part(p.back_surface, "chair");
        let grid = g.chair_back_grid(
            w,
            p.headrest_height_m,
            [p.headrest_curvature_m, 0., 0.05, 0.035, 0.008, 0.05],
            tf.with_translation(tf.transform_point(Vec3::new(0., height + p.headrest_gap_m, 0.))),
        );
        if crown.is_some() {
            sockets = [-1., 1.].map(|side| {
                let col = 6. + 6. * side * p.headrest_post_span;
                let i = col.floor() as usize;
                grid.point(g, 0, i, 0.5)
                    .lerp(grid.point(g, 0, i + 1, 0.5), col.fract())
            });
        }
    } else {
        const PAD_DEPTH: f32 = 0.055;
        const PAD_CROWN: f32 = 2.8;
        let count = if p.headrest_style == 1 { 1 } else { 2 };
        let pad_width = w / count as f32 - 0.004;
        let roundness = if count == 1 { 2.2 } else { 3.2 };
        for i in 0..count {
            let x = (i as f32 - (count - 1) as f32 * 0.5) * w / count as f32;
            a.part(p.back_surface, "chair").cushion(
                Vec3::new(pad_width, PAD_DEPTH, p.headrest_height_m),
                CushionProfile {
                    roundness,
                    crown: PAD_CROWN,
                    dish: 0.,
                },
                Transform::from_translation(tf.transform_point(Vec3::new(
                    x,
                    height + p.headrest_gap_m + p.headrest_height_m * 0.5,
                    0.025,
                )))
                .with_rotation(tf.rotation * Quat::from_rotation_x(-FRAC_PI_2)),
            );
        }
        if crown.is_some() {
            sockets = [-1., 1.].map(|side| {
                let u = if count == 1 { p.headrest_post_span } else { 0. };
                let x = if count == 1 {
                    pad_width * 0.5 * u
                } else {
                    w * 0.25
                };
                // At the lower silhouette the two cushion skins converge.
                // Fit the post inside the rear half, where its full diameter
                // is screened by the upholstery even in a straight-on view.
                let rear_fraction = 0.60_f32;
                let radial = (1. - rear_fraction.powf(PAD_CROWN)).powf(1. / PAD_CROWN);
                let edge = radial * (1. - (u / radial).powf(roundness)).powf(1. / roundness);
                let rise = 0.5 * p.headrest_height_m * (1. - edge);
                tf.transform_point(Vec3::new(
                    side * x,
                    height + p.headrest_gap_m + rise + 0.002,
                    0.025 + PAD_DEPTH * 0.5 * rear_fraction,
                ))
            });
        }
    }
    if let Some(crown) = crown {
        let up = tf.rotation * Vec3::Y;
        let radius = (p.headrest_height_m * 0.050).clamp(0.004, 0.0065);
        for (foot, socket) in crown.into_iter().zip(sockets) {
            a.part(Surface::Chrome, "chair").tube(
                &[foot - up * 0.003, socket + up * 0.004],
                radius,
                10,
            );
        }
    }
}

pub(super) fn arms(
    a: &mut Assembly,
    p: &ChairProgram,
    width: f32,
    family: u32,
    pad: Option<ArmPad>,
) {
    if !p.armrests {
        return;
    }
    for side in [-1., 1.] {
        let x = side * (width * 0.5 + 0.037);
        arm_support(a, p, x, pad);
        if let Some(pad) = pad {
            pad.build(a, p, x);
            continue;
        }
        a.part(
            if family == 9 {
                p.back_surface
            } else {
                Surface::Plastic
            },
            "chair",
        )
        .cushion(
            Vec3::new(p.arm_pad_width_m, 0.025, p.arm_pad_length),
            CushionProfile {
                roundness: p.arm_pad_roundness,
                crown: 3.5,
                dish: 0.,
            },
            Transform::from_xyz(x, p.arm_height, 0.),
        );
    }
}

pub(super) fn arm_support(a: &mut Assembly, p: &ChairProgram, x: f32, pad: Option<ArmPad>) {
    let frame = p.frame_surface;
    let lift = p.seat_height_m - UPRIGHT_SEAT_HEIGHT;
    let foot_y = 0.42 + lift;
    let plate_y = 0.44 + lift;
    // A tube supports the pad at its crest; a post or panel supports it at its end.
    // A shallow insertion keeps the mounting joint closed with a faceted tube.
    let radius = |nominal: f32| {
        if pad.is_some() {
            nominal.min(0.23 * p.arm_pad_width_m)
        } else {
            nominal
        }
    };
    let (top, half, column_width, panel_width, panel_length) = if let Some(pad) = pad {
        let crest = match p.arm_support {
            1 => radius(0.010),
            4 => radius(0.012),
            _ => 0.,
        };
        (
            pad.underside(p) + 0.0015 - crest,
            p.arm_pad_length * 0.31,
            0.028_f32.min(0.46 * p.arm_pad_width_m),
            0.030_f32.min(0.42 * p.arm_pad_width_m),
            p.arm_pad_length * 0.63,
        )
    } else {
        (
            p.arm_height - 0.013,
            p.arm_pad_length * 0.38,
            0.028,
            0.030,
            p.arm_pad_length * 0.84,
        )
    };
    let bearing_z = |legacy| pad.map_or(legacy, |pad| p.arm_pad_length * 0.18 + pad.offset_z_m);
    let bearing_x = |z| {
        pad.map_or(x, |pad| {
            x + x.signum() * pad.sweep_m * (pad.offset_z_m - z) * 2. / p.arm_pad_length
        })
    };
    match p.arm_support {
        0 => {
            let z = bearing_z(0.07);
            a.part(frame, "chair").rod(
                Vec3::new(x * 0.79, foot_y, 0.09),
                Vec3::new(bearing_x(z), top, z),
                radius(0.012),
            );
        }
        1 => {
            let bend = if pad.is_some() {
                0.045_f32.min(half * 0.55)
            } else {
                0.045
            };
            let path = [
                Vec3::new(x * 0.79, foot_y, -half),
                Vec3::new(x, top - 0.05, -half),
                Vec3::new(x, top, -half + bend),
                Vec3::new(x, top, half - bend),
                Vec3::new(x, top - 0.05, half),
                Vec3::new(x * 0.79, foot_y, half),
            ];
            let g = a.part(frame, "chair");
            if pad.is_some() {
                // Two straight stations give the swept tube a level bearing between the bends.
                let [foot, knee, front, rear, far_knee, far_foot] = path;
                g.tube(
                    &[
                        foot,
                        knee,
                        front,
                        front.lerp(rear, 0.3),
                        front.lerp(rear, 0.7),
                        rear,
                        far_knee,
                        far_foot,
                    ],
                    radius(0.010),
                    10,
                );
            } else {
                g.tube(&path, radius(0.010), 10);
            }
        }
        2 => {
            a.box_part(
                frame,
                "chair",
                Vec3::new(
                    bearing_x(bearing_z(0.06)),
                    (plate_y + top) * 0.5,
                    bearing_z(0.06),
                ),
                Vec3::new(column_width, top - plate_y, 0.044),
                0.006,
            );
            a.part(frame, "chair").rod(
                Vec3::new(x * 0.79, 0.425 + lift, bearing_z(0.06)),
                Vec3::new(bearing_x(bearing_z(0.06)), 0.455 + lift, bearing_z(0.06)),
                0.012,
            );
        }
        3 => {
            let junction = Vec3::new(x, (plate_y + top) * 0.5, 0.);
            a.part(frame, "chair")
                .rod(Vec3::new(x * 0.8, foot_y, 0.), junction, 0.014);
            for end in [-1., 1.] {
                a.part(frame, "chair").rod(
                    junction,
                    Vec3::new(bearing_x(end * half), top, end * half),
                    radius(0.011),
                );
            }
        }
        4 => {
            // Short pads cannot support a tall sine arch with a 30 mm
            // tube: its crest radius can be smaller than the tube radius.
            // Two explicit quarter bends keep a physically realizable
            // radius, a flat pad carrier, and valid inside triangles.
            let bend = (half * 0.60).min(0.045);
            let mut path = vec![
                Vec3::new(x * 0.80, foot_y, -half),
                Vec3::new(x, top - bend, -half),
            ];
            for i in 1..=6 {
                let t = FRAC_PI_2 * i as f32 / 6.;
                path.push(Vec3::new(
                    x,
                    top - bend + bend * t.sin(),
                    -half + bend * (1. - t.cos()),
                ));
            }
            path.push(Vec3::new(x, top, half - bend));
            for i in 1..=6 {
                let t = FRAC_PI_2 * i as f32 / 6.;
                path.push(Vec3::new(
                    x,
                    top - bend + bend * t.cos(),
                    half - bend + bend * t.sin(),
                ));
            }
            path.push(Vec3::new(x * 0.80, foot_y, half));
            a.part(frame, "chair").tube(&path, radius(0.012), 10);
        }
        _ => {
            // Upholstered side panel, recessed inside the arm pad.
            a.box_part(
                p.seat_surface,
                "chair",
                Vec3::new(x, (0.425 + lift + top) * 0.5, 0.),
                Vec3::new(panel_width, top - (0.425 + lift), panel_length),
                0.012,
            );
            a.part(frame, "chair").rod(
                Vec3::new(x * 0.80, foot_y, 0.),
                Vec3::new(x, 0.435 + lift, 0.),
                0.013,
            );
        }
    }
}
