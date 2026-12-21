use super::*;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, fit: CycleFit, driven: bool, version: u32) {
    let s = o.size;
    let revised = version >= HANDLE_VERSION;
    let label = o.kind.class_name();
    let base = |side: f32| Vec3::new(0., 0.091, side * s.z * 0.394);
    for end in [-1., 1.] {
        let at = base(end);
        a.part(fit.frame, label).rod(
            at - Vec3::X * (0.45 * s.x),
            at + Vec3::X * (0.45 * s.x),
            0.033,
        );
        for side in [-1., 1.] {
            a.box_part(
                Surface::Rubber,
                label,
                Vec3::new(side * (s.x * 0.46 - 0.028), 0.046, at.z),
                Vec3::new(0.056, 0.092, 0.103),
                0.012,
            );
        }
    }
    let crank = fit.crank(s);
    let seat = Vec3::new(0., fit.saddle_height, -fit.saddle_setback);
    let bars = fit.bars(s);
    // Fasten the post under the wide rear of the saddle. A thick tube
    // under the nose passes through the inside thigh near top dead centre.
    let clamp = if revised {
        seat - Vec3::Z * 0.092
    } else {
        seat
    };
    let (share, outer, inner) = if revised {
        (0.62, 0.032, 0.019)
    } else {
        (0.73, 0.043, 0.026)
    };
    for (low, high, t, body, insert) in [
        (crank, clamp, share, outer, inner),
        (base(1.), bars, 0.72, 0.043, 0.026),
    ] {
        let sleeve = low.lerp(high, t);
        a.part(fit.frame, label).rod(low, sleeve, body);
        a.part(Surface::Chrome, label).rod(sleeve, high, insert);
    }
    a.part(fit.frame, label).rod(base(-1.), base(1.), 0.039);
    a.part(fit.frame, label).rod(base(-1.), crank, 0.036);
    let junction = if fit.form == CycleForm::StepThrough {
        0.23
    } else {
        0.62
    };
    let rail = if revised {
        0.042
    } else if fit.form == CycleForm::StepThrough {
        0.067
    } else {
        0.052
    };
    let stem = base(1.).lerp(bars, junction);
    a.part(fit.frame, label).rod(crank, stem, rail);
    let drive_end = if fit.rear_drive { -1. } else { 1. };
    let wheel = fit.wheel(s);
    if revised {
        // The stationary forks straddle the moving cheeks. A through axle
        // also supports the narrower hub of the spoked wheel.
        let end = Vec3::X * 0.068;
        a.part(Surface::Metal, label)
            .tube(&[wheel - end, wheel + end], 0.014, 14);
        for side in [-1., 1.] {
            let fork = Vec3::X * (side * 0.064);
            a.part(fit.frame, label)
                .tube(&[base(drive_end) + fork, wheel + fork], 0.014, 14);
        }
    } else {
        for side in [-1., 1.] {
            let axle = wheel + Vec3::X * side * 0.055;
            a.part(fit.frame, label)
                .rod(base(drive_end) + Vec3::X * 0.055 * side, axle, 0.017);
        }
    }
    let wheel_tf = Transform::from_translation(wheel)
        .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
    let radius = fit.radius;
    let wheel_label = if driven {
        "fitness_equipment#drive_wheel"
    } else {
        label
    };
    match fit.form {
        CycleForm::SpokedTrainer => {
            a.part(Surface::Rubber, wheel_label).lathe(
                &[
                    (radius * 0.84, -0.029),
                    (radius * 0.96, -0.032),
                    (radius, -0.021),
                    (radius, 0.021),
                    (radius * 0.96, 0.032),
                    (radius * 0.84, 0.029),
                    (radius * 0.84, -0.029),
                ],
                28,
                wheel_tf,
            );
            a.part(fit.frame, wheel_label).lathe(
                &[(0., -0.041), (0.052, -0.041), (0.062, 0.035), (0., 0.035)],
                16,
                wheel_tf,
            );
            for i in 0..7 {
                let turn = Quat::from_rotation_x(i as f32 * std::f32::consts::TAU / 7.);
                a.part(Surface::Metal, wheel_label).rod(
                    wheel + turn * Vec3::Y * 0.044,
                    wheel + turn * Vec3::new(0., radius * 0.84, radius * 0.15),
                    0.011,
                );
            }
        }
        CycleForm::StepThrough => {
            let [cap, cheek, rim] = if revised {
                [0.045, 0.041, 0.029]
            } else {
                [0.077, 0.073, 0.047]
            };
            a.part(Surface::Plastic, wheel_label).lathe(
                &[
                    (0., -cap),
                    (radius * 0.65, -cheek),
                    (radius * 0.92, -rim),
                    (radius, -0.024),
                    (radius, 0.024),
                    (radius * 0.92, rim),
                    (radius * 0.65, cheek),
                    (0., cap),
                ],
                24,
                wheel_tf,
            );
        }
        CycleForm::Flywheel => {
            // The coated web and machined rim meet along the same circumference.
            // Independent closed discs would leave coincident faces on the joint.
            let face = radius * 0.72;
            let cheek = [
                (0., -0.046),
                (radius * 0.20, -0.046),
                (radius * 0.29, -0.021),
                (face, -0.021),
            ];
            a.part(fit.frame, wheel_label).lathe(&cheek, 24, wheel_tf);
            a.part(Surface::Chrome, wheel_label).lathe(
                &[
                    (face, -0.021),
                    (radius * 0.86, -0.033),
                    (radius, -0.025),
                    (radius, 0.025),
                    (radius * 0.86, 0.033),
                    (face, 0.021),
                ],
                24,
                wheel_tf,
            );
            a.part(fit.frame, wheel_label).lathe(
                &[
                    (face, 0.021),
                    (radius * 0.29, 0.021),
                    (radius * 0.20, 0.046),
                    (0., 0.046),
                ],
                24,
                wheel_tf,
            );
        }
    }
    let adjust = crank.lerp(stem, 0.77);
    a.part(Surface::Chrome, label)
        .rod(adjust, adjust + Vec3::Y * 0.071, 0.011);
    a.part(Surface::Rubber, label).lathe(
        &[
            (0., 0.),
            (0.027, 0.),
            (0.035, 0.012),
            (0.033, 0.030),
            (0., 0.030),
        ],
        12,
        Transform::from_translation(adjust + Vec3::Y * 0.068),
    );
    // Leave the foot centres at their fitted positions. A crank mounted
    // at the inside edge of the platform sweeps straight through the heel.
    let hub = if revised {
        let span = 0.077;
        let half = Vec3::X * span;
        a.part(Surface::Metal, label)
            .tube(&[crank - half, crank + half], 0.019, 16);
        belt_cover(a, label, crank, wheel);
        span
    } else {
        let guard_x = Vec3::X * 0.072;
        a.part(Surface::Plastic, label)
            .rod(crank + guard_x, wheel + guard_x, 0.048);
        0.127
    };
    for side in [-1., 1.] {
        let pivot = crank + Vec3::X * side * hub;
        let end = fit.pedal_end(s, side);
        let arm = a.part(
            Surface::Metal,
            if driven {
                "fitness_equipment#drive_crank"
            } else {
                label
            },
        );
        if revised {
            // The spindle rotates with the crank. The platform stays level.
            let knuckle = end.with_x(pivot.x);
            arm.tube(&[pivot, knuckle], 0.012, 14);
            arm.tube(&[knuckle, end + Vec3::X * side * 0.008], 0.009, 10);
        } else {
            arm.rod(pivot, end, 0.014);
            a.part(Surface::Metal, label).rod(crank, pivot, 0.020);
        }
        a.box_part(
            Surface::Rubber,
            if !driven {
                label
            } else if side > 0. {
                "fitness_equipment#drive_pedal_l"
            } else {
                "fitness_equipment#drive_pedal_r"
            },
            end + Vec3::X * side * 0.038,
            Vec3::new(0.084, 0.028, 0.103),
            0.006,
        );
    }
    let (waist, tip, length) = if revised {
        // The leading end passes between the thighs. Taper the
        // nose without narrowing the rear load-bearing surface.
        (0.041, 0.019, 0.112)
    } else {
        (0.042, 0.024, 0.134)
    };
    let saddle = [
        (-0.070, -0.135),
        (0.070, -0.135),
        (0.093, -0.075),
        (waist, 0.041),
        (tip, length),
        (-tip, length),
        (-waist, 0.041),
        (-0.093, -0.075),
    ];
    a.part(Surface::Leather, label).profile_slab(
        &saddle.map(|(x, z)| {
            Vec2::new(
                x * if fit.form == CycleForm::StepThrough {
                    // A step-through has a wider sit pad, but still
                    // needs a narrow nose between the trouser legs.
                    if z > 0. {
                        1.055
                    } else {
                        1.22
                    }
                } else {
                    1.
                },
                z,
            )
        }),
        0.043,
        0.012,
        Transform::from_translation(seat + Vec3::Y * 0.016),
    );
    if revised {
        handles(a, o, &fit, bars, label, version);
    } else {
        let half = Vec3::X * fit.bar_span * 0.5;
        a.part(fit.frame, label)
            .rod(bars - half, bars + half, 0.019);
        for side in [-1., 1.] {
            let elbow = bars + side * half;
            let grip = elbow + fit.grip_offset(side);
            a.part(Surface::Rubber, label).rod(elbow, grip, 0.021);
            a.part(Surface::Rubber, label).rod(
                grip,
                grip + Vec3::new(-0.019 * side, 0.027, 0.039),
                0.021,
            );
        }
    }
    if let Some(readout) = fit.readout {
        let tf = Transform::from_translation(bars + Vec3::new(0., 0.047, 0.054))
            .with_rotation(Quat::from_rotation_x(-0.55));
        a.part(Surface::Plastic, label)
            .rod(bars, tf.translation, 0.02);
        a.part(Surface::Plastic, label)
            .cuboid(Vec3::new(0.115, 0.035, 0.112), 0.01, tf);
        readout.build(
            a,
            label,
            tf * Transform::from_xyz(0., 0.019, 0.004),
            Vec2::new(0.091, 0.062),
        );
    }
}

/// Two swept risers meet the inner edges of the rubber grips. Keep
/// the stem and the ends of the risers out of the palm and thumb.
fn handles(
    a: &mut Assembly,
    o: &IndoorObject,
    fit: &CycleFit,
    bars: Vec3,
    label: &str,
    version: u32,
) {
    let (_, _, centers) = fit.contacts(o.size, version);
    let (sn, cs) = handle_rise(o).sin_cos();
    // Bend the same piece of tube all the way through the stem. The
    // rubber sleeves cover the two caps and the last straight section.
    let mut path = [Vec3::ZERO; 13];
    path[6] = bars;
    for (center, side) in centers.into_iter().zip([1., -1.]) {
        let axis = Vec3::new(side * cs, sn, 0.);
        let at = |k: usize| if side > 0. { 6 + k } else { 6 - k };
        let start = bars + Vec3::X * (side * 0.028);
        let end = center - axis * (HANDLE_HALF_M + 0.012);
        let tangent = (end.x - start.x).abs() * 0.429;
        let p = start + Vec3::X * (side * tangent);
        let q = end - axis * tangent;
        for k in 0..=4 {
            let t = k as f32 * 0.25;
            let u = 1. - t;
            path[at(k + 1)] = u * u * (u * start + 3. * t * p) + t * t * (3. * u * q + t * end);
        }
        path[at(6)] = center - axis * (HANDLE_HALF_M - 0.010);
        let r = HANDLE_RADIUS_M;
        let h = HANDLE_HALF_M;
        a.part(Surface::Rubber, label).lathe(
            &[
                (0., -h),
                (r - 0.002, -h),
                (r, -h + 0.003),
                (r, h - 0.003),
                (r - 0.002, h),
                (0., h),
            ],
            14,
            Transform::from_translation(center)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, axis)),
        );
    }
    a.part(fit.frame, label).tube(&path, 0.013, 10);
}

/// Side cover between the flywheel and the pedal shaft. The inside
/// face clears the 46 mm web and the outside clears the crank at 65 mm.
fn belt_cover(a: &mut Assembly, label: &str, crank: Vec3, wheel: Vec3) {
    let span = wheel - crank;
    let d = span.length() * 0.5;
    // A larger drive sprocket tapers into the idler at the wheel.
    let points: [Vec2; 12] = std::array::from_fn(|i| {
        let (r, z) = if i < 6 { (0.042, -d) } else { (0.025, d) };
        let (y, x) = (std::f32::consts::PI * (i % 6) as f32 / 5.).sin_cos();
        if i < 6 {
            Vec2::new(-r * x, z - r * y)
        } else {
            Vec2::new(r * x, z + r * y)
        }
    });
    let tf = Transform::from_translation((wheel + crank) * 0.5 + Vec3::X * 0.054).with_rotation(
        Quat::from_rotation_x(-span.y.atan2(span.z))
            * Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2),
    );
    a.part(Surface::Plastic, label)
        .profile_slab(&points, 0.012, 0.002, tf);
}
