use super::*;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, fit: CycleFit, driven: bool) {
    let s = o.size;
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
    for (low, high, t) in [(crank, seat, 0.73), (base(1.), bars, 0.72)] {
        let sleeve = low.lerp(high, t);
        a.part(fit.frame, label).rod(low, sleeve, 0.043);
        a.part(Surface::Chrome, label).rod(sleeve, high, 0.026);
    }
    a.part(fit.frame, label).rod(base(-1.), base(1.), 0.039);
    a.part(fit.frame, label).rod(base(-1.), crank, 0.036);
    if fit.form == CycleForm::StepThrough {
        let low = base(1.).lerp(bars, 0.23);
        a.part(fit.frame, label).rod(crank, low, 0.067);
    } else {
        a.part(fit.frame, label)
            .rod(crank, base(1.).lerp(bars, 0.62), 0.052);
    }
    let drive_end = if fit.rear_drive { -1. } else { 1. };
    let wheel = fit.wheel(s);
    for side in [-1., 1.] {
        let axle = wheel + Vec3::X * side * 0.055;
        a.part(fit.frame, label)
            .rod(base(drive_end) + Vec3::X * 0.055 * side, axle, 0.017);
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
            a.part(Surface::Plastic, wheel_label).lathe(
                &[
                    (0., -0.077),
                    (radius * 0.65, -0.073),
                    (radius * 0.92, -0.047),
                    (radius, -0.024),
                    (radius, 0.024),
                    (radius * 0.92, 0.047),
                    (radius * 0.65, 0.073),
                    (0., 0.077),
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
    let junction = if fit.form == CycleForm::StepThrough {
        0.23
    } else {
        0.62
    };
    let adjust = crank.lerp(base(1.).lerp(bars, junction), 0.77);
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
    let guard_x = Vec3::X * 0.072;
    a.part(Surface::Plastic, label)
        .rod(crank + guard_x, wheel + guard_x, 0.048);
    for side in [-1., 1.] {
        let pivot = crank + Vec3::X * side * 0.127;
        let end = fit.pedal_end(s, side);
        a.part(
            Surface::Metal,
            if driven {
                "fitness_equipment#drive_crank"
            } else {
                label
            },
        )
        .rod(pivot, end, 0.014);
        a.part(Surface::Metal, label).rod(crank, pivot, 0.020);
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
    let saddle = [
        (-0.070, -0.135),
        (0.070, -0.135),
        (0.093, -0.075),
        (0.042, 0.041),
        (0.024, 0.134),
        (-0.024, 0.134),
        (-0.042, 0.041),
        (-0.093, -0.075),
    ];
    a.part(Surface::Leather, label).profile_slab(
        &saddle.map(|(x, z)| {
            Vec2::new(
                x * if fit.form == CycleForm::StepThrough {
                    1.22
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
