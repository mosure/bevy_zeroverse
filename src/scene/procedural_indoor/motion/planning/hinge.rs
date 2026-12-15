//! Continuous clearance about a fitted hinge. Y in the rest frame is the pin axis.
use super::*;

/// Enclose the planner's collision shapes for every admissible sub-stroke, including
/// their padding. The frame origin is the pin and its Y axis is the hinge axis.
pub(super) fn search_bounds(a: &Assembly, j: &Joint, object: Transform) -> Option<Bounds> {
    let (lo, hi) = j.hinged_panel.as_ref().map_or_else(
        || {
            let inverse = j.frame.compute_affine().inverse();
            bounds(
                j.parts
                    .iter()
                    .flat_map(|k| &a.parts[k].positions)
                    .map(|p| inverse.transform_point3(Vec3::from_array(*p))),
            )
        },
        |p| p.handle.map_or(p.bounds, |h| union(p.bounds, h)),
    );
    if lo.y > hi.y {
        return None;
    }
    let radius = lo.xz().abs().max(hi.xz().abs()).length();
    // The fine sweeps enclose the endpoint corners in each mid-step frame.
    // Their independent X and Z extrema fit inside this square at every
    // heading; its diagonal is a bounding radius for the rotated square.
    let farthest = radius.hypot(lo.y.abs().max(hi.y.abs()));
    let pad = farthest * (1. - (0.5 * ROTATION_STEP_RADIANS).cos()) + 0.0002;
    let r = (radius + pad) * std::f32::consts::SQRT_2;
    Some(rotor::world_bounds(
        (Vec3::new(-r, lo.y - pad, -r), Vec3::new(r, hi.y + pad, r)),
        object.mul_transform(j.frame),
    ))
}

/// Bound the solid door and its handle together. The two ends of each angular
/// step enclose the chord of every point in the panel. Expand by the sagitta
/// of its farthest corner to cover the continuous arc between those ends.
/// A punched sheet with hundreds of faces costs the same as a flush one.
pub(super) fn panel_sweeps((lo, hi): Bounds, joint: &Joint, object: Transform) -> Vec<Sweep> {
    let turn = joint.effective_angle();
    let steps = (turn.abs() / ROTATION_STEP_RADIANS).ceil().max(1.) as usize;
    let step = turn / steps as f32;
    let end = Quat::from_rotation_y(step * 0.5);
    let (a, b) = bounds(
        corners((lo, hi))
            .into_iter()
            .flat_map(|p| [end * p, end.inverse() * p]),
    );
    let radius = lo.xz().abs().max(hi.xz().abs()).length();
    let pad = radius * (1. - (step * 0.5).cos()) + 0.0001;
    let pad = Vec3::new(pad, 0.0001, pad);
    let rest = object.mul_transform(joint.frame);
    (0..steps)
        .map(|i| Sweep {
            local: (a - pad, b + pad),
            frame: rest.mul_transform(Transform::from_rotation(Quat::from_rotation_y(
                (i as f32 + 0.5) * step,
            ))),
            shape: SweepShape::Box,
        })
        .collect()
}

#[cfg(test)]
#[test]
fn locker_motion_encloses_each_corner_continuously_on_both_hands_and_shortened_strokes() {
    // In particular, corners near the latch reach their largest radius between
    // the endpoints. Check the individual step box, not just the room-wide union.
    let object = Transform::from_xyz(1.27, 0.14, -0.55).with_rotation(Quat::from_rotation_y(0.63));
    let pivot = Vec3::new(-0.13, 1.35, 0.29);
    for side in [-1., 1.] {
        let mut j = construction::rigid(
            MotionKind::Cabinet,
            19,
            pivot,
            Vec3::Y,
            -side * 1.69,
            Vec3::ZERO,
        );
        j.frame =
            Transform::from_translation(pivot).with_rotation(Quat::from_rotation_y(side * 0.21));
        let lo = Vec3::new((side * 0.003_f32).min(side * 0.53), -0.42, -0.019);
        let hi = Vec3::new((side * 0.003_f32).max(side * 0.53), 0.42, 0.027);
        j.hinged_panel = Some(Box::new(HingedPanel {
            source: PanelSource::Locker([2, 1]),
            handle: None,
            bounds: (lo, hi),
        }));
        let broad = search_bounds(&Assembly::default(), &j, object).unwrap();
        for gain in [0.013, 0.7, 1.] {
            j.adjustment.rotation = gain;
            let steps = panel_sweeps((lo, hi), &j, object);
            assert!(steps.len() <= 43);
            for (i, s) in steps.iter().enumerate() {
                let inv = s.frame.compute_affine().inverse();
                for k in 0..=16 {
                    let t = (i as f32 + k as f32 / 16.) / steps.len() as f32;
                    let turn = object * j.transform(t) * j.frame;
                    for v in corners((lo, hi)) {
                        let world = turn.transform_point(v);
                        let local = inv.transform_point3(world);
                        assert!(local.cmpge(s.local.0).all() && local.cmple(s.local.1).all());
                    }
                }
                let (a, b) = s.world();
                assert!(a.cmpge(broad.0).all() && b.cmple(broad.1).all());
            }
        }
    }
}
