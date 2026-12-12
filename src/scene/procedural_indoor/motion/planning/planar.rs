//! Continuous swept boxes for a rigid item sliding and turning about its vertical axis.
use super::*;

pub(super) fn sweeps(a: &Assembly, joint: &Joint, object: Transform) -> Vec<Sweep> {
    let angle = joint.effective_angle();
    let travel = joint.effective_translation();
    if angle == 0. && travel == Vec3::ZERO {
        return Vec::new();
    }
    let blocks = joint.parts.iter().flat_map(|key| {
        let mesh = &a.parts[key];
        mesh.indices.chunks(96).map(|indices| {
            bounds(
                indices
                    .iter()
                    .map(|&i| Vec3::from_array(mesh.positions[i as usize])),
            )
        })
    });
    bounded_boxes(joint, object, blocks)
}

pub(super) fn bounded_boxes(
    joint: &Joint,
    object: Transform,
    blocks: impl Iterator<Item = Bounds>,
) -> Vec<Sweep> {
    let angle = joint.effective_angle();
    let travel = joint.effective_translation();
    if angle == 0. {
        return blocks.map(|b| slide_sweep(b, travel, object)).collect();
    }

    // At 0.18 radians the maximum chord error is 4.1 mm per metre
    // of radius. Include it in every box, even for a partial or reversed turn.
    let steps = (angle.abs() / 0.18).ceil() as usize;
    let half_step = 0.5 / steps as f32;
    let half_turn = Quat::from_rotation_y(angle * half_step);
    let (sin, cos) = (angle * half_step).sin_cos();
    let frames: Vec<_> = (0..steps)
        .map(|i| {
            let pose = joint.transform((2 * i + 1) as f32 * half_step);
            (
                object.mul_transform(pose),
                pose.rotation.inverse() * travel * half_step,
            )
        })
        .collect();
    let mut shapes = Vec::new();
    for (lo, hi) in blocks {
        let center = (lo + hi) * 0.5 - joint.pivot;
        let half = (hi - lo) * 0.5;
        let radius = (center.xz().abs() + half.xz()).length();
        let sagitta = radius * (1. - cos);
        // Both endpoint boxes have the same extents in the mid-angle frame.
        // Translation is linear in the same stroke fraction as rotation.
        let extent = Vec3::new(
            cos * half.x + sin.abs() * half.z + sagitta,
            half.y,
            sin.abs() * half.x + cos * half.z + sagitta,
        ) + Vec3::splat(0.0001);
        let start = joint.pivot + half_turn.inverse() * center;
        let end = joint.pivot + half_turn * center;
        for &(frame, offset) in &frames {
            let from = start - offset;
            let to = end + offset;
            shapes.push(Sweep {
                local: (from.min(to) - extent, from.max(to) + extent),
                frame,
                shape: SweepShape::Box,
            });
        }
    }
    shapes
}

#[cfg(test)]
#[test]
fn each_box_contains_its_moving_vertices_throughout_the_stroke() {
    let mut a = Assembly::default();
    a.box_part(
        Surface::Wood,
        "seat",
        Vec3::new(0.4, 1.2, -0.6),
        Vec3::new(0.7, 0.2, 0.35),
        0.04,
    );
    let object = Transform::from_xyz(-2.7, 0.15, 4.3).with_rotation(Quat::from_rotation_y(-1.19));
    let pivot = Vec3::new(-0.2, 0.65, 0.1);
    for angle in [0., -2.07, 1.83, -0.012] {
        for travel in [Vec3::new(0.83, 0., -0.46), Vec3::ZERO] {
            let mut j = construction::rigid(MotionKind::Chair, 9, pivot, Vec3::Y, angle, travel);
            j.parts = a.parts.keys().cloned().collect();
            let shapes = sweeps(&a, &j, object);
            if angle == 0. && travel == Vec3::ZERO {
                assert!(shapes.is_empty());
                continue;
            }
            let mesh = a.parts.values().next().unwrap();
            let blocks = mesh.indices.chunks(96);
            let steps = shapes.len() / blocks.len();
            assert!((1..=12).contains(&steps));
            for (indices, arc) in blocks.zip(shapes.chunks_exact(steps)) {
                for (i, shape) in arc.iter().enumerate() {
                    let inverse = shape.frame.compute_affine().inverse();
                    for k in 0..=32 {
                        let f = (i as f32 + k as f32 / 32.) / steps as f32;
                        let pose = object.mul_transform(j.transform(f));
                        for &index in indices {
                            let vertex = Vec3::from_array(mesh.positions[index as usize]);
                            let p = inverse.transform_point3(pose.transform_point(vertex));
                            assert!(
                                p.cmpge(shape.local.0).all() && p.cmple(shape.local.1).all(),
                                "{p:?} at {f}"
                            );
                        }
                    }
                }
            }
        }
    }
}
