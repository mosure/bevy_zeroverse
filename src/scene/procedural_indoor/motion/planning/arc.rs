use super::*;
use bevy::math::Affine3A;

struct Step {
    frame: Transform,
    inverse: Affine3A,
    endpoints: [Transform; 2],
    box_endpoints: [Transform; 2],
    rise: Vec3,
}

/// All moving triangles in a joint share the same poses at the ends and
/// midpoint of each interval. Keep the original transform order for grazing hits.
pub(super) struct Arc {
    steps: Vec<Step>,
    chord_error: f32,
    lift_error: f32,
}

impl Arc {
    pub(super) fn new(object: Transform, joint: &Joint) -> Self {
        let angle = joint.effective_angle().abs();
        let lift = joint.effective_lift();
        let count = (angle / ROTATION_STEP_RADIANS)
            .ceil()
            .clamp(if lift > 0. { 6. } else { 1. }, 96.) as usize;
        let step = 1. / count as f32;
        let lift_error = lift * step * step;
        let mut steps = Vec::with_capacity(count);
        let stroke = joint.rigid_stroke();
        let mut start = object.mul_transform(stroke.transform(0.));
        let mut box_start = start.mul_transform(joint.frame);
        for i in 0..count {
            let frame = object
                .mul_transform(stroke.transform((i as f32 + 0.5) * step))
                .mul_transform(joint.frame);
            let end = object.mul_transform(stroke.transform((i + 1) as f32 * step));
            let box_end = end.mul_transform(joint.frame);
            let inverse = frame.compute_affine().inverse();
            // Maximum rise of the lift parabola above its endpoint chord.
            let rise = if lift > 0. {
                inverse.transform_vector3(object.rotation * Vec3::Y * lift_error)
            } else {
                Vec3::ZERO
            };
            steps.push(Step {
                frame,
                inverse,
                endpoints: [start, end],
                box_endpoints: [box_start, box_end],
                rise,
            });
            start = end;
            box_start = box_end;
        }
        Self {
            steps,
            chord_error: 1. - (angle * step * 0.5).cos(),
            lift_error,
        }
    }

    pub(super) fn append(
        &self,
        result: &mut Vec<Sweep>,
        joint: &Joint,
        b: Bounds,
        triangle: Option<[Vec3; 3]>,
    ) {
        let corners = corners(b);
        let radius = corners
            .iter()
            .map(|&p| joint.frame.transform_point(p).distance(joint.pivot))
            .fold(0., f32::max);
        let pad = Vec3::splat(radius * self.chord_error + 0.0001);
        result.extend(self.steps.iter().map(|s| {
            let local = bounds(s.box_endpoints.into_iter().flat_map(|pose| {
                corners.map(|p| s.inverse.transform_point3(pose.transform_point(p)))
            }));
            Sweep {
                local: (
                    local.0 - pad + s.rise.min(Vec3::ZERO),
                    local.1 + pad + s.rise.max(Vec3::ZERO),
                ),
                frame: s.frame,
                shape: triangle.map_or(SweepShape::Box, |p| {
                    SweepShape::Hull(TriangleHull {
                        points: std::array::from_fn(|k| {
                            s.inverse
                                .transform_point3(s.endpoints[k / 3].transform_point(p[k % 3]))
                        }),
                        error: pad.x + self.lift_error,
                    })
                }),
            }
        }));
    }
}
