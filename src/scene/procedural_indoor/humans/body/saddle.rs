//! Fit the dressed pelvis to the narrow, rigid saddle while holding both
//! wrists and both ankles on the installed equipment.
use super::*;
use crate::scene::procedural_indoor::humans::activity::binding::Binding;
use crate::scene::procedural_indoor::humans::poses::{
    two_bone, SADDLE_FIT_TRAVEL_M, SADDLE_JOINT_SWEEP_M,
};

pub(super) struct Bearing {
    seat: Vec3,
    pub(super) rear_bearing: bool,
    faces: Vec<[usize; 3]>,
    pub vertices: Vec<usize>,
}

impl Bearing {
    pub fn new(seat: Vec3, posed: &[Vec3], quads: &[i64], rear_bearing: bool) -> Self {
        let mut faces = Vec::new();
        let mut vertices = Vec::new();
        for quad in quads.as_chunks::<4>().0 {
            let i = quad.map(|v| v as usize);
            if !i.iter().any(|&v| {
                (posed[v] - seat)
                    .abs()
                    .cmplt(Vec3::new(0.18, 0.27, 0.22))
                    .all()
            }) {
                continue;
            }
            vertices.extend(i);
            faces.extend([[i[0], i[1], i[2]], [i[0], i[2], i[3]]]);
        }
        vertices.sort_unstable();
        vertices.dedup();
        Self {
            seat,
            rear_bearing,
            faces,
            vertices,
        }
    }

    /// Lowest body surface over the central bearing area inside the pad bevel.
    /// Interpolate across triangles. The medial thigh can span several
    /// centimetres between vertices, especially with the opposite pedal down.
    pub fn gap(&self, mesh: &[Vec3]) -> Option<f32> {
        // With a fitted crank the pelvis sits over the two broad pads.
        // Resting the whole body on the lowest point near the narrow
        // nose leaves a large gap under both sit bones.
        let mut gap = f32::INFINITY;
        for &face in &self.faces {
            let [a, b, c] = face.map(|i| mesh[i] - self.seat);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            if lo.x > 0.066 || hi.x < -0.066 || lo.z > 0.102 || hi.z < -0.112 || lo.y > gap {
                continue;
            }
            let (b, c) = (b - a, c - a);
            let det = b.xz().perp_dot(c.xz());
            if det.abs() < 1e-9 {
                continue;
            }
            // The nose passes between the thighs. The broad cheeks carry
            // the posterior on either side of the body's centreline.
            for (z, width) in [
                (-0.112, 0.016),
                (-0.077, 0.027),
                (-0.048, 0.035),
                (0., 0.046),
                (0.049, 0.060),
                (0.076, 0.066),
                (0.102, 0.056),
            ] {
                if (self.rear_bearing && z <= 0.) || z < lo.z || z > hi.z {
                    continue;
                }
                for x in [-width, -0.5 * width, 0., 0.5 * width, width] {
                    let at = Vec2::new(x, z) - a.xz();
                    let u = at.perp_dot(c.xz()) / det;
                    let v = b.xz().perp_dot(at) / det;
                    if u >= 0. && v >= 0. && u + v <= 1. {
                        gap = gap.min(a.y + u * b.y + v * c.y);
                    }
                }
            }
        }
        gap.is_finite().then_some(gap)
    }

    pub fn settle_garment(&self, mesh: &mut [Vec3]) {
        let fitted = self.rear_bearing;
        let Some(gap) = self.gap(mesh) else { return };
        // Loaded tissue and padding compress locally more than unloaded
        // fabric hangs. Both hands and both feet remain on their supports.
        let correction = if fitted {
            (-0.001 - gap).clamp(-0.029, 0.015)
        } else {
            (-0.001 - gap).clamp(-0.022, 0.036)
        };
        for &i in &self.vertices {
            let d = (mesh[i] - self.seat).abs();
            let w = ((Vec3::new(0.155, 0.19, 0.185) - d) / Vec3::new(0.063, 0.08, 0.075))
                .min_element()
                .clamp(0., 1.);
            let mut delta = correction * w * w * (3. - 2. * w);
            if fitted {
                // A single translation cannot protect both sit bones when
                // one knee is high. Compress each side against the pad,
                // with a soft edge so the thigh keeps its round section.
                let p = mesh[i] - self.seat;
                let edge = outside_pad(p);
                let weight =
                    smooth(1. - (edge.x.max(edge.z) - 0.033) / 0.05) * smooth((p.y + 0.22) / 0.066);
                let depth = -0.0005 - (p.y + delta);
                let compression = 0.5 * (depth + depth.hypot(0.003));
                delta += weight * compression.min(0.146);
            }
            mesh[i].y += delta;
        }
    }

    /// Fabric loaded against the saddle follows the pelvis through the
    /// stroke. Fade into the normal thigh weights before clipping panels or
    /// placing seams. The render mesh and animated bounds share the result.
    pub fn hold_clothing(&self, positions: &[Vec3], sources: &mut [Binding]) {
        let root = Binding::rigid(0);
        for &i in &self.vertices {
            let distance = (outside_pad(positions[i] - self.seat) - Vec3::new(0.016, 0.025, 0.))
                .max(Vec3::ZERO)
                .length();
            let hold = smooth(1. - (distance - 0.02) / 0.206);
            if hold > 0. {
                sources[i] = Binding::blend([(sources[i], 1. - hold), (root, hold)]);
            }
        }
    }
}

/// Signed distances to the sides, plane and ends of the loaded area.
/// In body coordinates the pad's nose points towards negative Z.
fn outside_pad(p: Vec3) -> Vec3 {
    let width = 0.040 + 0.039 * ((p.z + 0.053) / 0.129).clamp(0., 1.)
        - 0.014 * ((-p.z - 0.053) / 0.075).clamp(0., 1.);
    Vec3::new(p.x.abs() - width, p.y.abs(), p.z.abs() - 0.12)
}

fn smooth(f: f32) -> f32 {
    let t = f.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Skinning a bent thigh is nonlinear near extension. Measure both directions
/// when necessary and keep the closest measured fit within the reachable span.
pub(super) fn fitted_height(initial_error: f32, mut probe: impl FnMut(f32) -> (f32, f32)) -> f32 {
    let mut best = (0., initial_error);
    let first = -initial_error.signum() * SADDLE_FIT_TRAVEL_M;
    for limit in [first, -first] {
        let mut a = (0., initial_error);
        let mut b = probe(limit);
        if !b.1.is_finite() {
            continue;
        }
        if b.1.abs() < best.1.abs() {
            best = b;
        }
        if b.1.signum() == a.1.signum() || b.0.abs() < 0.0002 {
            continue;
        }
        for _ in 0..3 {
            if best.1.abs() < 0.001 {
                break;
            }
            let t = (a.1 / (a.1 - b.1)).clamp(0.05, 0.95);
            let v = probe(a.0 + (b.0 - a.0) * t);
            if v.1.abs() < best.1.abs() {
                best = v;
            }
            if v.1.signum() == a.1.signum() {
                a = v;
            } else {
                b = v;
            }
        }
        break;
    }
    best.0
}

/// Apply the nearest feasible vertical correction without changing any limb
/// length. Reuse the individual's original elbow and knee bend directions.
pub(super) fn place_pelvis(initial: &[Vec3], output: &mut [Vec3], requested: f32) -> f32 {
    let mut lo = -SADDLE_FIT_TRAVEL_M;
    let mut hi = SADDLE_FIT_TRAVEL_M;
    for i in [5, 9, 13, 17] {
        let span = initial[i].distance(initial[i + 1]) + initial[i + 1].distance(initial[i + 2]);
        let d = initial[i] - initial[i + 2];
        let dy = (span * span - d.xz().length_squared()).max(0.).sqrt();
        lo = lo.max((-dy - d.y).min(0.));
        hi = hi.min((dy - d.y).max(0.));
    }
    let mut offset = requested.clamp(lo, hi);
    // Near a straight limb a small hip adjustment can swing its knee farther
    // than the pelvis travels. Honour the envelope reserved during placement.
    for _ in 0..5 {
        move_roots(initial, output, offset);
        if [6, 10, 14, 18]
            .into_iter()
            .all(|i| initial[i].distance_squared(output[i]) <= SADDLE_JOINT_SWEEP_M.powi(2))
        {
            return offset;
        }
        offset *= 0.7;
    }
    output.copy_from_slice(initial);
    0.
}

fn move_roots(initial: &[Vec3], output: &mut [Vec3], offset: f32) {
    for (out, &joint) in output[..5].iter_mut().zip(initial) {
        *out = joint + Vec3::Y * offset;
    }
    for i in [5, 9, 13, 17] {
        let root = initial[i] + Vec3::Y * offset;
        let tip = initial[i + 2];
        let pole = initial[i + 1] - (initial[i] + tip) * 0.5;
        output[i] = root;
        output[i + 1] = two_bone(
            root,
            tip,
            pole,
            initial[i].distance(initial[i + 1]),
            initial[i + 1].distance(tip),
        )
        .0;
    }
}
