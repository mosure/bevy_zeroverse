//! Extruded stock with square cuts and two segments per arris. Plain lengths
//! also support analytic ray clipping. Applied profiles use the actual mesh.
use super::{Geometry, GrainAxis};
use bevy::prelude::*;

#[derive(Clone, Copy)]
pub(crate) struct CutSection {
    pub(crate) grain: GrainAxis,
    pub(crate) radius: f32,
}
impl CutSection {
    /// U wraps around the stock. V runs along the grain.
    pub(crate) fn build(self, mesh: &mut Geometry, size: Vec3, tf: Transform, origin: Vec2) {
        self.extrude(mesh, size, tf, origin, None);
    }

    /// Optional raised moulding faces local +Z. The two dimensions are the
    /// width halfway up the bead and its projection beyond the flat stock.
    pub(crate) fn extrude(
        self,
        mesh: &mut Geometry,
        size: Vec3,
        tf: Transform,
        origin: Vec2,
        bead: Option<Vec2>,
    ) {
        let [axis, u, v] = self.grain.frame();
        let front = Vec2::new(u.z, v.z);
        let length = size.dot(axis);
        let span = Vec2::new(size.dot(u), size.dot(v));
        let (axis, u, v) = (tf.rotation * axis, tf.rotation * u, tf.rotation * v);
        let r = self.radius.min(span.min_element() * 0.45);
        let core = span * 0.5 - Vec2::splat(r);
        let plane = |p: Vec2| u * p.x + v * p.y;
        let mid = axis * (length * 0.5);
        let ends = [tf.translation - mid, tf.translation + mid];
        // One UV seam along the extrusion. The ends have separate normals
        // and planar charts. Opposing corners share the same rim samples.
        const PLAIN: usize = 12;
        const PROFILE: usize = 8;
        let mut ring = [(Vec2::ZERO, Vec3::ZERO); PLAIN + PROFILE];
        for (arc, a) in ring[..PLAIN].as_chunks_mut::<3>().0.iter_mut().zip([
            Vec2::X,
            Vec2::Y,
            Vec2::NEG_X,
            Vec2::NEG_Y,
        ]) {
            let b = a.perp();
            let center = core * (a + b);
            for (item, n) in arc
                .iter_mut()
                .zip([a, (a + b) * std::f32::consts::FRAC_1_SQRT_2, b])
            {
                *item = (center + n * r, plane(n));
            }
        }
        let mut n = PLAIN;
        if let Some(bead) = bead {
            // Add the relief to the same closed section. The shoulder is
            // tangent to the face and crown, with no thin vertical side to
            // flash on alternate pixels in a grazing view.
            debug_assert!(front == Vec2::X || front == Vec2::Y);
            let across = front.perp();
            let half = 0.5 * bead.x;
            let room = core.dot(across.abs()) - half;
            let ramp = (1.35 * bead.y).min(0.84 * half.min(room));
            if ramp > 0.0001 && bead.y > 0. {
                let at = if front == Vec2::Y { 3 } else { PLAIN };
                ring.copy_within(at..PLAIN, at + PROFILE);
                let face = 0.5 * span.dot(front);
                for (j, t) in [0., 0.28, 0.72, 1.].into_iter().enumerate() {
                    let x = half + ramp * (1. - 2. * t);
                    let z = face + bead.y * t * t * (3. - 2. * t);
                    let slope = bead.y * 3. * t * (1. - t) / ramp;
                    for (index, side) in [(j, -1.), (PROFILE - 1 - j, 1.)] {
                        let p = front * z + across * (side * x);
                        let normal = (front + across * (side * slope)).normalize();
                        ring[at + index] = (p, plane(normal));
                    }
                }
                n += PROFILE;
            }
        }
        let ring = &ring[..n];
        let base = mesh.positions.len() as u32;
        let mut vertex = |p: Vec3, n: Vec3, uv: Vec2| {
            mesh.positions.push(p.to_array());
            mesh.normals.push(n.to_array());
            mesh.uvs.push((origin + uv).to_array());
        };
        let mut distance = 0.;
        for i in 0..=n {
            let (p, normal) = ring[i % n];
            if i != 0 {
                distance += p.distance(ring[i - 1].0);
            }
            let offset = plane(p);
            vertex(ends[0] + offset, normal, Vec2::new(distance, length));
            vertex(ends[1] + offset, normal, Vec2::new(distance, 0.));
            if i < n {
                let a = base + (i as u32) * 2;
                mesh.indices.extend([a, a + 2, a + 3, a, a + 3, a + 1]);
            }
        }
        let mut center = base + 2 * (n as u32 + 1);
        for (end, sign) in ends.into_iter().zip([-1., 1.]) {
            vertex(end, axis * sign, Vec2::ZERO);
            for (i, &(p, _)) in ring.iter().enumerate() {
                vertex(end + plane(p), axis * sign, p);
                let a = center + 1 + i as u32;
                let b = center + 1 + ((i + 1) % n) as u32;
                mesh.indices.extend(if sign > 0. {
                    [center, a, b]
                } else {
                    [center, b, a]
                });
            }
            center += n as u32 + 1;
        }
    }

    /// Clip the ray's box interval only where it meets a rounded arris.
    /// The two faces of a quadrant have normals (1,tan(pi/8)) and its
    /// transpose. A pure end cut needs no further clipping.
    pub(crate) fn first_surface(
        self,
        eye: Vec3,
        ray: Vec3,
        half: Vec3,
        (mut near, mut far): (f32, f32),
    ) -> Option<f32> {
        let [_, u, v] = self.grain.frame();
        let project = |p: Vec3| Vec2::new(p.dot(u), p.dot(v));
        let span = project(half);
        let radius = self.radius.min(span.min_element() * 0.9);
        let core = span - Vec2::splat(radius);
        let p = project(eye);
        let d = project(ray);
        let at = p + d * near;
        if at.abs().cmple(core).any() {
            return Some(near);
        }
        let slope = std::f32::consts::SQRT_2 - 1.;
        // If the ray enters a clipped corner, all other corners already
        // contain its entry point. The adjacent box faces bound the exit,
        // but a grazing ray can leave through another clipped corner.
        for sx in [-1., 1.] {
            for sy in [-1., 1.] {
                let sign = Vec2::new(sx, sy);
                let origin = sign * p - core;
                let step = sign * d;
                for normal in [Vec2::new(1., slope), Vec2::new(slope, 1.)] {
                    let delta = radius - normal.dot(origin);
                    let speed = normal.dot(step);
                    if speed.abs() < 1e-7 {
                        if delta < 0. {
                            return None;
                        }
                    } else if speed > 0. {
                        far = far.min(delta / speed);
                    } else {
                        near = near.max(delta / speed);
                    }
                    if near > far {
                        return None;
                    }
                }
            }
        }
        Some(near)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        cameras::coverage::box_interval, envelope::ray_triangle, layout::stream,
    };
    use rand::Rng;

    #[test]
    fn fitted_edges_clip_sightlines_on_the_rendered_chamfers() {
        let mut rng = stream(51412, 48);
        let mut shaves = 0;
        let mut misses = 0;
        for grain in [GrainAxis::X, GrainAxis::Y, GrainAxis::Z] {
            let [along, u, v] = grain.frame();
            let stock = CutSection {
                grain,
                radius: 0.0015,
            };
            let half = along * 0.90 + u * 0.0175 + v * 0.071;
            let mut mesh = Geometry::default();
            stock.build(&mut mesh, 2. * half, Transform::IDENTITY, Vec2::ZERO);
            for _ in 0..800 {
                let sx = if rng.random_bool(0.5) { 1. } else { -1. };
                let sy = if rng.random_bool(0.5) { 1. } else { -1. };
                let corner = sx * u * rng.random_range(0.016..0.018) + sy * v * 0.071;
                let ray = (sx * u * rng.random_range(-1.3..1.3) - v * sy
                    + along * rng.random_range(-0.3..0.3))
                .normalize();
                let eye = corner - ray * 0.18;
                let geometry = mesh
                    .indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter_map(|tri| {
                        ray_triangle(eye, ray, tri.map(|i| mesh.positions[i as usize].into()))
                    })
                    .min_by(f32::total_cmp);
                let bounds = box_interval(eye, ray, half);
                let actual = bounds.and_then(|b| stock.first_surface(eye, ray, half, b));
                match (geometry, actual) {
                    (Some(a), Some(b)) => {
                        assert!((a - b).abs() < 1.5e-5, "{eye:?} {ray:?}: {a} vs {b}");
                        shaves += usize::from((a - bounds.unwrap().0) > 1e-4);
                    }
                    (None, None) => misses += usize::from(bounds.is_some()),
                    _ => panic!("grazing {eye:?} {ray:?}: {geometry:?} vs {actual:?}"),
                }
            }
        }
        assert!(shaves > 300 && misses > 30, "{shaves} cut, {misses} missed");
    }
}
