//! The opening in the bezel and both render paths use one indexed polygon.
use super::*;
use crate::scene::procedural_indoor::geometry::RevolvedOutline;

impl SconceProgram {
    pub(super) fn sides(&self) -> u32 {
        if self.shade.shape == 3 {
            2 * self.shade.pleats
        } else {
            32
        }
    }

    pub(super) fn head_frame(&self) -> Transform {
        Transform::from_translation(self.mount_translation + self.mount_rotation * self.head_bottom)
            .with_rotation(self.mount_rotation)
    }

    pub(crate) fn emitting_area_m2(&self) -> f32 {
        let n = self.sides() as f32;
        0.5 * n * (TAU / n).sin() * self.diffuser_radius.powi(2)
    }

    fn edge(&self, i: u32) -> Vec2 {
        let (s, c) = (TAU * (i % self.sides()) as f32 / self.sides() as f32).sin_cos();
        Vec2::new(c, s) * self.diffuser_radius
    }

    /// Local -Y is the optical axis, including for rotated and up-facing units.
    pub(crate) fn write_aperture(&self, g: &mut Geometry) {
        let tf = self.head_frame();
        let n = self.sides();
        let center = g.positions.len() as u32;
        g.positions.reserve(n as usize + 1);
        g.uvs.reserve(n as usize + 1);
        g.indices.reserve(3 * n as usize);
        g.normals.resize(
            center as usize + n as usize + 1,
            (tf.rotation * Vec3::NEG_Y).to_array(),
        );
        g.positions.push(tf.translation.to_array());
        g.uvs.push([0.; 2]);
        for i in 0..n {
            let p = self.edge(i);
            g.uvs.push(p.to_array());
            g.positions
                .push(tf.transform_point(Vec3::new(p.x, 0., p.y)).to_array());
            g.indices
                .extend([center, center + i + 1, center + (i + 1) % n + 1]);
        }
    }

    /// A single metric chart from the lens perimeter to the actual outer lip.
    /// Each sector shares a complete edge with both of its neighbours.
    pub(super) fn bezel(&self, g: &mut Geometry, outline: &RevolvedOutline, radius: f32) {
        let tf = self.head_frame();
        let normal = tf.rotation * Vec3::NEG_Y;
        let ring = |i| [self.edge(i), outline.facet_point(i as usize, 0.) * radius];
        let mut prev = ring(0);
        for i in 1..=self.sides() {
            let next = ring(i);
            let uv = [prev[0], prev[1], next[1], next[0]];
            g.vertex_quad(
                uv.map(|v| tf.transform_point(Vec3::new(v.x, 0., v.y))),
                [normal; 4],
                uv.map(|v| v.to_array()),
            );
            prev = next;
        }
    }
}
