//! A shielded path light. Keep the aperture, the light and the cut in
//! the underside of the housing on one tilted plane.
use super::*;
use crate::scene::procedural_indoor::photometry::FixtureBeam;

pub(crate) const VARIANT: u32 = 0xc47;
pub(crate) const RANGE: f32 = 5.5;

#[cfg(test)]
mod tests;

pub(crate) fn applies(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::FloorLamp && o.variant == VARIANT
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Head {
    face: Vec3,
    rake: f32,
    pole: f32,
    depth: f32,
    diameter: f32,
    opening: f32,
    taper: f32,
    sides: u32,
    outer: f32,
    inner: f32,
}

impl Head {
    pub(crate) fn sample(o: &IndoorObject) -> Self {
        let mut lot = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"PostHead"),
        );
        let mut fit = stream(o.seed, u64::from_le_bytes(*b"PostTilt"));
        let size = o.size;
        let diameter = size.x.min(size.z * 0.67) * lot.random_range(0.77..0.96);
        let depth = diameter * lot.random_range(0.16..0.38);
        let outer = lot.random_range(0.84..1.11);
        let lens = diameter * lot.random_range(0.32..0.445);
        Self {
            face: Vec3::new(
                0.,
                size.y - depth - diameter * 0.41 - 0.012,
                -0.145 * size.z,
            ),
            rake: fit.random_range(0.47..0.90),
            pole: lot.random_range(0.024..0.048),
            depth,
            diameter,
            opening: lens,
            taper: lot.random_range(0.34..1.),
            sides: [8, 12, 24][lot.random_range(0..3)],
            outer,
            inner: outer * lot.random_range(0.48..0.78),
        }
    }

    fn mount(self) -> Transform {
        Transform::from_translation(self.face).with_rotation(Quat::from_rotation_x(self.rake))
    }

    pub(crate) fn beam(self, o: &IndoorObject) -> FixtureBeam {
        let tf = o.transform() * self.mount();
        let direction = tf.rotation * Vec3::NEG_Y;
        FixtureBeam {
            position: tf.translation + direction * 0.006,
            direction,
            radius: self.opening,
            inner: self.inner,
            outer: self.outer,
        }
    }

    pub(crate) fn area(self) -> f32 {
        let n = self.sides as f32;
        0.5 * n * self.opening.powi(2) * (2. * PI / n).sin()
    }

    pub(crate) fn lens(self, g: &mut Geometry) {
        g.lathe(&[(0., 0.), (self.opening, 0.)], self.sides, self.mount());
    }

    pub(super) fn build(self, a: &mut Assembly, o: &IndoorObject) {
        self.lens(a.part(Surface::Light, "lamp"));
        let r = self.diameter * 0.5;
        let tf = self.mount();
        let housing = a.part(Surface::Metal, "lamp");
        housing.lathe(
            &[
                (self.opening, 0.),
                (r * 0.98, 0.),
                (r, 0.009),
                (r * self.taper, self.depth),
                (0., self.depth),
            ],
            self.sides,
            tf,
        );
        let joint = tf.transform_point(Vec3::Y * (0.85 * self.depth));
        let mast = Vec3::Z * (o.size.z * 0.26);
        let top = mast + Vec3::Y * joint.y;
        let base = (self.pole * 2.75).min(o.size.z * 0.21).min(o.size.x * 0.45);
        let shaft = self.pole;
        let arm = (shaft * 0.61).min(self.depth * 0.60);
        let cap = top.y + arm + 0.006;
        housing.lathe(
            &[
                (0., 0.),
                (base, 0.),
                (base, 0.018),
                (shaft * 1.4, 0.055),
                (shaft, 0.18),
                (shaft * 0.83, cap),
                (0., cap),
            ],
            12,
            Transform::from_translation(mast),
        );
        housing.rod(top, joint, arm);
    }
}
