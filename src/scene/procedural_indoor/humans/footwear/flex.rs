//! A loafer or trainer bends through the ball of the foot when the wearer
//! perches on their toes. Bend the existing surfaces together in last space.
//! The eyelets keep their binding and the collar stays attached to the ankle.
use super::{Geometry, Last};
use bevy::prelude::*;

pub(super) struct Forefoot {
    start_z: f32,
    sole: f32,
    inv_height: f32,
    curvature: f32,
    radius: f32,
    span: f32,
}

impl Forefoot {
    pub(super) fn fit(
        last: &Last<'_>,
        pitch: f32,
        transform: Mat4,
        sole: f32,
        collar: f32,
    ) -> Option<Self> {
        let construction = last.construction?;
        let y = transform.row(1);
        // Leave the existing toe spring in the front of the sole. Cancel
        // its slope near 82% length, where the bent sole meets the ground.
        let tangent = 2. * (0.82 - 0.61) * construction.toe_spring / (0.39 * 0.39 * last.length);
        let angle = (y.z.atan2(y.y) - tangent.atan()).min(pitch * 1.55);
        if angle <= 0.005 {
            return None;
        }
        // A wider bend for tall uppers keeps the inside of the curve from
        // folding over, even on a short, high-topped shoe.
        let height = collar - sole;
        let span = (0.205 * last.length)
            .max(angle * height / 0.76)
            .min(0.36 * last.length);
        let curvature = (angle / span).min(0.76 / height);
        Some(Self {
            start_z: last.back - 0.805 * last.length + span,
            sole,
            inv_height: 1. / height,
            curvature,
            radius: 1. / curvature,
            span,
        })
    }

    pub(super) fn support(
        self,
        sole: &mut Geometry,
        upper: &mut Geometry,
        detail: &mut Geometry,
        transform: Mat4,
        bottom: f32,
    ) -> f32 {
        self.bend(sole, Vec3::ZERO);
        let y = transform.row(1);
        let ground = sole
            .positions
            .iter()
            .map(|p| y.dot(Vec3::from_array(*p).extend(1.)))
            .fold(f32::INFINITY, f32::min);
        // The contact patch moves back from the tip. Fade the corresponding
        // grounding correction out of the upper, reaching zero at the collar.
        let raised = transform
            .inverse()
            .transform_vector3(Vec3::Y * (ground - bottom).max(0.));
        self.bend(upper, raised);
        self.bend(detail, raised);
        ground
    }

    fn bend(&self, mesh: &mut Geometry, raised: Vec3) {
        for (pos, norm) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
            let mut p = Vec3::from_array(*pos);
            let mut n = Vec3::from_array(*norm);
            let height = p.y - self.sole;
            let at = self.start_z - p.z;
            let mut up = Vec3::Y;
            if at > 0. {
                let bent = at.min(self.span);
                let (s, c) = (bent * self.curvature).sin_cos();
                let tip = at - bent;
                // A circular arc followed by its tangent, with constant
                // distance to the neutral layer through the bend.
                p.y = self.sole + self.radius * (1. - c) + tip * s + height * c;
                p.z = self.start_z - self.radius * s - tip * c + height * s;
                up = Vec3::new(0., c, s);
                let axis = Vec3::new(0., -s, c);
                // The inverse transpose stretches only the tangent axis.
                let stretch = if at < self.span {
                    1. - self.curvature * height
                } else {
                    1.
                };
                n = Vec3::X * n.x + up * n.y + axis * (n.z / stretch.max(0.12));
            }
            if raised != Vec3::ZERO {
                let v = (height * self.inv_height).clamp(0., 1.);
                p += raised * (v * v * (3. - 2. * v));
                let slope = 6. * v * (1. - v) * self.inv_height;
                n -= up * (slope * raised.dot(n) / (1. + slope * raised.dot(up)));
            }
            *pos = p.to_array();
            *norm = n.to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{append, FootFrame, FootwearProgram, HumanAssembly, HumanSurface};
    use super::*;

    #[test]
    fn perched_shoes_roll_onto_the_forefoot_without_moving_the_collar() {
        let mut widths = [Vec::new(), Vec::new()];
        let mut extended = 0;
        let mut max_delta = 0.0f32;
        let mut peak = 0.0f32;
        for seed in 0..96 {
            let pitch = 0.16 + (seed % 12) as f32 * 0.025;
            let size = 0.86 + (seed / 12) as f32 * 0.04;
            let program = FootwearProgram::sample(seed);
            let points =
                [Vec3::new(-0.048, 0., -0.195), Vec3::new(0.047, 0.09, 0.065)].map(|p| p * size);
            let last = |heel_pitch: f32| {
                let mut shoe = HumanAssembly::default();
                append(
                    &program,
                    &points,
                    FootFrame {
                        ankle: Vec3::Y * 0.095 * size,
                        toe: Vec3::new(0., 0.018, -0.165) * size,
                        posed_from_rest: Mat4::from_rotation_x(-pitch - 0.095),
                        contact_height: 0.,
                        shoe_top: 0.11 * size,
                        heel_pitch,
                    },
                    &mut shoe,
                    None,
                );
                shoe
            };
            let rigid = last(0.);
            let bent = last(pitch);
            for (i, b) in [&rigid, &bent].into_iter().enumerate() {
                let g = &b.parts[&HumanSurface::Sole];
                let floor = g
                    .positions
                    .iter()
                    .map(|p| p[1])
                    .fold(f32::INFINITY, f32::min);
                assert!(floor.abs() < 1e-5);
                // Distance along the tread within 2 mm of the floor.
                let (lo, hi) = g
                    .positions
                    .iter()
                    .filter(|p| p[1] < 0.002)
                    .fold((1., -1.), |(lo, hi): (f32, f32), p| {
                        (lo.min(p[2]), hi.max(p[2]))
                    });
                widths[i].push(hi - lo);
            }
            extended += usize::from(widths[1].last().unwrap() > widths[0].last().unwrap());
            for (surface, p) in &bent.parts {
                let before = &rigid.parts[surface];
                assert_eq!(p.indices, before.indices);
                assert_eq!(p.uvs, before.uvs);
                for (&n, &q) in p.normals.iter().zip(&p.positions) {
                    assert!(Vec3::from(n).is_normalized() && Vec3::from(q).is_finite());
                }
                for face in p.indices.as_chunks::<3>().0 {
                    let [a, b, c] = face.map(|i| Vec3::from(p.positions[i as usize]));
                    let normal = (b - a).cross(c - a);
                    let expected = face
                        .map(|i| Vec3::from(p.normals[i as usize]))
                        .into_iter()
                        .sum::<Vec3>();
                    if normal.length_squared() > 1e-15 && expected.length_squared() > 1e-6 {
                        peak = peak.max(-normal.normalize().dot(expected.normalize()));
                    }
                }
            }
            let mut opening = Vec3::ZERO;
            let a = &rigid.parts[&HumanSurface::Shoes];
            let b = &bent.parts[&HumanSurface::Shoes];
            // The top row of the folded cuff is duplicated at its crease.
            let rim = b.positions.len() - 3 * (super::super::SIDES + 1);
            for i in rim..rim + super::super::SIDES {
                opening = (Vec3::from(b.positions[i]) - Vec3::from(a.positions[i]))
                    .abs()
                    .max(opening);
            }
            max_delta = max_delta.max(opening.max_element());
        }
        for w in &mut widths {
            w.sort_by(f32::total_cmp);
        }
        eprintln!("SOLE_SUPPORT n=96 lengths_mm={:?} extended={extended} collar_displacement={max_delta} worst_face_flip={peak}",widths.map(|w|[w[4]*1000.,w[48]*1000.,w[91]*1000.]));
        assert!(extended > 86 && max_delta < 0.001);
        assert!(peak < 0.08);
    }
}
