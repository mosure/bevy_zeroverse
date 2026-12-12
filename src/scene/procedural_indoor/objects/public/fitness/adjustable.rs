//! Benches in their installed pose. The frame meets the upholstery from
//! below. Both the hinge and the stay attach to the tilted rail itself.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline;

pub(super) const VERSION: u32 = 465;

#[derive(Serialize)]
pub(super) struct Bench {
    fixed: bool,
    front_width: f32,
    feet: [f32; 2],
    rake: f32,
    gap: f32,
    head_taper: f32,
    seat_taper: f32,
    rounding: f32,
    stay: f32,
    cover: Surface,
}

impl Bench {
    pub(super) fn sample(o: &IndoorObject, fit: &BenchFit) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BenchRig"));
        let mut finish = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"BenchPad"),
        );
        let fixed = fit.tilt == 0. && r.random_bool(0.62);
        Self {
            fixed,
            // Short T-feet leave space for the lifter's stance.
            front_width: o.size.x
                * if r.random_bool(0.44) {
                    r.random_range(0.48..0.73)
                } else {
                    r.random_range(0.82..1.)
                },
            feet: [
                -r.random_range(0.30..0.396) * o.size.z,
                r.random_range(0.31..0.39) * o.size.z,
            ],
            rake: r.random_range(0.0..0.115),
            gap: if fixed {
                0.
            } else {
                r.random_range(0.017..0.05)
            },
            head_taper: if fixed { 0. } else { r.random_range(0.0..0.33) },
            seat_taper: r.random_range(0.0..0.32),
            rounding: r.random_range(4.0..12.),
            stay: r.random_range(0.54..0.74),
            cover: if finish.random_bool(0.76) {
                Surface::Leather
            } else {
                Surface::Rubber
            },
        }
    }

    fn back(&self, o: &IndoorObject, fit: &BenchFit) -> Transform {
        Transform::from_xyz(0., fit.seat_y, -0.14 * o.size.z)
            .with_rotation(Quat::from_rotation_x(-fit.tilt))
    }

    fn cushion(&self, g: &mut Geometry, size: Vec3, tf: Transform, taper: f32) {
        // Taper only the far end, leaving full support at the hinge.
        let ring = housing_outline(self.rounding);
        let outline: [_; 16] = std::array::from_fn(|i| {
            let p = ring[i * 2];
            Vec2::new(p.x * (1. - taper * p.y.max(0.)), p.y)
        });
        let half = size.xz() * 0.5;
        let inset = Vec2::splat(size.y * 0.19);
        g.padded_housing_outline(
            &[
                (-size.y, half - inset),
                (-size.y * 0.78, half),
                (-size.y * 0.27, half),
                (0., half - inset),
            ],
            &outline,
            tf,
        );
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, fit: &BenchFit) {
        let l = o.kind.class_name();
        let s = o.size;
        let rear = self.back(o, fit);
        let length = s.z * 0.615;
        let datum = fit.seat_y - fit.pad;
        let top = datum - 0.075;
        let beam = top - 0.030;
        let frame = fit.frame;

        if self.fixed {
            self.cushion(
                a.part(self.cover, l),
                Vec3::new(fit.width, fit.pad, s.z * 0.95),
                Transform::from_xyz(0., fit.seat_y, 0.),
                0.,
            );
            for z in self.feet {
                a.box_part(
                    frame,
                    l,
                    Vec3::new(0., top + 0.0375, z),
                    Vec3::new(0.070, 0.077, 0.09),
                    0.003,
                );
            }
        } else {
            let seat_end = rear.translation.z - self.gap;
            let start = -s.z * 0.475;
            self.cushion(
                a.part(self.cover, l),
                Vec3::new(fit.seat_width, fit.pad, seat_end - start),
                Transform::from_xyz(0., fit.seat_y, (start + seat_end) * 0.5)
                    .with_rotation(Quat::from_rotation_y(PI)),
                self.seat_taper,
            );
            a.box_part(
                frame,
                l,
                Vec3::new(0., top + 0.0375, (start + seat_end) * 0.5),
                Vec3::new(0.068, 0.077, (seat_end - start) * 0.72),
                0.004,
            );
            self.cushion(
                a.part(self.cover, l),
                Vec3::new(fit.width, fit.pad, length),
                rear.mul_transform(Transform::from_xyz(0., 0., length * 0.5)),
                self.head_taper,
            );
            let rail = |t| rear.transform_point(Vec3::new(0., -fit.pad - 0.019, t * length));
            a.part(frame, l).cuboid(
                Vec3::new(0.050, 0.040, length * 0.94),
                0.002,
                Transform::from_translation(rail(0.49)).with_rotation(rear.rotation),
            );
            let pin = rail(0.05);
            for sign in [-1., 1.] {
                let dz = pin.y - top;
                a.box_part(
                    frame,
                    l,
                    Vec3::new(sign * 0.031, top + 0.5 * dz, pin.z),
                    Vec3::new(0.011, dz + 0.015, 0.046),
                    0.002,
                );
            }
            a.part(Surface::Chrome, l)
                .rod(pin - Vec3::X * 0.045, pin + Vec3::X * 0.045, 0.011);
            let upper = rail(self.stay);
            let bottom = Vec3::new(
                0.,
                top - 0.003,
                if fit.tilt > 0. { self.feet[1] } else { upper.z },
            );
            a.part(frame, l).tube(&[bottom, upper], 0.014, 12);
        }

        a.box_part(
            frame,
            l,
            Vec3::new(0., beam, 0.),
            Vec3::new(0.064, 0.060, s.z * 0.82),
            0.004,
        );
        for (z, width) in self.feet.into_iter().zip([self.front_width, s.x]) {
            let foot = Vec3::new(0., 0.042, z);
            a.box_part(
                frame,
                l,
                foot,
                Vec3::new(width - 0.024, 0.054, 0.061),
                0.004,
            );
            let rise = Vec3::new(0., beam, z - z.signum() * self.rake) - foot;
            a.part(frame, l).cuboid(
                Vec3::new(0.051, rise.length(), 0.052),
                0.003,
                Transform::from_translation(foot + rise * 0.5)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Y, rise.normalize())),
            );
            for side in [-1., 1.] {
                a.box_part(
                    Surface::Rubber,
                    l,
                    Vec3::new(side * (width * 0.5 - 0.032), 0.038, z),
                    Vec3::new(0.064, 0.076, 0.074),
                    0.006,
                );
            }
        }
    }
}
