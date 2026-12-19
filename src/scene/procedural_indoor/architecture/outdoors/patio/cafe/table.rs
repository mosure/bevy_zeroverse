//! A table seen through a window. The worktop always contains the
//! original service disk. The corners of a square top project between
//! diners and never move the sockets, plates or chairs.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_outline_at;

#[derive(Clone, Copy, Debug)]
pub(super) struct Table {
    pub(super) thickness: f32,
    power: f32,
    aspect: f32,
    yaw: f32,
    foot: Foot,
    section: f32,
}

#[derive(Clone, Copy, Debug)]
enum Foot {
    Bell,
    Star(usize),
    Frame,
}

impl Table {
    pub(super) fn sample(r: &mut impl Rng, first: f32, count: i32) -> Self {
        let power = match r.random_range(0..10) {
            0..4 => 2.,
            4..6 => r.random_range(2.8..5.2),
            _ => r.random_range(6.0..14.),
        };
        let aspect = if r.random_bool(if count == 2 { 0.58 } else { 0.24 }) {
            r.random_range(1.06..1.22)
        } else {
            1.
        };
        let foot = match r.random_range(0..10) {
            0..4 => Foot::Bell,
            4..7 => Foot::Star(if r.random_bool(0.40) { 3 } else { 4 }),
            _ => Foot::Frame,
        };
        Self {
            foot,
            power,
            aspect,
            thickness: r.random_range(0.024..0.046),
            section: r.random_range(0.039..0.064),
            yaw: first + r.random_range(-0.11..0.11),
        }
    }

    pub(super) fn measure(self, out: &mut Vec<(&'static str, f32)>) {
        out.extend([
            ("exterior_patio_table_exponent", self.power),
            ("exterior_patio_table_aspect", self.aspect),
            (
                "exterior_patio_table_feet",
                match self.foot {
                    Foot::Bell => 1.,
                    Foot::Star(count) => count as f32,
                    Foot::Frame => 4.,
                },
            ),
        ]);
    }

    fn outline(self, radius: f32) -> [Vec2; 24] {
        let axes = Vec2::new(self.aspect, 1.) * radius;
        housing_outline_at::<24>(self.power).map(|p| p * axes)
    }

    pub(super) fn build(self, a: &mut Assembly, setting: &Setting, seed: u64, mut tf: Transform) {
        tf.rotate_local_y(self.yaw);
        let underside = setting.height - self.thickness;
        let r = setting.radius;
        let frame = if matches!(self.foot, Foot::Frame) && setting.seat_stock == Surface::WoodEdge {
            Surface::WoodEdge
        } else {
            Surface::Metal
        };
        let g = a.part(frame, &exterior::label(frame, "table", seed));
        let shaft = setting
            .shade
            .as_ref()
            .map_or(self.section, |s| self.section.max(s.mast + 0.009));
        match self.foot {
            Foot::Bell => {
                let foot = r * 0.37 + 1.6 * self.section;
                g.lathe(
                    &[
                        (foot, 0.),
                        (foot, self.section * 0.48),
                        (shaft * 1.45, 0.083),
                        (shaft, 0.118),
                        (shaft, underside - 0.03),
                        (shaft * 2.15, underside),
                    ],
                    16,
                    tf,
                );
            }
            Foot::Star(n) => {
                g.lathe(
                    &[
                        (shaft * 1.2, 0.),
                        (shaft * 1.2, 0.074),
                        (shaft, 0.097),
                        (shaft, underside - 0.03),
                        (shaft * 1.82, underside),
                    ],
                    12,
                    tf,
                );
                for i in 0..n {
                    let at = tf
                        * Transform::from_rotation(Quat::from_rotation_y(
                            TAU * i as f32 / n as f32,
                        ));
                    let reach = r * 0.69;
                    let start = shaft * 0.75;
                    plank(
                        g,
                        Vec3::new(self.section, 0.046, reach - start),
                        0.004,
                        at * Transform::from_xyz(0., 0.023, (reach + start) * 0.5),
                    );
                }
            }
            Foot::Frame => {
                let leg = self.section;
                let x = r * self.aspect * 0.54;
                let z = r * 0.54;
                for sign in [-1., 1.] {
                    for y in [-z, z] {
                        plank(
                            g,
                            Vec3::new(leg, underside, leg),
                            0.003,
                            tf * Transform::from_xyz(sign * x, underside * 0.5, y),
                        );
                    }
                    let drop = underside - 0.033;
                    g.cuboid(
                        Vec3::new(x * 2., 0.064, leg * 0.6),
                        0.,
                        tf * Transform::from_xyz(0., drop, z * sign),
                    );
                    g.cuboid(
                        Vec3::new(leg * 0.6, 0.064, z * 2.),
                        0.,
                        tf * Transform::from_xyz(x * sign, drop, 0.),
                    );
                }
                if setting.shade.is_some() {
                    // A socket below a pierced four-leg top carries the post.
                    g.lathe(
                        &[
                            (0., underside - 0.052),
                            (shaft, underside - 0.052),
                            (shaft, underside - 0.009),
                            (shaft + 0.023, underside),
                        ],
                        12,
                        tf,
                    );
                }
            }
        }
        let top = a.part(setting.top, &exterior::label(setting.top, "table", seed));
        let profile = self.outline(r);
        let mount = tf * Transform::from_xyz(0., setting.height - self.thickness * 0.5, 0.);
        if let Some(shade) = &setting.shade {
            self.pierced(top, mount, &profile, shade.mast);
        } else {
            top.profile_slab(&profile, self.thickness, 0.005, mount);
        }
    }

    fn pierced(self, g: &mut Geometry, tf: Transform, outline: &[Vec2; 24], mast: f32) {
        let profile = Geometry::slab_profile(outline, self.thickness, 0.005);
        g.slab_edge(outline, self.thickness, profile, &tf);
        let half = self.thickness * 0.5;
        // Even around a square slab, the bore has *uniform* angles. Its
        // apothem clears the circular post. Map both caps in table space.
        let inner = housing_outline_at::<24>(2.).map(|p| p * (mast + 0.003));
        let at = |p: Vec2, y| tf.transform_point(Vec3::new(p.x, y, p.y));
        for i in 0..24 {
            let j = (i + 1) % 24;
            let [a, b] = [inner[i], inner[j]];
            let [c, d] = [outline[j] * profile.1, outline[i] * profile.1];
            let up = tf.rotation * Vec3::Y;
            for (uv, h, n) in [([a, b, c, d], half, up), ([d, c, b, a], -half, -up)] {
                g.vertex_quad(uv.map(|p| at(p, h)), [n; 4], uv.map(|p| p.to_array()));
            }
            g.metric_quad(
                [at(a, -half), at(b, -half), at(b, half), at(a, half)],
                tf.rotation * -(a + b).extend(0.).xzy(),
            );
        }
    }
}
