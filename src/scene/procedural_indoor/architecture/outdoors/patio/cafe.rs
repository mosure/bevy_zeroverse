use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

pub(super) struct Setting {
    top: Surface,
    pub(super) radius: f32,
    pub(super) height: f32,
    seat_stock: Surface,
    pub(super) seats: Vec<Seat>,
    pub(super) shade: Option<Shade>,
}

pub(super) struct Seat {
    center: Vec2,
    yaw: f32,
    width: f32,
    height: f32,
    back: f32,
}

pub(super) struct Shade {
    pub(super) radius: f32,
    edge: f32,
    rise: f32,
    hem: f32,
    ribs: usize,
}

impl Setting {
    pub(super) fn sample(r: &mut impl Rng, lot_width: f32) -> Self {
        let radius = r.random_range(0.34..0.56);
        let height = r.random_range(0.72..0.79);
        let count = r.random_range(2..=4);
        let first = r.random_range(0.0..TAU);
        let width = r.random_range(0.37..0.46);
        let seat_height = r.random_range(0.43..0.475);
        let back = r.random_range(0.76..0.89);
        let seats = (0..count)
            .map(|i| {
                let phase = first + i as f32 * TAU / count as f32 + r.random_range(-0.17..0.17);
                let center = Vec2::new(phase.sin(), phase.cos())
                    * (radius + width * 0.5 + r.random_range(0.12..0.24));
                Seat {
                    center,
                    yaw: phase + PI + r.random_range(-0.15..0.15),
                    width,
                    height: seat_height,
                    back,
                }
            })
            .collect();
        let max_shade = (lot_width * 0.5 - 0.08).min(1.64);
        let shade = (max_shade >= 1.0 && r.random_bool(0.60)).then(|| Shade {
            radius: r.random_range(0.98..=max_shade),
            edge: r.random_range(2.10..2.34),
            rise: r.random_range(0.26..0.47),
            hem: r.random_range(0.024..0.118),
            ribs: [6, 8, 10][r.random_range(0..3)],
        });
        Self {
            top: [Surface::Metal, Surface::WoodEdge, Surface::Concrete][r.random_range(0..3)],
            radius,
            height,
            seats,
            seat_stock: if r.random_bool(0.52) {
                Surface::WoodEdge
            } else {
                Surface::Paint
            },
            shade,
        }
    }

    pub(super) fn clear_radius(&self) -> f32 {
        self.seats
            .iter()
            .map(|s| s.center.length() + s.width * 0.72 + 0.22)
            .fold(self.shade.as_ref().map_or(0., |s| s.radius), f32::max)
    }

    pub(super) fn build(&self, a: &mut Assembly, seed: u64, tf: Transform) {
        let part = |s, name| exterior::label(s, name, seed);
        let foot = self.radius * 0.56;
        let pedestal = a.part(Surface::Metal, &part(Surface::Metal, "table"));
        pedestal.lathe(
            &[
                (foot, 0.),
                (foot, 0.026),
                (0.069, 0.076),
                (0.049, 0.11),
                (0.049, self.height - 0.055),
                (0.115, self.height - 0.033),
            ],
            16,
            tf,
        );
        // A real central bore takes the parasol pole in the shaded stock.
        let bore = if self.shade.is_some() { 0.025 } else { 0. };
        let r = self.radius;
        let h = self.height;
        let stock = a.part(self.top, &part(self.top, "table"));
        stock.lathe(
            &[
                (bore, h - 0.033),
                (r - 0.008, h - 0.033),
                (r, h - 0.026),
                (r, h - 0.006),
                (r - 0.006, h),
                (bore, h),
                (bore, h - 0.033),
            ],
            24,
            tf,
        );
        for seat in &self.seats {
            seat.build(a, tf, seed, self.seat_stock);
        }
        if let Some(shade) = &self.shade {
            shade.build(a, tf, seed, self.height);
        }
    }
}

impl Seat {
    fn build(&self, a: &mut Assembly, tf: Transform, seed: u64, stock: Surface) {
        let frame = Transform::from_translation(tf.transform_point(self.center.extend(0.).xzy()))
            .with_rotation(tf.rotation * Quat::from_rotation_y(self.yaw));
        let (w, h) = (self.width, self.height);
        let metal = a.part(
            Surface::Metal,
            &exterior::label(Surface::Metal, "chair", seed),
        );
        let leg = 0.014;
        for x in [-1_f32, 1.] {
            // Bent side frames support the seat and continue up its back.
            let side =
                |across: f32, y, z: f32| frame.transform_point(Vec3::new(x * across * w, y, z * w));
            metal.tube(
                &[
                    side(0.45, leg, 0.40),
                    side(0.37, h - 0.04, 0.33),
                    side(0.37, h - 0.04, -0.34),
                    side(0.44, leg, -0.43),
                ],
                leg,
                7,
            );
            metal.tube(
                &[
                    side(0.37, h - 0.04, -0.34),
                    side(0.38, self.back - 0.028, -0.49),
                ],
                leg,
                7,
            );
            for (across, depth) in [(0.45, 0.40), (0.44, -0.43)] {
                metal.lathe(
                    &[(0.017, 0.), (0.017, 0.020), (leg, 0.024)],
                    7,
                    Transform::from_translation(side(across, 0., depth)),
                );
            }
        }
        let boards = a.part(stock, &exterior::label(stock, "chair", seed));
        let pitch = 0.88 * w / 3.;
        for i in -1..=1 {
            let at = frame.transform_point(Vec3::new(0., h - 0.017, i as f32 * pitch));
            boards.cuboid(
                Vec3::new(w, 0.034, pitch - 0.009),
                0.006,
                Transform::from_translation(at).with_rotation(frame.rotation),
            );
        }
        let back = frame.transform_point(Vec3::new(0., self.back - 0.061, -0.49 * w));
        boards.cuboid(
            Vec3::new(w, 0.116, 0.028),
            0.009,
            Transform::from_translation(back)
                .with_rotation(frame.rotation * Quat::from_rotation_x(-0.15)),
        );
    }
}

impl Shade {
    fn build(&self, a: &mut Assembly, tf: Transform, seed: u64, table_height: f32) {
        let label = |s| exterior::label(s, "other_structure", seed);
        let peak = self.edge + self.rise;
        let hub = 0.040;
        let metal = a.part(Surface::Metal, &label(Surface::Metal));
        metal.lathe(
            &[
                (0.021, table_height - 0.034),
                (0.021, peak - 0.062),
                (hub, peak - 0.035),
                (hub, peak + 0.012),
                (0., peak + 0.025),
            ],
            12,
            tf,
        );
        let rim = |theta: f32, r: f32, h: f32| {
            tf.transform_point(Vec3::new(theta.cos() * r, h, theta.sin() * r))
        };
        for i in 0..self.ribs {
            let angle = TAU * i as f32 / self.ribs as f32;
            metal.tube(
                &[
                    rim(angle, hub, peak - 0.025),
                    rim(
                        angle,
                        self.radius * 0.52,
                        self.edge + 0.68 * self.rise - 0.029,
                    ),
                    rim(angle, self.radius - 0.012, self.edge - 0.024),
                ],
                0.009,
                5,
            );
        }
        let fabric = exterior::shade_labels(seed);
        for i in 0..self.ribs {
            let canvas = a.part(Surface::FabricAlt, &fabric[i % 2]);
            let a = TAU * i as f32 / self.ribs as f32;
            let b = TAU * (i + 1) as f32 / self.ribs as f32;
            let band = |g: &mut Geometry, inner, y0, outer, y1, normal| {
                g.metric_quad(
                    [
                        rim(a, inner, y0),
                        rim(b, inner, y0),
                        rim(b, outer, y1),
                        rim(a, outer, y1),
                    ],
                    normal,
                );
            };
            let mid = self.radius * 0.52;
            let ridge = self.edge + self.rise * 0.68;
            for (y, normal) in [(0., Vec3::Y), (-0.012, Vec3::NEG_Y)] {
                band(canvas, hub, peak + y, mid, ridge + y, normal);
                band(canvas, mid, ridge + y, self.radius, self.edge + y, normal);
            }
            let normal = tf.rotation * Vec3::new(((a + b) * 0.5).cos(), 0., ((a + b) * 0.5).sin());
            // A turned hem closes the two faces. Keep the lower lip inside the
            // lot even on stock with a long drop.
            let lip = self.edge - self.hem;
            band(canvas, self.radius, self.edge, self.radius, lip, normal);
            band(
                canvas,
                self.radius,
                self.edge - 0.012,
                self.radius - 0.007,
                lip,
                -normal,
            );
            band(
                canvas,
                self.radius - 0.007,
                lip,
                self.radius,
                lip,
                Vec3::NEG_Y,
            );
        }
    }
}
