//! One canvas and frame drawing for accessible seats and distant terraces.
use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, materials::exterior};
use std::f32::consts::TAU;

const RIB_DROP: f32 = 0.024;
const RIB_RADIUS: f32 = 0.009;

pub(crate) struct Shade {
    pub(crate) radius: f32,
    /// Outer radius of the pole, in metres. Shared by the shoe, bore and clearance.
    pub(crate) mast: f32,
    pub(crate) edge: f32,
    pub(crate) rise: f32,
    pub(crate) hem: f32,
    pub(crate) ribs: usize,
}

impl Shade {
    pub(crate) fn stock(table: &IndoorObject) -> Self {
        let mut r = stream(
            table.finish_seed.unwrap_or(table.seed),
            u64::from_le_bytes(*b"YardRibs"),
        );
        let radius = r.random_range(1.04..1.64);
        Self {
            radius,
            edge: r.random_range(2.17..2.39),
            rise: r.random_range(0.21..0.48),
            hem: r.random_range(0.03..0.125),
            ribs: [6, 8, 10, 12][r.random_range(0..4)],
            mast: r.random_range(0.022..0.034) + 0.014 * (radius - 1.0),
        }
    }

    /// Keep unoccupied headroom usable. The clearance hulls meet the
    /// furniture at the supported face and include the complete finial.
    pub(crate) fn obstacles(&self, table: &IndoorObject) -> [(Vec3, Vec3); 3] {
        let p = table.position;
        let shoe = Vec3::new(SOCKET_RADIUS, 0., SOCKET_RADIUS);
        let post = Vec3::new(self.mast, 0., self.mast);
        let cloth = Vec3::new(self.radius, 0., self.radius);
        // The rounded ends of the ribs can sit just below a short hem.
        let low = self.edge - self.hem.max(RIB_DROP + RIB_RADIUS);
        [
            (
                p - shoe + Vec3::Y * table.size.y,
                p + shoe + Vec3::Y * (table.size.y + 0.054),
            ),
            (
                p - post + Vec3::Y * (table.size.y + 0.054),
                p + post + Vec3::Y * low,
            ),
            (
                p - cloth + Vec3::Y * low,
                p + cloth + Vec3::Y * (self.edge + self.rise + 0.026),
            ),
        ]
    }

    pub(crate) fn install(&self, a: &mut Assembly, table: &IndoorObject) {
        let seed = table.finish_seed.unwrap_or(table.seed);
        let tf = table.transform();
        // The separate clamping shoe starts flush on the worktop. The post
        // seats inside the shoe rather than going through an uncut tabletop.
        let h = table.size.y;
        let metal = a.part(
            Surface::Metal,
            &exterior::label(Surface::Metal, "other_structure", seed),
        );
        metal.lathe(
            &[
                (SOCKET_RADIUS, h),
                (SOCKET_RADIUS, h + 0.009),
                (self.mast + 0.013, h + 0.019),
                (self.mast + 0.008, h + 0.054),
                (self.mast + 0.0015, h + 0.054),
                (self.mast + 0.0015, h),
            ],
            16,
            tf,
        );
        // A folding frame transfers the load back to a sliding collar.
        // Stay above the lowest hem so this still fits the canopy hull.
        let slide = self.edge + 0.12 * self.rise;
        metal.lathe(
            &[
                (self.mast * 0.93, slide - 0.044),
                (self.mast + 0.012, slide - 0.041),
                (self.mast + 0.012, slide - 0.021),
                (self.mast + 0.024, slide - 0.014),
                (self.mast + 0.024, slide + 0.014),
                (self.mast * 0.93, slide + 0.017),
            ],
            12,
            tf,
        );
        for i in 0..self.ribs {
            let angle = TAU * i as f32 / self.ribs as f32;
            let [start, end] = [(self.mast + 0.014, slide), self.elbow()]
                .map(|(r, h)| tf.transform_point(Vec3::new(angle.cos() * r, h, angle.sin() * r)));
            metal.tube(&[start, end], 0.007, 5);
        }
        self.build(a, tf, seed, h);
    }

    fn elbow(&self) -> (f32, f32) {
        (self.radius * 0.52, self.edge + 0.68 * self.rise - 0.029)
    }

    pub(crate) fn build(&self, a: &mut Assembly, tf: Transform, seed: u64, mast_base: f32) {
        let label = |s| exterior::label(s, "other_structure", seed);
        let peak = self.edge + self.rise;
        let hub = (self.mast + 0.008).max(0.040);
        let metal = a.part(Surface::Metal, &label(Surface::Metal));
        metal.lathe(
            &[
                (self.mast, mast_base),
                (self.mast, peak - 0.062),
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
        let (mid, knee) = self.elbow();
        for i in 0..self.ribs {
            let angle = TAU * i as f32 / self.ribs as f32;
            metal.tube(
                &[
                    rim(angle, hub, peak - 0.025),
                    rim(angle, mid, knee),
                    rim(angle, self.radius - 0.012, self.edge - RIB_DROP),
                ],
                RIB_RADIUS,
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
