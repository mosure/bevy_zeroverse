//! Pressed longitudinal paddles fastened to the inside of a faceted drum.
use super::*;

#[derive(Clone, Copy)]
pub(in super::super) struct Lifters {
    pub(super) count: usize,
    pub(super) half_angle: f32,
    height_fraction: f32,
}

impl Lifters {
    pub(in super::super) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"WashRibs"),
        );
        Self {
            count: if r.random_bool(0.24) { 4 } else { 3 },
            half_angle: r.random_range(0.077..0.146),
            height_fraction: r.random_range(0.065..0.115),
        }
    }

    pub(super) fn build(self, g: &mut Geometry, origin: Vec3, p: &Pocket) {
        let radius = p.radius_m * 1.08;
        let front = -0.118;
        let back = -p.depth_m + 0.028;
        let taper = (front - back) * 0.14;
        for i in 0..self.count {
            let theta = p.phase_rad + i as f32 * TAU / self.count as f32;
            let section = |width: f32, height: f32| {
                [(-1., 0.), (-width, height), (width, height), (1., 0.)].map(|(side, h)| {
                    let phi = theta + side * self.half_angle;
                    // Fit the foot to the actual flat barrel sheet at this angle.
                    let wall = super::wall_radius(radius, phi);
                    origin + (Vec2::from_angle(phi) * (wall - h * radius)).extend(0.)
                })
            };
            let tip = section(0.29, self.height_fraction * 0.34);
            let crest = section(0.46, self.height_fraction);
            let rows = [
                (tip, back),
                (crest, back + taper),
                (crest, front - taper),
                (tip, front),
            ]
            .map(|(points, z)| points.map(|p| p + Vec3::Z * z));
            let inside = -Vec2::from_angle(theta).extend(0.);
            for pair in rows.windows(2) {
                for j in 0..3 {
                    g.metric_quad(
                        [pair[0][j], pair[0][j + 1], pair[1][j + 1], pair[1][j]],
                        inside,
                    );
                }
            }
            g.metric_quad(rows[0], Vec3::NEG_Z);
            g.metric_quad(rows[3], Vec3::Z);
        }
    }
}
