//! A loose part or a folded folio rests on the ledge and leans against the
//! desk. The atlas stays upright on both leaves; the reverse uses unprinted stock.
use super::*;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ScorePages {
    pub height_m: f32,
    /// Distance from the upper bearing or fold to the two fore-edges.
    pub wings_m: [f32; 2],
    pub bearing_x_m: f32,
    pub bearing_z_m: f32,
    pub caliper_m: f32,
    pub bottom_kick_m: f32,
    pub crown_m: [f32; 2],
    pub curl_m: [f32; 2],
    /// Horizontal interval in the two-page score atlas.
    pub atlas_u: [f32; 2],
}

pub(super) const LEDGE_Y: f32 = 0.006;

impl ScorePages {
    pub(super) fn fit(o: &IndoorObject, s: &Stand) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"ScoreFit"));
        let w = o.size.x - 0.008;
        let aspect = r.random_range(0.65..0.78);
        let leaves = if s.spread { 2. } else { 1. };
        let height_m = r
            .random_range(0.212_f32..0.312)
            .min(s.desk_height_m - r.random_range(0.010..0.029))
            .min((w - 0.018) / (leaves * aspect));
        let width = height_m * aspect * leaves;
        let left = width
            * if s.spread {
                0.5
            } else {
                r.random_range(0.30..0.70)
            };
        let wings_m = [left, width - left];
        let limit = 0.5 * w - 0.006;
        let (bearing_x_m, bearing_z_m) = if s.open_frame {
            (0., 0.007)
        } else {
            let shift = r.random_range(-limit + left..limit - wings_m[1]);
            if let Some(holes) = s.punches {
                (shift.clamp(-0.014, 0.014), holes.gauge_m * 0.5)
            } else {
                (shift, 0.0055)
            }
        };
        let atlas_u = if s.spread {
            [0., 1.]
        } else if r.random_bool(0.5) {
            [0., 0.5]
        } else {
            [0.5, 1.]
        };
        Self {
            height_m,
            wings_m,
            bearing_x_m,
            bearing_z_m,
            atlas_u,
            caliper_m: r.random_range(0.00018..0.00046),
            bottom_kick_m: s.lip_depth_m * r.random_range(0.055..0.17),
            crown_m: std::array::from_fn(|_| r.random_range(0.0008..0.0078)),
            curl_m: std::array::from_fn(|_| r.random_range(0.001..0.009)),
        }
    }

    // t is the fraction from bearing to fore-edge; v from the ledge to the head.
    pub(super) fn surface(self, side: usize, t: f32, v: f32) -> (Vec3, Vec3, f32) {
        let dx = [-1., 1.][side] * self.wings_m[side];
        let x = self.bearing_x_m + dx * t;
        let twist = self.curl_m[side] * (0.45 + 0.55 * v);
        // A loose sheet bends smoothly over its bearing. A folded score has
        // a crease there and can have different slopes on the facing leaves.
        let arch = 4. * t * (1. - t);
        let slope = 4. * (1. - 2. * t);
        let (arch, slope) = if self.atlas_u == [0., 1.] {
            (arch, slope)
        } else {
            (arch * arch, 2. * arch * slope)
        };
        let z = self.bearing_z_m
            + self.bottom_kick_m * (1. - v)
            + self.crown_m[side] * arch
            + twist * t * t;
        let dz_dx = (self.crown_m[side] * slope + 2. * twist * t) / dx;
        let dz_dy = (0.55 * self.curl_m[side] * t * t - self.bottom_kick_m) / self.height_m;
        let f = (self.wings_m[0] + dx * t) / (self.wings_m[0] + self.wings_m[1]);
        (
            Vec3::new(x, LEDGE_Y + v * self.height_m, z),
            Vec3::new(-dz_dx, -dz_dy, 1.).normalize(),
            self.atlas_u[0] + (self.atlas_u[1] - self.atlas_u[0]) * f,
        )
    }

    pub(super) fn build(self, paper: &mut Geometry, tf: Transform) {
        const STEPS: usize = 4;
        for side in 0..2 {
            let mut previous = [(Vec3::ZERO, Vec3::ZERO, 0.); 2];
            for i in 0..=STEPS {
                let t = if side == 0 {
                    1. - i as f32 / STEPS as f32
                } else {
                    i as f32 / STEPS as f32
                };
                let current = [0., 1.].map(|v| self.surface(side, t, v));
                if i > 0 {
                    let rim = [previous[0], current[0], current[1], previous[1]];
                    let back = rim.map(|(p, _, _)| tf.transform_point(p));
                    let front = back.map(|p| p + tf.rotation * (Vec3::Z * self.caliper_m));
                    let normals = rim.map(|(_, n, _)| tf.rotation * n);
                    let uv = std::array::from_fn(|i| [rim[i].2, if i < 2 { 1. } else { 0. }]);
                    paper.vertex_quad(front, normals, uv);
                    let bare = uv.map(|[u, v]| [0.002 + 0.016 * u, 0.005 + 0.99 * v]);
                    let reversed = [1, 0, 3, 2];
                    paper.vertex_quad(
                        reversed.map(|k| back[k]),
                        reversed.map(|k| -normals[k]),
                        reversed.map(|k| bare[k]),
                    );
                    // Both leaves meet at one shared fold. Close only the real
                    // perimeter. A thin exposed rim samples the unprinted margin.
                    let mut edge = |j: usize, k: usize| {
                        let pts = [front[k], front[j], back[j], back[k]];
                        let n = (pts[1] - pts[0]).cross(pts[2] - pts[0]).normalize();
                        paper.vertex_quad(
                            pts,
                            [n; 4],
                            [[0.002, 0.25], [0.016, 0.25], [0.016, 0.26], [0.002, 0.26]],
                        );
                    };
                    edge(0, 1);
                    edge(2, 3);
                    if side == 0 && i == 1 {
                        edge(3, 0);
                    }
                    if side == 1 && i == STEPS {
                        edge(1, 2);
                    }
                }
                previous = current;
            }
        }
    }
}
