//! One sheet of stamped metal. Neighbouring cells share boundary edges. Only
//! the outside perimeter and the cut edges of the holes have thickness.
use super::*;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Punches {
    pub columns: usize,
    pub rows: usize,
    pub half_opening_m: Vec2,
    pub gauge_m: f32,
    pub oval: bool,
    pub finish_slot: usize,
}

impl Punches {
    pub(super) fn fit(o: &IndoorObject, stand: &Stand, r: &mut impl Rng) -> Self {
        let oval = r.random_bool(0.39);
        let sampled_pairs: usize = if oval {
            r.random_range(1..=2)
        } else {
            r.random_range(2..=3)
        };
        // Even on a narrow custom desk, leave room for the central saddle
        // and a usable opening on either side of it.
        let width = o.size.x - 0.008;
        let column_pairs = (width / 0.10) as usize;
        let columns = 2 * sampled_pairs.min(column_pairs.max(1));
        let rows = r.random_range(2..=3);
        let cell = Vec2::new(width / columns as f32, stand.desk_height_m / rows as f32);
        // Leave a continuous centre web for the swivel saddle and enough metal
        // beside every opening for the tray to support a score.
        let rx = (r.random_range(0.25..0.41) * cell.x).min(cell.x * 0.5 - 0.017);
        let ry = if oval {
            rx * r.random_range(0.32..0.59)
        } else {
            rx
        };
        let ry = ry.min(cell.y * r.random_range(0.25..0.37));
        Self {
            columns,
            rows,
            half_opening_m: Vec2::new(if oval { rx } else { ry }, ry),
            gauge_m: r.random_range(0.0012..0.0021),
            oval,
            finish_slot:
                crate::scene::procedural_indoor::materials::input_housing::Housing::for_object(o)
                    .case_slot_for(Surface::Metal)
                    .expect("registered metal housing stock"),
        }
    }

    pub(super) fn pitch(self, w: f32, h: f32) -> Vec2 {
        Vec2::new(w / self.columns as f32, h / self.rows as f32)
    }

    pub(super) fn center(self, pitch: Vec2, col: usize, row: usize) -> Vec2 {
        pitch
            * Vec2::new(
                col as f32 + 0.5 - self.columns as f32 * 0.5,
                row as f32 + 0.5,
            )
    }

    pub(super) fn build(self, desk: &mut Geometry, w: f32, h: f32, tf: Transform) {
        const N: usize = 16;
        let pitch = self.pitch(w, h);
        let half = 0.5 * pitch;
        let skin = 0.5 * self.gauge_m;
        let corners = [
            half,
            Vec2::new(-half.x, half.y),
            -half,
            Vec2::new(half.x, -half.y),
        ];
        let hole: [Vec2; N] = std::array::from_fn(|i| {
            Vec2::from_angle(std::f32::consts::TAU * i as f32 / N as f32) * self.half_opening_m
        });
        // Make the cell once in its installed orientation. Translation advances
        // its chart in sheet metres, so the grain continues across cell boundaries.
        let mut blank = Geometry::default();
        for (z, n) in [(skin, 1.), (-skin, -1.)] {
            let start = blank.positions.len() as u32;
            for p in corners.iter().chain(&hole) {
                blank.positions.push((tf.rotation * p.extend(z)).to_array());
                blank.normals.push((tf.rotation * (Vec3::Z * n)).to_array());
                blank.uvs.push(p.to_array());
            }
            let mut tri = |a: usize, b: usize, c: usize| {
                let mut indices = [a, b, c].map(|k| start + k as u32);
                if n < 0. {
                    indices.swap(1, 2);
                }
                blank.indices.extend(indices);
            };
            for q in 0..4 {
                for i in q * (N / 4)..(q + 1) * (N / 4) {
                    tri(q, 4 + (i + 1) % N, 4 + i);
                }
                tri(q, (q + 1) % 4, 4 + ((q + 1) * (N / 4)) % N);
            }
        }
        for i in 0..N {
            let (a, b) = (hole[i], hole[(i + 1) % N]);
            let edge = [
                a.extend(skin),
                b.extend(skin),
                b.extend(-skin),
                a.extend(-skin),
            ];
            blank.metric_quad(
                edge.map(|p| tf.rotation * p),
                tf.rotation * (-(a + b)).extend(0.),
            );
        }
        let count = self.columns * self.rows;
        desk.positions.reserve(count * blank.positions.len());
        desk.normals.reserve(count * blank.normals.len());
        desk.uvs.reserve(count * blank.uvs.len());
        desk.indices.reserve(count * blank.indices.len());
        for row in 0..self.rows {
            for col in 0..self.columns {
                let c = self.center(pitch, col, row);
                desk.append_translated(&blank, tf.transform_point(c.extend(0.)), c);
            }
        }
        let edge = |a: Vec2, b: Vec2, n: Vec3, desk: &mut Geometry| {
            let points = [
                a.extend(skin),
                b.extend(skin),
                b.extend(-skin),
                a.extend(-skin),
            ];
            desk.metric_quad(points.map(|p| tf.transform_point(p)), tf.rotation * n);
        };
        for col in 0..self.columns {
            let c = self.center(pitch, col, 0);
            for (y, n) in [(0., Vec3::NEG_Y), (h, Vec3::Y)] {
                edge(
                    Vec2::new(c.x - half.x, y),
                    Vec2::new(c.x + half.x, y),
                    n,
                    desk,
                );
            }
        }
        for row in 0..self.rows {
            let c = self.center(pitch, 0, row);
            for (x, n) in [(-w * 0.5, Vec3::NEG_X), (w * 0.5, Vec3::X)] {
                edge(
                    Vec2::new(x, c.y - half.y),
                    Vec2::new(x, c.y + half.y),
                    n,
                    desk,
                );
            }
        }
    }
}
