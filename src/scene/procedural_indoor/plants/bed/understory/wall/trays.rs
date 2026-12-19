//! Trays spanning wall uprights. Their growth may fill individual tiers
//! or hang freely from a single high planting.
use super::*;
#[derive(serde::Serialize)]
pub(super) struct Trays {
    pub(super) finish: Surface,
    uprights: usize,
    rail_depth_m: f32,
    pub(super) lip_m: f32,
    pub(super) medium: soil::Medium,
    pub(super) pigment: Option<usize>,
    pub(super) rows: Vec<Row>,
}

impl Trays {
    pub(super) fn sample(o: &IndoorObject, collection: Collection, hanging: bool) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"Planters"));
        let finish = [
            Surface::Metal,
            Surface::Terracotta,
            Surface::WoodEdge,
            Surface::Concrete,
        ][r.random_range(0..4)];
        let uprights = (o.size.x / r.random_range(1.12..1.47)).ceil().clamp(2., 4.) as usize;
        let rail_depth_m = r.random_range(0.023..0.042);
        let depth = o.size.z * r.random_range(0.41..0.53);
        let lip_m = r.random_range(0.009..0.015);
        let pigment = r.random_bool(0.57).then(|| exterior::petal_slot(o.seed));
        let tiers = if hanging {
            1
        } else {
            (o.size.y / r.random_range(0.30..0.53))
                .round()
                .clamp(2., 5.) as usize
        };
        let pitch = o.size.y / tiers as f32;
        let height = (pitch * r.random_range(0.31..0.43)).clamp(0.097, 0.163);
        let shift = if r.random_bool(0.46) {
            r.random_range(0.04..0.13)
        } else {
            0.
        };
        let half = o.size.x * 0.5;
        let back = -o.size.z * 0.5 + rail_depth_m - 0.002;
        let grow = nursery::Stock::sample(o.seed, collection, pigment.is_some());
        // Paired racks have their own vertical spacing and offset. Two posts
        // must always reach each box, including both sides of a stagger.
        let split = o.size.x > 2.43 && r.random_bool(0.41);
        let lanes = if split { 2 } else { 1 };
        let offset = pitch * r.random_range(0.22..0.61);
        let gap = r.random_range(0.044..0.17);
        let mut rows = Vec::with_capacity(lanes * tiers);
        for lane in 0..lanes {
            let lift = if hanging {
                // Fit the box above the hanging stems. The two halves can
                // sit at different heights without needing a connecting shelf.
                (o.size.y - height - r.random_range(0.21..0.39)).max(0.28)
            } else if split && lane == 1 {
                offset
            } else {
                0.
            };
            let spacing = (o.size.y - lift) / tiers as f32;
            let h = height.min(0.43 * spacing);
            for tier in 0..tiers {
                let inset = o.size.x * shift * r.random_range(0.5..1.);
                let x0 = if lane == 1 {
                    gap
                } else {
                    -half + if tier % 2 == 0 { inset } else { 0. }
                };
                let x1 = if split && lane == 0 {
                    -gap
                } else {
                    half - if tier % 2 == 1 { inset } else { 0. }
                };
                let y = lift + tier as f32 * spacing;
                let mut row = Row {
                    min_m: Vec3::new(x0, y, back),
                    max_m: Vec3::new(x1, y + h, back + depth),
                    plants: Vec::new(),
                };
                grow.plant(&mut row, spacing - h, tiers * lanes, rows.len());
                if hanging {
                    // Some newly planted gaps between older strands. Anchor
                    // each high box with at least one established runner.
                    let phase = r.random_range(-PI..PI);
                    let freq = r.random_range(1.65..5.2);
                    let crown = r.random_range(0..row.plants.len());
                    let growth = r.random_range(0.55..1.);
                    for (i, p) in row.plants.iter_mut().enumerate() {
                        let root = p.cluster.root;
                        let drift = 0.5 + 0.5 * (phase + freq * root.x).sin();
                        p.spread_m = p
                            .spread_m
                            .max(0.26_f32.min((root.x - x0).min(x1 - root.x) * 0.94));
                        let length = if i == crown {
                            r.random_range(0.70..1.)
                        } else if r.random_bool(f64::from(growth * (1. - 0.50 * drift))) {
                            (1. - 0.54 * drift) * r.random_range(0.35..1.)
                        } else {
                            0.
                        };
                        p.trail_m = (root.y - 0.018) * length;
                    }
                }
                rows.push(row);
            }
        }
        Self {
            finish,
            uprights: if split { 4 } else { uprights },
            rail_depth_m,
            lip_m,
            medium: soil::Medium::sample(o),
            pigment,
            rows,
        }
    }

    pub(super) fn rails(&self, o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        for i in 0..self.uprights {
            let x = (i as f32 / (self.uprights - 1) as f32 - 0.5) * o.size.x * 0.62;
            let (mut low, mut high) = (o.size.y, 0_f32);
            for row in &self.rows {
                if (row.min_m.x..row.max_m.x).contains(&x) {
                    low = low.min(row.min_m.y + 0.012);
                    high = high.max(row.max_m.y - 0.021);
                }
            }
            debug_assert!(high > low);
            emit(
                Vec3::new(x, (low + high) * 0.5, (self.rail_depth_m - o.size.z) * 0.5),
                Vec3::new(0.041, high - low, self.rail_depth_m),
            );
        }
    }

    pub(super) fn sight_boxes(&self, o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        self.rails(o, |c, s| emit(c, s * 0.5));
        for r in &self.rows {
            emit((r.min_m + r.max_m) * 0.5, (r.max_m - r.min_m) * 0.5);
            for p in &r.plants {
                p.sight_box(o.size.z * 0.5, &mut emit);
            }
        }
    }
}
