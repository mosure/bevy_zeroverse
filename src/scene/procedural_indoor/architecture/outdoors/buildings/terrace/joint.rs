//! Movement joints are recessed between neighboring walls. Leaving the
//! gap open all the way through the building exposes slivers of sky at
//! alternating pixels, especially when a camera moves along the street.
use super::*;

pub(super) const GAP: f32 = 0.024;

#[derive(Clone, Copy)]
pub(super) struct End {
    pub setback: f32,
    pub front_h: f32,
    pub back_h: f32,
}

impl End {
    fn height(self, z: f32, depth: f32) -> f32 {
        self.front_h + (self.back_h - self.front_h) * (z - self.setback) / (depth - self.setback)
    }

    pub fn close(self, a: &mut Assembly, face: &Face, next: Self, depth: f32) {
        // The folded strip returns 8 mm inside each wall. Recess both
        // faces and the top so no patch shares a plane with a façade.
        // A chord between the lower roof heights stays below both roofs
        // even when their slopes cross.
        let x = 0.5 * GAP + 0.008;
        let front = self.setback.max(next.setback) + 0.019;
        let rear = depth - 0.019;
        let section = |z| {
            let h = self.height(z, depth).min(next.height(z, depth)) - 0.007;
            [
                Vec2::new(-x, 0.),
                Vec2::new(x, 0.),
                Vec2::new(x, h),
                Vec2::new(-x, h),
            ]
            .map(|p| face.point(p, z))
        };
        let near = section(front);
        let far = section(rear);
        let metal = a.part(Surface::Metal, "other_structure");
        metal.metric_quad(near, face.normal);
        metal.metric_quad(far, -face.normal);
        metal.metric_quad([near[3], near[2], far[2], far[3]], Vec3::Y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::outdoors::qualification::check,
        envelope::{courtyard::OPEN_EDGE_VERSION, ray_triangle},
    };

    fn trace(mesh: &Assembly, start: Vec3, dir: Vec3) -> Option<f32> {
        mesh.parts
            .values()
            .flat_map(|g| {
                g.indices.as_chunks::<3>().0.iter().filter_map(|t| {
                    ray_triangle(
                        start,
                        dir,
                        t.map(|i| Vec3::from_array(g.positions[i as usize])),
                    )
                })
            })
            .min_by(f32::total_cmp)
    }

    #[test]
    fn patio_party_walls_close_the_daylight_gap_under_both_roofs() {
        let mut gaps = 0;
        let mut rays = 0;
        for seed in 0..48 {
            let mut r = stream(seed, 0xb4a5);
            let row = Terrace {
                center: Vec2::new(8., -13.),
                size: Vec2::new(r.random_range(7.1..12.5), r.random_range(2.9..6.1)),
                front: Vec2::from_angle(r.random_range(0.0..std::f32::consts::TAU)),
                apron: 1.3,
                eaves_limit: r.random_range(4.0..10.2),
                seed,
                finish_seed: r.random(),
            };
            let mut stock = stream(row.seed, 0x5445_5252_4143_4553);
            let plots = (row.size.x / stock.random_range(2.65..4.30))
                .round()
                .clamp(1., 4.) as usize;
            let widths: Vec<f32> = (0..plots).map(|_| stock.random_range(0.82..1.18)).collect();
            let total: f32 = widths.iter().sum();
            let mut before = Assembly::default();
            let mut after = Assembly::default();
            build(&mut before, &row, OPEN_EDGE_VERSION - 1);
            build(&mut after, &row, OPEN_EDGE_VERSION);
            check(&after);
            let normal = row.front.extend(0.).xzy();
            let mut u = -row.size.x * 0.5;
            for w in &widths[..plots - 1] {
                u += row.size.x * w / total;
                gaps += 1;
                for dx in [-0.011, 0., 0.011] {
                    let xz = row.center + row.axis() * (u + dx);
                    let center = xz.extend(1.32).xzy();
                    for side in [-normal, normal] {
                        let start = center + side * (0.5 * row.size.y + 1.);
                        assert!(trace(&before, start, -side).is_none());
                        let hit = trace(&after, start, -side).expect("unsealed party wall");
                        assert!((1.01..1.34).contains(&hit), "{seed} {hit}");
                        rays += 1;
                    }
                    let high = center.with_y(row.eaves_limit + 1.);
                    assert!(trace(&before, high, Vec3::NEG_Y).is_none());
                    assert!(trace(&after, high, Vec3::NEG_Y).is_some());
                    rays += 1;
                }
            }
        }
        eprintln!("{rays} formerly exposed rays through {gaps} movement joints");
        assert!(gaps >= 72 && rays == gaps * 9);
    }
}
