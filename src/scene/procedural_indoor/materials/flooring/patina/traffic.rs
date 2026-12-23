//! Short wear tracks at actual portals, independent of transient occupants,
//! visibility and rig placement. Rasterize only the neighbourhood of each door.
use super::*;

pub(super) fn field(scene: &IndoorManifest, chart: &Chart, seed: u64) -> Vec<f32> {
    let mut field = vec![0.; chart.side * chart.side];
    let mut r = stream(seed, u64::from_le_bytes(*b"Footfall"));
    let mut mark = |point: Vec2, normal: Vec2, width: f32| {
        // Not every doorway is busy. Vary the approach angle and offset,
        // keeping the narrowest section inside the clear opening.
        if r.random_bool(0.22) {
            return;
        }
        let half = width.min(1.65) * r.random_range(0.37..0.67);
        let offset = r.random_range(-0.16..0.16) * width;
        let point = point + normal.perp() * offset;
        let origin = chart.frame.transform_point2(Vec2::new(point.x, -point.y));
        let axis = chart
            .frame
            .transform_vector2(Vec2::new(normal.x, -normal.y));
        Track {
            origin,
            axis,
            half,
            reach: r.random_range(1.1..3.15),
            curve: r.random_range(-0.33..0.33),
            amount: r.random_range(0.35..1.),
        }
        .paint(chart, &mut field);
    };
    mark(
        Vec2::new(scene.door_x, scene.room_size.z * 0.5),
        Vec2::Y,
        scene.entry_width(),
    );
    if let Some(program) = &scene.program {
        for p in program.partitions.iter().filter(|p| p.has_portal()) {
            let normal = if p.axis == 0 { Vec2::X } else { Vec2::Y };
            mark(p.position(p.door_center, 0.).xz(), normal, p.door_width);
        }
    }
    field
}

struct Track {
    origin: Vec2,
    axis: Vec2,
    half: f32,
    reach: f32,
    curve: f32,
    amount: f32,
}

impl Track {
    fn paint(&self, chart: &Chart, field: &mut [f32]) {
        let size = chart.side;
        let pitch = chart.span as f32 / size as f32;
        let c = self.origin / pitch + Vec2::splat((size - 1) as f32 * 0.5);
        let r = Vec2::splat((self.reach + self.half) / pitch + 1.);
        let lower = (c - r).max(Vec2::ZERO).as_uvec2();
        let upper = (c + r).min(Vec2::splat(size as f32)).as_uvec2();
        for y in lower.y..upper.y {
            for x in lower.x..upper.x {
                let p = (Vec2::new(x as f32, y as f32) - c) * pitch;
                let along = p.dot(self.axis);
                let t = along / self.reach;
                let across = p.perp_dot(self.axis) - self.curve * along * t;
                let side = across / (self.half + 0.12 * along.abs());
                let weight = (1. - t * t - side * side).max(0.);
                let load = &mut field[y as usize * size + x as usize];
                // A junction can be well used without adding two dark spots.
                *load = load.max(self.amount * weight * weight);
            }
        }
    }
}
