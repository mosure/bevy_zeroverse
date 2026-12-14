//! One tapered cup with two recessed bores and spring contacts formed into
//! its wall. All joins reuse the same ring coordinates, including the seam.
use super::*;
use std::ops::RangeInclusive;

type Ring = [Vec2; SIDES];

pub(super) fn build(b: &OutletBank, a: &mut Assembly, label: &str, c: Vec2, opening: Rect) {
    let z = b.face_z_m;
    let well = z - b.well_depth_m;
    let dirs = directions(SIDES as u32);
    let ring = |p: Vec2, r: f32| -> Ring { std::array::from_fn(|i| p + dirs[i] * r) };
    let high = ring(c, 0.0199);
    let low = ring(c, 0.0199 * 0.92);
    let patch = Rect::new(c, Vec2::splat(0.0256));
    let centers = [c - Vec2::X * 0.0093, c + Vec2::X * 0.0093];
    let holes = centers.map(|p| Rect::new(p, Vec2::splat(0.006)));
    let bores = centers.map(|p| ring(p, 0.00255));

    let g = a.part(b.insert, label);
    sheet::collar(g, opening, high, z, false);
    sheet::collar(g, patch, low, well, true);
    sheet::panel(g, patch, well, &[&holes]);
    for (square, rim) in holes.into_iter().zip(bores) {
        sheet::collar(g, square, rim, well, false);
    }
    let ink = a.part(Surface::Ink, label);
    for rim in &bores {
        band(ink, rim, rim, [well - 0.0016, well], 0..=SIDES);
        sheet::cap(ink, rim, well - 0.0016, true);
    }
    let north = SIDES / 4;
    let south = 3 * north;
    for mid in [north, south] {
        let g = a.part(b.insert, label);
        band(g, &low, &high, [well, z], mid + 1..=mid + SIDES / 2 - 1);
        let lower = [mid - 1, mid, mid + 1].map(|i| low[i].extend(well));
        let upper = [mid - 1, mid, mid + 1].map(|i| high[i].extend(z));
        let inward = if mid == north { Vec3::NEG_Y } else { Vec3::Y };
        let aperture = spring_cut(g, lower, upper, inward);
        spring(a.part(Surface::Metal, label), aperture, inward);
    }
}

// Index each smooth run as a strip. Duplicate only the UV seam.
fn band(
    g: &mut Geometry,
    low: &Ring,
    high: &Ring,
    [bottom, top]: [f32; 2],
    steps: RangeInclusive<usize>,
) {
    let dirs = directions(SIDES as u32);
    let rise = high[0].x - low[0].x;
    let step = low[1].distance(low[0]);
    let length = Vec2::new(rise, top - bottom).length();
    for (n, k) in steps.enumerate() {
        let i = k % SIDES;
        let u = k as f32 * step;
        let v = g.positions.len() as u32;
        let normal = (-dirs[i] * (top - bottom)).extend(rise) / length;
        g.positions.extend([
            low[i].extend(bottom).to_array(),
            high[i].extend(top).to_array(),
        ]);
        g.normals.extend([normal.to_array(); 2]);
        g.uvs.extend([[u, 0.], [u, length]]);
        if n > 0 {
            g.indices.extend([v - 2, v - 1, v + 1, v - 2, v + 1, v]);
        }
    }
}

type Row = [Vec3; 3];

fn spring_cut(g: &mut Geometry, lower: Row, upper: Row, inward: Vec3) -> [Row; 2] {
    let [start, end] = [0.39, 0.81].map(|t| {
        let center = lower[1].lerp(upper[1], t);
        [
            center.lerp(lower[0].lerp(upper[0], t), 0.49),
            center,
            center.lerp(lower[2].lerp(upper[2], t), 0.49),
        ]
    });
    for i in [0, 2] {
        g.metric_quad([lower[i], lower[1], start[1], start[i]], inward);
        g.metric_quad([lower[i], start[i], end[i], upper[i]], inward);
        g.metric_quad([end[i], end[1], upper[1], upper[i]], inward);
    }
    [start, end]
}

fn spring(g: &mut Geometry, [start, end]: [Row; 2], inward: Vec3) {
    let [left, right] = [0.35, 0.65].map(|t| -> Row {
        std::array::from_fn(|i| {
            start[i].lerp(end[i], t) + inward * if i == 1 { 0.00165 } else { 0.00135 }
        })
    });
    for (lo, hi) in [(start, left), (left, right), (right, end)] {
        for i in 0..2 {
            g.metric_quad([lo[i], lo[i + 1], hi[i + 1], hi[i]], inward);
        }
    }
    for i in [0, 2] {
        let outward = Vec3::X * (start[i].x - start[1].x).signum();
        g.metric_quad([start[i], left[i], right[i], end[i]], outward);
    }
}
