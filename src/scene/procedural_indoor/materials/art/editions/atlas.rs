//! Two related graphic traditions. Street plans are printed block by block
//! around a meandering channel. Elevation studies use nested, variably spaced
//! ink contours. Both use the physical print axes, including panorama crops.
use super::*;

fn basis(r: &mut impl Rng) -> (Vec2, Vec2) {
    let a = Vec2::from_angle(r.random_range(-PI..PI));
    (a, a.perp())
}

pub(super) fn city(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [key, deep, light, spot, paper] = p.composition.palette;
    let inverse = r.random_bool(0.31);
    let (streets, block) = if inverse { (key, paper) } else { (paper, deep) };
    c.rect(0, 0, N, N, streets);
    let (x_axis, y_axis) = basis(r);
    let center = Vec2::new(r.random_range(75.0..181.), r.random_range(75.0..181.));
    let scale = unit.max(Vec2::splat(0.47));
    let map = |x: f32, y: f32| center + (x_axis * x + y_axis * y) * scale;
    let turn = r.random_range(-0.28..0.34);
    let split = r.random_range(-90.0..88.);
    // A change of bearing interrupts the orthogonal grid at the old quay.
    let lot = |x: f32, y: f32| map(x + turn * (y - split).max(0.), y);
    let sx: f32 = r.random_range(12.0..39.);
    let sy = sx * r.random_range(0.59..1.44);
    let street = r.random_range(0.065..0.19) * sx.min(sy);
    let (cols, rows) = (
        (250. / (sx * scale.min_element())).ceil() as i32,
        (250. / (sy * scale.min_element())).ceil() as i32,
    );
    let mut avenues = Vec::with_capacity(8);
    // Integer ranges and minimum spacing bound this even on narrow panels.
    for j in -rows..rows {
        let y = j as f32 * sy;
        let dy = sy * r.random_range(0.87..1.0);
        let pitch = sx * r.random_range(0.84..1.24);
        let phase = r.random_range(-0.5..0.5) * pitch;
        let major = r.random_bool(0.19);
        if major && y.abs() < 136. {
            avenues.push(y);
        }
        let gutter = if major { 2.1 * street } else { street };
        for i in -cols..cols {
            let x = i as f32 * pitch + phase;
            let a = lot(x, y);
            if a.min_element() < -105. || a.max_element() > 361. {
                continue;
            }
            let b = lot(x + pitch - street, y);
            let d = lot(x, y + dy - gutter);
            let f = lot(x + pitch - street, y + dy - gutter);
            let park = r.random_bool(0.085);
            let tone = if park {
                spot
            } else {
                mix(block, light, r.random_range(0.0..0.62))
            };
            path(c, [a, b, f, d], tone);
            if !park && sx > 19. && r.random_bool(0.47) {
                let t = r.random_range(0.28..0.73);
                stroke(c, a.lerp(b, t), d.lerp(f, t), 1, streets);
            }
        }
    }
    let phase = r.random_range(-PI..PI);
    let width = r.random_range(11.0..54.);
    let bend = r.random_range(13.0..97.);
    let wave = r.random_range(0.009..0.026);
    let river = |y: f32| {
        let a = wave * y + phase;
        let x = a.cos() * bend + (a * 2.4).sin() * 12.;
        let half = width * (0.45 + (a * 1.7).cos() * 0.14);
        (x, half)
    };
    // Join the banks as a strip, allowing for changing widths at bends.
    let water = if r.random_bool(0.55) {
        mix(light, deep, 0.45)
    } else {
        spot
    };
    for (margin, color) in [(street * 1.65, streets), (0., water)] {
        let edge = |y| {
            let (x, w) = river(y);
            [map(x - w - margin, y), map(x + w + margin, y)]
        };
        let mut last = edge(-510.);
        for j in 1..=204 {
            let next = edge(-510. + 5. * j as f32);
            path(c, [last[0], last[1], next[1], next[0]], color);
            last = next;
        }
    }
    if avenues.is_empty() {
        avenues.push(r.random_range(-62.0..62.));
    }
    let line = if r.random_bool(0.51) { key } else { spot };
    let radius = unit * r.random_range(2.6..6.1);
    for y in avenues {
        let (x, w) = river(y);
        let a = lot(-390., y - street);
        let b = lot(390., y - street);
        stroke(c, a, b, 6, streets);
        stroke(c, a, b, 2, line);
        for side in [-1., 1.] {
            let point = map(x + side * (w + 8.), y - street);
            c.ellipse(point.to_array(), radius.to_array(), line);
            c.ellipse(point.to_array(), (radius * 0.54).to_array(), paper);
        }
    }
}

pub(super) fn contours(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [key, deep, light, spot, paper] = p.composition.palette;
    let mut inks = if r.random_bool(0.55) {
        [paper, light, deep, key]
    } else {
        [key, deep, light, paper]
    };
    let rainy = r.random_bool(0.54);
    if !rainy {
        inks[2] = spot;
    }
    let count = r.random_range(2..=6);
    let orientation = Vec2::from_angle(r.random_range(0.0..TAU));
    let transverse = orientation.perp();
    c.rect(0, 0, N, N, inks[0]);
    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32 - 0.5;
        let at = Vec2::splat(128.)
            + orientation * (t * 257.)
            + transverse * r.random_range(-101.0..101.);
        let (x, y) = basis(r);
        let extent = if i == 0 {
            r.random_range(211.0..364.)
        } else {
            r.random_range(52.0..171.)
        };
        let width = r.random_range(0.36..1.14);
        let shift = r.random_range(-0.34..0.34);
        let phase = r.random_range(0.0..TAU);
        let islands = r.random_range(2..=6) as f32;
        let n = r.random_range(6..=20);
        let line = r.random_bool(0.69);
        let power = r.random_range(0.62..1.7);
        let inverted = r.random_bool(0.42);
        let outline: [Vec2; 64] = std::array::from_fn(|k| {
            let theta = k as f32 * TAU / 64.;
            let (sin, cos) = theta.sin_cos();
            let rough = 1.
                + 0.25 * (islands * theta + phase).sin()
                + 0.105 * (7. * theta).cos()
                + 0.04 * (13. * theta - phase).sin();
            (x * cos + y * (width * sin)) * rough
        });
        for j in 0..n {
            let u = (j as f32 + 1.) / n as f32;
            let radius = extent * (1. - (j as f32 / n as f32).powf(power));
            let center = at + x * (extent * shift * (1. - radius / extent)) * unit;
            let level = if inverted { 1. - u } else { u } * 2.999;
            let k = level as usize;
            let color = mix(inks[k], inks[k + 1], level.fract());
            let ring = outline.map(|v| center + v * radius * unit);
            path(c, ring, color);
            if line && j % 3 == 1 {
                let ink = mix(color, if rainy { paper } else { key }, 0.48);
                for k in 0..64 {
                    stroke(c, ring[k], ring[(k + 1) % 64], 1, ink);
                }
            }
        }
        if rainy && r.random_bool(0.45) {
            c.ellipse(at.to_array(), (unit * 4.8).to_array(), paper);
            c.ellipse(at.to_array(), (unit * 3.6).to_array(), spot);
        }
    }
}
