//! Simple painting that can be read across a hall or through a break
//! in a long wall. Reuse the same designs at poster scale.
use super::*;

pub(super) fn ribbons(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [ink, deep, middle, spot, paper] = p.composition.palette;
    let long_axis_y = unit.x > unit.y;
    let point = |u, v| {
        if long_axis_y {
            Vec2::new(v, u)
        } else {
            Vec2::new(u, v)
        }
    };
    let night = r.random_bool(0.29);
    let (key, ground) = if night { (paper, ink) } else { (ink, paper) };
    c.rect(0, 0, N, N, ground);
    let sun = point(r.random_range(39.0..217.), r.random_range(54.0..184.));
    let radius = unit * r.random_range(37.0..95.);
    c.ellipse(sun.to_array(), radius.to_array(), spot);
    if r.random_bool(0.44) {
        let aperture = radius * r.random_range(0.38..0.81);
        c.ellipse(sun.to_array(), aperture.to_array(), ground);
    }
    let pivot = r.random_range(91.0..167.);
    let tilt = r.random_range(-120.0..120.);
    let freq = TAU * r.random_range(0.62..1.5);
    let phase = r.random_range(0.0..TAU);
    let amplitude = r.random_range(26.0..62.);
    let depth = r.random_range(83.0..147.);
    let width_change = r.random_range(-0.64..0.64);
    let straight = r.random_bool(0.28);
    let chevron = r.random_range(0.21..0.78);
    // All bands use the same knots. Sharing both their centre curve and
    // taper prevents gaps and self-intersections at the tightest bends.
    const POINTS: usize = 41;
    let spine: [(_, _, _); POINTS] = std::array::from_fn(|j| {
        let t = j as f32 / (POINTS - 1) as f32;
        let turn = if straight {
            3. * ((t - chevron).abs() - 0.3)
        } else {
            (phase + t * freq).sin()
        };
        (
            t * 256.,
            pivot + (t - 0.5) * tilt + amplitude * turn,
            depth * (1. + (t - 0.5) * width_change),
        )
    });
    let mut inks = [
        key,
        if night { middle } else { deep },
        ground,
        spot,
        if night { deep } else { middle },
        key,
        ground,
    ];
    inks.rotate_left(r.random_range(0..5));
    let n = r.random_range(4..=inks.len());
    let mut top = -0.5;
    for (i, &color) in inks[..n].iter().enumerate() {
        let low = if i + 1 == n {
            0.5
        } else {
            (i as f32 + r.random_range(0.68..1.32)) / n as f32 - 0.5
        };
        c.polygon::<{ POINTS * 2 }>(
            std::array::from_fn(|j| {
                let (k, edge) = if j < POINTS {
                    (j, top)
                } else {
                    (2 * POINTS - 1 - j, low)
                };
                let (x, y, w) = spine[k];
                point(x, y + w * edge)
            }),
            color,
        );
        top = low;
    }
}

pub(super) fn tiles(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let [ink, deep, middle, spot, paper] = p.composition.palette;
    let aspect = unit.y / unit.x;
    let short = r.random_range(2.1..4.8);
    let nx = (short * aspect.max(1.)).round().min(18.) as i32;
    let ny = (short / aspect.min(1.)).round().min(18.) as i32;
    let ground = if r.random_bool(0.25) { ink } else { paper };
    c.rect(0, 0, N, N, ground);
    let margin = if r.random_bool(0.56) {
        0
    } else {
        r.random_range(8..25)
    };
    let split = |j, n| margin + j * (N - 2 * margin) / n;
    let accents = [spot, middle, mix(middle, paper, 0.58), deep];
    let beat = r.random_range(2..=5);
    let motif = r.random_range(0..5);
    for row in 0..ny {
        let y = split(row, ny);
        let h = split(row + 1, ny) - y;
        let mut column = 0;
        while column < nx {
            let first = column;
            let x = split(first, nx);
            column += if first + 1 < nx && r.random_bool(0.23) {
                2
            } else {
                1
            };
            let w = split(column, nx) - x;
            let bounds = [x, y, w, h];
            let step = first + row;
            let on_beat = step % beat == 0;
            let bg = if on_beat {
                accents[(step as usize / beat as usize) % 4]
            } else if r.random_bool(0.52) {
                ground
            } else {
                accents[r.random_range(0..4)]
            };
            c.rect(x, y, w, h, bg);
            let fg = if bg == deep || bg == ink {
                if r.random_bool(0.7) {
                    paper
                } else {
                    spot
                }
            } else if bg == paper && r.random_bool(0.63) {
                accents[r.random_range(0..4)]
            } else {
                ink
            };
            let a = Vec2::new(x as f32, y as f32);
            let span = Vec2::new(w as f32, h as f32);
            let center = a + 0.5 * span;
            let side = (span / unit).min_element();
            let corner = a + span * Vec2::new((step % 2) as f32, (row % 2) as f32);
            match if on_beat { motif } else { r.random_range(0..7) } {
                0 => c.polygon(
                    [
                        corner,
                        Vec2::new(corner.x, 2. * center.y - corner.y),
                        Vec2::new(2. * center.x - corner.x, corner.y),
                    ],
                    fg,
                ),
                1 | 2 => {
                    let radius = side * unit;
                    c.ellipse_clipped(corner.to_array(), radius.to_array(), fg, bounds);
                    if r.random_bool(0.54) {
                        c.ellipse_clipped(
                            corner.to_array(),
                            (radius * r.random_range(0.34..0.75)).to_array(),
                            bg,
                            bounds,
                        );
                    }
                }
                3 => {
                    let edge = if w as f32 * aspect > h as f32 {
                        Vec2::new(center.x, corner.y)
                    } else {
                        Vec2::new(corner.x, center.y)
                    };
                    c.ellipse_clipped(edge.to_array(), (unit * side * 0.81).to_array(), fg, bounds);
                }
                4 | 5 => c.ellipse_clipped(
                    center.to_array(),
                    (unit * side * r.random_range(0.28..0.5)).to_array(),
                    fg,
                    bounds,
                ),
                _ => {}
            }
        }
    }
}
