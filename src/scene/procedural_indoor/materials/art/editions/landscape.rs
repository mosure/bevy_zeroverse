//! Atmospheric ridges, quays and islands. Buildings rise from a common
//! ground line and the water reflects the actual layers above it.
use super::*;
mod foothills;

pub(super) fn paint(c: &mut Drawing<'_>, p: &ArtProgram, unit: Vec2, r: &mut impl Rng) {
    let city = p.subject == FIRST + 1;
    let [ink, deep, air, spot, paper] = p.composition.palette;
    let high = r.random_bool(0.29);
    let sky = mix(
        if high { ink } else { deep },
        air,
        r.random_range(0.14..0.87),
    );
    let haze = mix(
        paper,
        spot,
        if high {
            r.random_range(0.44..0.84)
        } else {
            r.random_range(0.04..0.35)
        },
    );
    let shore = (N as f32 * (0.22 + p.horizon * 0.81)) as i32;
    let sun = Vec2::new(p.sun[0] * 256., (p.sun[1] * 240.).min(shore as f32 * 0.62));
    let radius = r.random_range(8.0..48.);
    wash(c, 0, shore, sky, haze);
    if r.random_bool(0.71) {
        let glow = if high {
            paper
        } else {
            mix(spot, paper, r.random_range(0.1..0.81))
        };
        c.ellipse(sun.to_array(), (unit * radius).to_array(), glow);
    }
    for _ in 0..r.random_range(1..=9) {
        let x = r.random_range(-20..258);
        let y = r.random_range(1..shore * 2 / 3);
        let tint = mix(sky, haze, y as f32 / shore as f32);
        let white = mix(tint, paper, r.random_range(0.05..0.49));
        let span = r.random_range(31..137);
        for _ in 0..r.random_range(3..=13) {
            c.rect(
                x + r.random_range(-span / 3..span / 3),
                y + r.random_range(-4..=4),
                r.random_range(7..span),
                r.random_range(1..=3),
                white,
            );
        }
    }
    let far = mix(air, paper, r.random_range(0.08..0.41));
    let base = shore as f32;
    // Inland prints with a low, partly wooded horizon can have no
    // mountain range at all. A quay still meets a flat waterline.
    let inland = r.random_bool(if city { 0.40 } else { 0.47 });
    let layers = if inland || city && r.random_bool(0.45) {
        r.random_range(0..=4)
    } else {
        r.random_range(3..=6)
    };
    let drift = r.random_range(-0.67..0.69) * base;
    let side = if r.random_bool(0.5) { 1. } else { -1. };
    for i in 0..layers {
        let t = i as f32 / (layers - 1).max(1) as f32;
        let density = 1. - 0.57 * t;
        let h = (0.32 + 0.61 * t) * base;
        let mut level = h + r.random_range(-16.0..16.);
        let pigment = if t > 0.58 {
            mix(deep, ink, (t - 0.58) * 1.7)
        } else {
            mix(far, deep, 1.72 * t)
        };
        let highlight = if r.random_bool(0.55) { spot } else { paper };
        let step = r.random_range(5..=15);
        for x in (0..256).step_by(step) {
            let aim = h + drift * (x as f32 / 256. - 0.5);
            let next =
                (0.79 * level + 0.21 * aim + r.random_range(-1.0..1.0) * p.relief * 116. * density)
                    .clamp(0.12 * base, base + 4.);
            let edge = mix(pigment, highlight, r.random_range(0.07..0.26));
            for k in 0..step {
                let u = k as f32 / step as f32;
                let y = (level + (next - level) * u + r.random_range(-1.14..1.14)) as i32;
                if y >= shore {
                    continue;
                }
                let u = x + k as i32;
                c.rect(u, y, 1, shore - y, pigment);
                if (next - level) * side > 2. && r.random_bool(0.74) {
                    c.rect(u, y, 1, r.random_range(1..=8).min(shore - y), edge);
                }
            }
            level = next;
        }
    }
    if inland {
        foothills::paint(c, p, unit, r, shore);
        return;
    }
    if city {
        quay(c, p, unit, r, shore, high);
    } else {
        pines(c, r, ink, shore);
    }
    // Register each broken reflection to the skyline above it. Increasing
    // lateral displacement and larger flecks prevent a mirror-copy at the edge.
    let bottom = mix(ink, deep, r.random_range(0.38..0.95));
    wash(c, shore, N, mix(sky, haze, 0.69), bottom);
    let period = r.random_range(0.41..1.47);
    for y in shore..N {
        let t = (y - shore) as f32 / (N - shore) as f32;
        let wobble = (t * 19. + p.hue * 15.).sin() * r.random_range(1.0..7.0) * t;
        let sy = (shore - 1 - ((y - shore) as f32 * period) as i32).max(0);
        let ripple = (t * 13.) as i32 + 1;
        let mut x = 0i32;
        while x < N {
            let sx = (x + wobble as i32 + r.random_range(-ripple..=ripple)).clamp(0, N - 1);
            let reflected = mix(color_at(c, sx, sy), bottom, t * 0.71);
            let width = r.random_range(2..=10 + ripple);
            if r.random::<f32>() > 0.35 * t {
                let color = if (x as f32 - sun.x).abs() < unit.x * radius * (0.35 + 0.56 * t)
                    && r.random_bool(0.42)
                {
                    mix(reflected, paper, r.random_range(0.3..0.9))
                } else {
                    mix(reflected, haze, r.random_range(0.0..0.26))
                };
                c.rect(x, y, width, 1, color);
            }
            x += width;
        }
    }
    if r.random_bool(0.62) {
        let boats = r.random_range(1..=4);
        let mut x = r.random_range(9.0..107.);
        for _ in 0..boats {
            let y = base + (256. - base) * r.random_range(0.12..0.87);
            let span = (y - base).sqrt() * r.random_range(1.6..5.1);
            let foot = Vec2::new(x, y);
            let beam = Vec2::X * span * unit.x;
            let up = Vec2::Y * span * unit.y * r.random_range(0.68..1.76);
            path(
                c,
                [
                    foot - beam * 0.47,
                    foot + beam * 0.53,
                    foot + beam * 0.30 + Vec2::Y * span * 0.12 * unit.y,
                    foot - beam * 0.39 + Vec2::Y * span * 0.09 * unit.y,
                ],
                ink,
            );
            let mast = foot - up - 0.08 * beam;
            path(
                c,
                [foot - up * 0.09, mast, foot + beam * 0.45 - up * 0.13],
                paper,
            );
            path(
                c,
                [
                    foot - beam * 0.07 - up * 0.10,
                    mast + up * 0.19,
                    foot - beam * 0.36 - up * 0.16,
                ],
                if r.random_bool(0.67) { spot } else { air },
            );
            x += span * unit.x + r.random_range(7.0..59.);
        }
    }
}

fn color_at(c: &Drawing<'_>, x: i32, y: i32) -> Ink {
    c.color_at(x, y)
}

fn pines(c: &mut Drawing<'_>, r: &mut impl Rng, ink: Ink, shore: i32) {
    for _ in 0..r.random_range(1..=4) {
        let center = r.random_range(-46..306);
        let width = r.random_range(20..119);
        let tall = r.random_range(14.0..71.);
        let step = r.random_range(1..=5);
        for x in (center - width..center + width).step_by(step) {
            let w = ((x - center) as f32 / width as f32).abs();
            let height = ((1. - w) * tall * r.random_range(0.31..1.)) as i32 + 1;
            c.rect(x, shore - height, 1, height, ink);
            for dy in (1..height).step_by(2) {
                let b = (dy as f32 * r.random_range(0.06..0.20)) as i32 + 1;
                c.rect(x - b, shore - height + dy, 2 * b, 2, ink);
            }
        }
    }
}

fn quay(
    c: &mut Drawing<'_>,
    p: &ArtProgram,
    unit: Vec2,
    r: &mut impl Rng,
    shore: i32,
    evening: bool,
) {
    let [ink, deep, air, spot, paper] = p.composition.palette;
    let towers = r.random_bool(0.44);
    let district = r.random_range(0.0..256.);
    let layers = r.random_range(1..=3);
    for i in 0..layers {
        let mut x = r.random_range(-32..=0);
        while x < 256 {
            let w = if towers {
                r.random_range(9..29)
            } else {
                r.random_range(16..42)
            };
            let w = ((w as f32 * unit.x).round() as i32).max(6);
            let rise = 1.0 - ((x as f32 - district) / 220.).abs().min(0.8);
            let ht = if towers {
                r.random_range(27.0..134.)
            } else {
                r.random_range(16.0..58.)
            };
            let y = shore - ((ht * rise * unit.y / (i + 1) as f32) as i32 + 10).min(shore - 6);
            let pigment = [deep, spot, paper, air][r.random_range(0..4)];
            let wall = mix(
                pigment,
                ink,
                if evening {
                    r.random_range(0.17..0.85)
                } else {
                    r.random_range(0.0..0.41)
                },
            );
            let side = mix(wall, ink, r.random_range(0.35..0.95));
            let split = x + w * r.random_range(48..=87) / 100;
            c.rect(x, y, split - x, shore - y, wall);
            c.rect(split, y, x + w - split, shore - y, side);
            if towers {
                if r.random_bool(0.58) {
                    c.rect(x + 2, y - 4, w / 2, 4, side);
                    c.rect(x + 3, y - 10, 1, 9, ink);
                }
            } else {
                let top = y - r.random_range(3..13);
                let roof = if r.random_bool(0.5) { spot } else { ink };
                path(
                    c,
                    [[x - 1, y], [(x + split) / 2, top], [split, y]]
                        .map(|[x, y]| Vec2::new(x as f32, y as f32)),
                    roof,
                );
                c.rect(split - 2, top + 3, 2, y - top, side);
            }
            let gap = if towers {
                r.random_range(3..=6)
            } else {
                r.random_range(5..=9)
            };
            let dx = ((gap as f32 * unit.x).round() as usize).max(3);
            let dy = ((gap as f32 * unit.y).round() as usize).max(3);
            for xx in (x + 2..split - 1).step_by(dx) {
                for yy in (y + 2..shore - 2).step_by(dy) {
                    if r.random_bool(0.21) {
                        continue;
                    }
                    c.rect(
                        xx,
                        yy,
                        (dx / 2) as i32,
                        (dy / 2 + 1) as i32,
                        if r.random_bool(if evening { 0.45 } else { 0.1 }) {
                            mix(paper, spot, 0.26)
                        } else {
                            ink
                        },
                    );
                }
            }
            x += w + r.random_range(0..=3);
        }
    }
}
