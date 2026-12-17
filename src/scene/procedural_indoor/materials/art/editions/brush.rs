//! Broken colour on painted editions. A loaded flat brush takes its colour
//! from the subject and deposits nearby strokes of related pigment. Work
//! along the contour of a form, with a freer hand in areas of flat colour.
use super::*;

pub(super) fn finish(page: &mut Canvas, p: &ArtProgram, aspect: f32) {
    // Preserve clean vector prints, line maps and the limewashed walls.
    if !p.broken_color() {
        return;
    }
    let mut r = stream(
        p.composition.regions.regions[0].seed,
        u64::from_le_bytes(*b"Bristles"),
    );
    let unit = units(aspect);
    let wash = Vec2::from_angle(r.random_range(-PI..PI));
    let tilt = r.random_range(-1.4..1.4);
    let weight = p.finish.paint_body_m * 3400.;
    let length = r.random_range(3.1..7.2);
    let palette = p.composition.palette;
    let dots = r.random_range(780..1340);
    let eddies = Vec2::new(r.random_range(0.034..0.092), r.random_range(0.029..0.077));
    for _ in 0..dots {
        let x = r.random_range(2..N - 2);
        let y = r.random_range(2..N - 2);
        let at = |x: i32, y: i32| -> Ink {
            let i = 4 * (y * N + x) as usize;
            [page.0[i], page.0[i + 1], page.0[i + 2]]
        };
        let tone = |x, y| {
            let [r, g, b] = at(x, y);
            f32::from(r) + 2. * f32::from(g) + f32::from(b)
        };
        let horizontal = [tone(x - 2, y), tone(x + 2, y)];
        let vertical = [tone(x, y - 2), tone(x, y + 2)];
        let here = tone(x, y);
        let normal = unit * Vec2::new(horizontal[1] - horizontal[0], vertical[1] - vertical[0]);
        // Small isolated features (an eye, a leaf or a mast) have two
        // opposing edges and can have a near-zero central difference.
        let edge = horizontal
            .into_iter()
            .chain(vertical)
            .any(|v| (v - here).abs() > 64.);
        let center = Vec2::new(x as f32, y as f32);
        let dir = if edge && normal.length_squared() > 16. {
            normal.perp().normalize()
        } else {
            let t = center * eddies;
            let sweep = t.x.sin() + 0.73 * (t.y + tilt * t.x.sin()).cos();
            (wash
                + wash.perp() * (sweep + tilt * (here / 1020. - 0.5) + r.random_range(-0.29..0.29)))
            .normalize()
        };
        let source = at(x, y);
        let tips = mix(
            source,
            palette[r.random_range(0..5)],
            r.random_range(0.026..0.097) + 0.047 * weight,
        );
        let extent = length
            * if edge {
                r.random_range(0.24..0.64)
            } else {
                r.random_range(0.67..1.28)
            };
        let tangent = dir * unit * extent;
        let cross = dir.perp() * unit;
        // Leave a broken edge where the brush runs dry. Use a narrower
        // stroke near a strong edge of the underlying drawing.
        let width = if edge {
            0.61
        } else {
            r.random_range(0.98..2.05)
        };
        let a = center - tangent * 0.63;
        let b = center + tangent;
        page.polygon(
            &[
                (a - cross * width).to_array(),
                (b - cross * width * 0.59).to_array(),
                (b + cross * width - tangent * 0.28).to_array(),
                (a + cross * width * 0.78).to_array(),
            ],
            tips,
        );
        if !edge && r.random_bool(0.51) {
            let side = cross * (width + r.random_range(0.12..0.92));
            let light = if r.random_bool(0.61) {
                [255, 251, 233]
            } else {
                palette[0]
            };
            page.line(
                (a + side + tangent * 0.34).to_array(),
                (b + side).to_array(),
                1,
                mix(tips, light, 0.028 + 0.051 * weight),
            );
        }
    }
}

#[cfg(test)]
#[test]
fn subject_guided_strokes_replay_and_retain_the_underpainting() {
    let mut styles = std::collections::BTreeSet::new();
    for seed in 0..80 {
        let p = parameters_at(seed, VERSION);
        if p.subject < FIRST {
            continue;
        }
        let aspect = [0.46, 1., 2.3][seed as usize % 3];
        let mut blank = Canvas::new(p.composition.palette[4]);
        draw(&mut Drawing::Print(&mut blank), &p, aspect);
        let a = paint(&p, aspect).unwrap().0;
        let b = paint(&p, aspect).unwrap().0;
        assert!(a == b);
        let mut area = 0;
        let mut shift = 0u64;
        for (stroke, base) in a.as_chunks::<4>().0.iter().zip(blank.0.as_chunks::<4>().0) {
            assert_eq!(stroke[3], 255);
            area += usize::from(stroke != base);
            for i in 0..3 {
                shift += u64::from(stroke[i].abs_diff(base[i]));
            }
        }
        if area > 0 {
            assert!(p.finish.paint_body_m > 0. && !matches!(p.subject, 18 | 19 | 22));
            assert!(
                (1200..42000).contains(&area) && shift < 65536 * 3 * 12,
                "{seed}: {area} pixels, {shift} shift"
            );
            styles.insert(p.subject);
        }
    }
    assert!(styles.len() >= 4);
}
