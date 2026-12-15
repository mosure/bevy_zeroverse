//! Original vector escape pictogram; the downward arrow denotes the door below.
use super::*;
pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &ExitProgram, size: Vec2, fitted: bool) {
    let label = o.kind.class_name();
    let eu = p.legend == ExitLegend::EuropeanPictogram;
    let background = if eu {
        format!("{label}#bulb1")
    } else {
        format!("{label}#finish{}", if p.dark_face { 303 } else { 301 })
    };
    a.box_part(
        if eu { Surface::Light } else { Surface::Plastic },
        &background,
        Vec3::ZERO,
        size.extend(0.0008),
        0.0003,
    );
    let foreground = format!("{label}#bulb0");
    if fitted {
        let g = a.part(Surface::Light, &foreground);
        let surface = Vec3::Z * 0.0004;
        if eu {
            pictogram(g, size, p.legend_fraction, surface);
        } else {
            lettering::Legend::Exit.stamp(g, type_size(size * p.legend_fraction), surface);
        }
        return;
    }
    legacy(a, eu, &foreground, size, p.legend_fraction);
}

/// Fit the print inside its nominated margins. A shallow fascia must not
/// turn the type into a row of long horizontal strokes.
fn type_size(space: Vec2) -> Vec2 {
    Vec2::new(space.x.min(space.y * 3.72), space.y.min(space.x / 2.34))
}

fn pictogram(g: &mut Geometry, size: Vec2, ink: Vec2, base: Vec3) {
    use std::sync::OnceLock;
    static FIGURE: OnceLock<lettering::Stamp> = OnceLock::new();
    static ARROW: OnceLock<lettering::Stamp> = OnceLock::new();
    let figure = FIGURE.get_or_init(|| {
        let mut stamp = lettering::Stamp::default();
        // One silhouette. Keep the door, head, and arm contours separate.
        stamp.add(
            &mut [
                (0., 0.),
                (0.15, 0.),
                (0.15, 0.90),
                (0.54, 0.90),
                (0.54, 1.),
                (0., 1.),
            ]
            .map(|(x, y)| Vec2::new(x, y)),
        );
        stamp.add(
            &mut [
                (0.53, 0.77),
                (0.68, 0.72),
                (0.78, 0.56),
                (1.03, 0.56),
                (1.03, 0.46),
                (0.72, 0.46),
                (0.64, 0.57),
                (0.57, 0.42),
                (0.78, 0.34),
                (0.84, 0.11),
                (0.94, 0.08),
                (0.94, 0.01),
                (0.72, 0.01),
                (0.66, 0.24),
                (0.48, 0.30),
                (0.38, 0.12),
                (0.22, 0.08),
                (0.20, 0.18),
                (0.30, 0.23),
                (0.47, 0.62),
                (0.34, 0.57),
                (0.29, 0.40),
                (0.19, 0.43),
                (0.26, 0.65),
            ]
            .map(|(x, y)| Vec2::new(x, y)),
        );
        let mut head = std::array::from_fn::<_, 16, _>(|i| {
            Vec2::new(0.70, 0.875) + Vec2::from_angle(i as f32 * PI / 8.) * 0.094
        });
        stamp.add(&mut head);
        stamp
    });
    let arrow = ARROW.get_or_init(|| {
        let mut stamp = lettering::Stamp::default();
        stamp.add(
            &mut [
                (-0.077, 0.34),
                (0.077, 0.34),
                (0.077, -0.071),
                (0.224, 0.075),
                (0.33, -0.033),
                (0., -0.36),
                (-0.33, -0.033),
                (-0.224, 0.075),
                (-0.077, -0.071),
            ]
            .map(|(x, y)| Vec2::new(x, y)),
        );
        stamp
    });
    // Scale in metres, not fractions of two unrelated panel axes. Wider
    // products get more breathing room between the two symbols.
    let em = (size.y * (0.80 + (ink.y - 0.57) * 0.65)).min(size.x / 1.99);
    let pad = (size.x - 1.69 * em) * (0.28 + (ink.x - 0.75) * 0.50);
    let edge = size.x * 0.5 - pad;
    figure.apply(g, Vec2::splat(em), base - Vec3::new(edge, em * 0.5, 0.));
    arrow.apply(g, Vec2::splat(em), base + Vec3::X * (edge - 0.33 * em));
}

fn legacy(a: &mut Assembly, eu: bool, foreground: &str, size: Vec2, ink: Vec2) {
    let center = Vec3::Z * 0.001;
    if !eu {
        lettering::build(a, foreground, "EXIT", size * ink, center, Surface::Light);
        return;
    }
    let mut draw = |points: &[(f32, f32)]| {
        let mut outline: Vec<_> = points
            .iter()
            .map(|&(x, y)| (Vec2::new(x, y) - Vec2::splat(0.5)) * size)
            .collect();
        lettering::contour(a.part(Surface::Light, foreground), &mut outline, center);
    };
    draw(&[(0.04, 0.12), (0.16, 0.12), (0.16, 0.88), (0.04, 0.88)]);
    // A continuous outline avoids overlapping coplanar limb rectangles.
    draw(&[
        (0.47, 0.69),
        (0.55, 0.64),
        (0.59, 0.51),
        (0.68, 0.50),
        (0.68, 0.43),
        (0.53, 0.44),
        (0.48, 0.55),
        (0.44, 0.43),
        (0.56, 0.31),
        (0.58, 0.13),
        (0.50, 0.13),
        (0.48, 0.27),
        (0.36, 0.34),
        (0.31, 0.15),
        (0.21, 0.10),
        (0.18, 0.17),
        (0.25, 0.22),
        (0.31, 0.45),
        (0.37, 0.62),
        (0.29, 0.57),
        (0.25, 0.42),
        (0.18, 0.44),
        (0.23, 0.64),
        (0.40, 0.72),
    ]);
    let head: Vec<_> = (0..16)
        .map(|i| {
            let angle = i as f32 * 2. * PI / 16.;
            (
                0.52 + angle.cos() * 0.071 * size.y / size.x,
                0.82 + angle.sin() * 0.071,
            )
        })
        .collect();
    draw(&head);
    draw(&[
        (0.84, 0.76),
        (0.91, 0.76),
        (0.91, 0.40),
        (0.97, 0.40),
        (0.875, 0.18),
        (0.78, 0.40),
        (0.84, 0.40),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fascias_fit_type_and_preserve_the_running_figure() {
        let mut prototype: Option<Vec<Vec2>> = None;
        for aspect in [1.35, 2., 2.63, 3.5, 5.2] {
            let size = Vec2::new(aspect, 1.) * 0.15;
            for ink in [Vec2::new(0.75, 0.57), Vec2::new(0.90, 0.72)] {
                let space = size * ink;
                let letters = type_size(space);
                assert!(letters.cmple(space).all());
                assert!((2.339..=3.721).contains(&(letters.x / letters.y)));

                let mut g = Geometry::default();
                pictogram(&mut g, size, ink, Vec3::ZERO);
                assert!(g.positions.iter().copied().map(Vec3::from).all(|p| p
                    .xy()
                    .abs()
                    .cmplt(size * 0.5)
                    .all()
                    && p.z.abs() < 0.0006));
                assert!(g.normals.iter().all(|n| n[2] >= 0.));
                // The door and runner are the vertices to the left of the
                // gap before the arrow. Compare these in physical units.
                let pts = g
                    .positions
                    .iter()
                    .map(|p| Vec2::new(p[0], p[1]))
                    .collect::<Vec<_>>();
                let h = pts.iter().map(|p| p.y.abs()).fold(0_f32, f32::max) * 2.;
                let left = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
                let shape = pts
                    .iter()
                    .map(|p| (*p - Vec2::X * left) / h)
                    .filter(|p| p.x < 1.04)
                    .collect::<Vec<_>>();
                assert!(shape.len() > 100);
                if let Some(first) = &prototype {
                    assert_eq!(shape.len(), first.len());
                    assert!(shape.iter().zip(first).all(|(a, b)| a.distance(*b) < 1e-5));
                } else {
                    prototype = Some(shape);
                }
            }
        }
    }
}
