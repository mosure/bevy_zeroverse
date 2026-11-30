//! Face partition used by archived boards through generator 362.
use super::*;

struct Mark {
    bounds: Rect,
    surface: Surface,
}

pub(super) fn front(
    a: &mut Assembly,
    o: &IndoorObject,
    note: &Pinup,
    sheet: &Sheet,
    stock: &mut impl Rng,
) -> f32 {
    let mut r = stream(note.seed, 5731);
    let size = note.size;
    let has_image = r.random_bool(0.40);
    let left = r.random_range(-0.44..-0.24);
    let right = r.random_range(0.26..0.44);
    let top = r.random_range(0.22..0.40);
    let lines = r.random_range(2..=9);
    let pitch = r.random_range(0.38..0.65) / lines as f32;
    let ink_height = (size.y * stock.random_range(0.004..0.014)).min(pitch * size.y * 0.35);
    let mut marks = Vec::with_capacity(lines + 1);
    if has_image {
        marks.push(Mark {
            bounds: Rect::from_corners(
                Vec2::new(left, -0.35) * size,
                Vec2::new(right, 0.12) * size,
            ),
            surface: Surface::Art,
        });
    }
    for line in 0..if has_image { 2 } else { lines } {
        let length = size.x * r.random_range((right - left) * 0.45..right - left);
        let y = size.y * (top - line as f32 * pitch);
        if !has_image || y - ink_height * 0.5 > 0.12 * size.y {
            marks.push(Mark {
                bounds: Rect::from_corners(
                    Vec2::new(left * size.x, y - ink_height * 0.5),
                    Vec2::new(left * size.x + length, y + ink_height * 0.5),
                ),
                surface: Surface::Ink,
            });
        }
    }

    let label = o.kind.class_name();
    let art = format!(
        "{label}#finish{}",
        crate::scene::procedural_indoor::materials::variants::object_slot(
            Surface::Art,
            note.seed,
            None
        )
    );
    let patch = |a: &mut Assembly, x0, x1, y0, y1, mark: Option<&Mark>| {
        if x0 >= x1 {
            return;
        }
        let corners = [
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ];
        let world = corners.map(|v| sheet.point(v, true));
        let surface = mark.map_or(Surface::Paper, |m| m.surface);
        let g = a.part(surface, if surface == Surface::Art { &art } else { label });
        let normal = sheet.normal(y0, y1);
        let uvs = corners.map(|p| {
            if let Some(m) = mark.filter(|m| m.surface == Surface::Art) {
                let uv = (p - m.bounds.min) / m.bounds.size();
                [uv.x, 1. - uv.y]
            } else {
                p.to_array()
            }
        });
        g.vertex_quad(world, [normal; 4], uvs);
    };
    let half = sheet.half;
    let mut rows = vec![-half.y, sheet.bend, half.y];
    for m in &marks {
        rows.extend([m.bounds.min.y, m.bounds.max.y]);
    }
    rows.sort_unstable_by(f32::total_cmp);
    rows.dedup();
    for row in rows.windows(2) {
        let (y0, y1) = (row[0], row[1]);
        let mid = (y0 + y1) * 0.5;
        if let Some(m) = marks
            .iter()
            .find(|m| mid >= m.bounds.min.y && mid < m.bounds.max.y)
        {
            patch(a, -half.x, m.bounds.min.x, y0, y1, None);
            patch(a, m.bounds.min.x, m.bounds.max.x, y0, y1, Some(m));
            patch(a, m.bounds.max.x, half.x, y0, y1, None);
        } else {
            patch(a, -half.x, half.x, y0, y1, None);
        }
    }
    size.x * r.random_range(-0.22..0.22)
}
