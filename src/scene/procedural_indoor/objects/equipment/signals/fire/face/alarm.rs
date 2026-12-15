use super::*;

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) enum Pattern {
    Horizontal,
    Vertical,
    Split,
    Oval,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Grille {
    pattern: Pattern,
    field_height: f32,
    open_fraction: f32,
    depth: f32,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Lens {
    height: f32,
    depth: f32,
    ribs: usize,
    across: bool,
}

pub(super) fn sample(r: &mut impl Rng, p: &FireProgram) -> Equipment {
    Equipment::Alarm {
        grille: (p.style != 2).then(|| Grille {
            pattern: match r.random_range(0..4) {
                0 => Pattern::Horizontal,
                1 => Pattern::Vertical,
                2 => Pattern::Split,
                _ => Pattern::Oval,
            },
            field_height: if p.style == 0 {
                r.random_range(0.36..0.54)
            } else {
                r.random_range(0.21..0.31)
            },
            open_fraction: r.random_range(0.32..0.62),
            depth: r.random_range(0.054..0.125),
        }),
        lens: (p.style != 0).then(|| Lens {
            height: if p.style == 1 {
                r.random_range(0.16..0.235)
            } else {
                r.random_range(0.29..0.46)
            },
            depth: r.random_range(0.116..0.19),
            ribs: r.random_range(4..=9),
            across: r.random_bool(0.35),
        }),
    }
}

impl Grille {
    fn openings(&self, case: &Case, holes: &mut Vec<Rect>) {
        let p = case.p;
        let field = case.s.xy() * Vec2::new(p.grille_fraction, self.field_height);
        let center = case.center - Vec2::Y * case.s.y * if p.style == 0 { 0.052 } else { 0.19 };
        let split = matches!(self.pattern, Pattern::Split);
        holes.reserve(if split { 2 * p.slots } else { p.slots });
        for i in 0..p.slots {
            let t = (i as f32 + 0.5) / p.slots as f32 - 0.5;
            let pitch = self.open_fraction / p.slots as f32;
            let row = center + Vec2::Y * (t * field.y);
            match self.pattern {
                Pattern::Vertical => holes.push(Rect::new(
                    center + Vec2::X * (t * field.x),
                    field * Vec2::new(pitch, 1.),
                )),
                Pattern::Split => {
                    for side in [-1., 1.] {
                        holes.push(Rect::new(
                            row + Vec2::X * (side * 0.27 * field.x),
                            field * Vec2::new(0.46, pitch),
                        ));
                    }
                }
                pattern => {
                    // Shorter chord lengths at the perimeter of a round driver.
                    let width = if matches!(pattern, Pattern::Oval) {
                        (1. - 4. * t * t).sqrt()
                    } else {
                        1.
                    };
                    holes.push(Rect::new(row, field * Vec2::new(width, pitch)));
                }
            }
        }
        if split {
            holes.sort_unstable_by(|a, b| a.lo.x.total_cmp(&b.lo.x));
        }
    }
}

pub(super) fn build(
    a: &mut Assembly,
    case: &Case,
    grille: Option<Grille>,
    lens: Option<Lens>,
    holes: &mut Vec<Rect>,
) {
    let s = case.s;
    if let Some(grille) = grille {
        grille.openings(case, holes);
        case.recesses(a, holes, grille.depth * s.z);
    }
    if let Some(lens) = lens {
        window(a, case, lens);
    }
    let led = case.center + s.xy() * Vec2::new(0.32, -0.39);
    button(
        a.part(Surface::Light, case.label),
        led.extend(case.front),
        s.x.min(s.y) * 0.012,
        s.z * 0.023,
    );
}

// Continuous fluted cover, including the scalloped ends. The facets provide
// highlight variation without placing a second layer of ribs above a flat lens.
fn window(a: &mut Assembly, case: &Case, lens: Lens) {
    let center = case.center + Vec2::Y * case.s.y * if case.p.style == 1 { 0.111 } else { -0.035 };
    let size = case.s.xy() * Vec2::new(case.p.lens_fraction, lens.height);
    let d = case.s.z * lens.depth;
    let base = case.front + 0.48 * d;
    let win = size * Vec2::new(0.89, 0.84);
    let rim = format!("{}#finish{}", case.label, FINISH_BASE + 1);
    electrical::edge(
        a.part(Surface::Plastic, &rim),
        Rect::new(center, size),
        case.front - 0.00045,
        Rect::new(center, win),
        base,
        false,
    );
    let (axis, end) = if lens.across {
        (Vec2::Y, Vec2::X)
    } else {
        (Vec2::X, Vec2::Y)
    };
    let count = lens.ribs * 2;
    let section = |i: usize| {
        let t = i as f32 / count as f32 - 0.5;
        let mid = center + win * axis * t;
        let height = case.front + d * (0.88 + (i % 2) as f32 * 0.12 - 0.75 * t * t);
        let [left, right] = [-0.5, 0.5].map(|k| mid + win * end * k);
        [
            left.extend(base),
            left.extend(height),
            right.extend(height),
            right.extend(base),
        ]
    };
    // Glossy leading facets and a diffuse return face share the same ridge.
    // Use the existing two opaque finishes so all optical paths see the cover.
    let polished = a.part(Surface::Plastic, &rim);
    for i in (0..count).step_by(2) {
        let [_, p, q, _] = section(i);
        let [_, r, s, _] = section(i + 1);
        polished.metric_quad([p, r, s, q], Vec3::Z);
    }
    let g = a.part(Surface::Paper, case.label);
    let mut prev = section(0);
    g.metric_quad(prev, -axis.extend(0.));
    for i in 1..=count {
        let next = section(i);
        for (j, n) in [-end.extend(0.), Vec3::Z, end.extend(0.)]
            .into_iter()
            .enumerate()
        {
            if j != 1 || i % 2 == 0 {
                g.metric_quad([prev[j], next[j], next[j + 1], prev[j + 1]], n);
            }
        }
        prev = next;
    }
    g.metric_quad(prev, axis.extend(0.));
}
