//! Garden boundary seen through glazing. Continue a sightline across an
//! existing terrace to the far edge of the lot. Use the architectural
//! openings only, so the landscape cannot move when a rig changes.
use super::*;

pub(super) const MAX_STEMS: usize = 7;

pub(super) fn facing(windows: &[WindowView], lot: &Parcel) -> Option<Vec2> {
    windows
        .iter()
        .filter_map(|w| {
            let delta = lot.center - w.center;
            let range = delta.length();
            if !(3.0..=15.0).contains(&range) || w.head.min(2.4) - w.sill.max(0.8) < 0.4 {
                return None;
            }
            let incidence = w.normal.dot(delta) / range;
            let weight = incidence * w.width.min(3.) / range;
            (incidence > 0.76).then_some((weight, w.center))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, center)| center)
}

pub(super) fn plan(
    seed: u64,
    sites: &[Parcel],
    windows: &[WindowView],
    margin: &mut Margin,
) -> Vec<Belt> {
    let limit = margin.limit;
    let nursery = planting::collection(seed);
    let mut rows = Vec::new();
    let mut budget = MAX_STEMS;
    for site in sites.iter().filter(|p| matches!(p.kind, 2 | 3)) {
        let Some(eye) = facing(windows, site) else {
            continue;
        };
        let mut r = stream(site.seed, u64::from_le_bytes(*b"ViewGaps"));
        let habit = Habit::sample(nursery, &mut r);
        let reach = site.size.min_element() * 0.42;
        let forward = (site.center - eye).normalize();
        let axis = Vec2::from_angle(-site.yaw);
        // Behind a shop there may only be room for a pair of trees
        // visible past one end. Try the terrace interior first, then its
        // four corners. Aim points always remain within the actual deck.
        for trial in 0..14 {
            let narrow = trial >= 6;
            let aim = if narrow {
                let sx = if trial & 1 == 0 { 1. } else { -1. };
                let sy = if trial & 2 == 0 { 1. } else { -1. };
                let uv = Vec2::new(sx, sy) * site.size * r.random_range(0.34..0.49);
                site.center + axis.rotate(uv)
            } else {
                site.center + forward.perp() * r.random_range(-reach..reach)
            };
            let d = (aim - eye).normalize();
            let size = if narrow {
                Vec2::new(r.random_range(4.1..6.6), r.random_range(2.25..3.2))
            } else {
                Vec2::new(r.random_range(6.2..11.4), r.random_range(3.1..5.2))
            };
            let height = match habit {
                Habit::Conifer | Habit::Vase => r.random_range(5.0_f32..9.4),
                _ => r.random_range(3.6..7.3),
            } * if narrow { 0.76 } else { 1. };
            let radius = (limit * limit - height * height - 0.25 * size.x * size.x).sqrt()
                - 0.5 * size.y
                - if narrow {
                    r.random_range(0.2..1.5)
                } else {
                    r.random_range(0.4..3.0)
                };
            let offset = eye.dot(d);
            let span = radius * radius - eye.length_squared() + offset * offset;
            if span <= 0. {
                continue;
            }
            let along = span.sqrt() - offset;
            if along <= aim.distance(eye) {
                continue;
            }
            let center = eye + d * along;
            let row = Belt {
                center,
                size,
                height,
                habit,
                yaw: center.x.atan2(center.y) + r.random_range(-0.27..0.27),
                count: if narrow {
                    2
                } else {
                    ((size.x / r.random_range(2.2..3.6)).round() as usize).clamp(2, budget.min(4))
                },
                seed: r.random(),
            };
            let area = row.footprint();
            if below_sky(center, size, row.yaw, height, limit)
                && margin.clear(area)
                && margin.visible(eye, center)
            {
                margin.reserved.push(area);
                rows.push(row);
                budget -= row.count;
                if rows.len() == 2 || budget < 2 {
                    return rows;
                }
                break;
            }
        }
    }
    rows
}
