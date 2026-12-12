//! Physical presentation surfaces. Area and aspect are separate random draws;
//! installation clearance, rather than a catalogue of repeated widths, decides
//! whether the sampled panel fits its supporting wall.
use super::*;

pub(super) fn aspect(kind: ObjectKind, rng: &mut ChaCha8Rng) -> f32 {
    let (lo, hi): (f32, f32) = match kind {
        ObjectKind::Display => {
            // Most video panels retain plausible manufactured proportions;
            // portrait signage and ultrawide installations remain available.
            if rng.random_bool(0.23) {
                (0.50, 0.82)
            } else {
                (1.30, 2.65)
            }
        }
        ObjectKind::Whiteboard => (0.60, 3.8),
        _ => (0.30, 3.6),
    };
    rng.random_range(lo.ln()..hi.ln()).exp()
}

/// Keep the primary surface useful even on a narrow return. A group that
/// cannot also fit framed work may still install its primary panel alone.
pub(super) fn panels(
    width: f32,
    gap: f32,
    mixed: bool,
    rng: &mut ChaCha8Rng,
) -> Vec<(ObjectKind, Vec2, Vec3)> {
    let (kind, minimum_height) = if rng.random_bool(0.58) {
        (ObjectKind::Whiteboard, 0.24)
    } else {
        (ObjectKind::Display, 0.20)
    };
    let aspect = aspect(kind, rng);
    let minimum = (minimum_height * aspect).max(0.33);
    let maximum = width.min(aspect * rng.random_range(1.20..1.90));
    if minimum > maximum {
        return Vec::new();
    }
    let with_art = mixed && width - minimum >= gap + 0.36;
    let limit = if with_art {
        maximum.min(width - gap - 0.36)
    } else {
        maximum
    };
    let from = minimum.max(limit * if with_art { 0.50 } else { 0.65 });
    let screen_width = from + (limit - from) * rng.random::<f32>();
    let height = screen_width / aspect;
    // Change the wall coordinates only. Reflecting the object transform
    // would reverse text, tray contents and off-centre hardware.
    let side = if with_art && rng.random_bool(0.5) {
        -1.
    } else {
        1.
    };
    let x = if with_art {
        -side * (width - screen_width) * 0.5
    } else {
        0.
    };
    let mut panels = Vec::with_capacity(if with_art { 4 } else { 1 });
    panels.push((
        kind,
        Vec2::new(x, -height * 0.5),
        Vec3::new(screen_width, height, rng.random_range(0.045..0.115)),
    ));
    if !with_art {
        return panels;
    }

    // The side works have their own scale. Reserve a usable sheet per row
    // before distributing the surplus so three prints never become slivers.
    let side_width = width - screen_width - gap;
    let count = rng.random_range(1..=3);
    let target = height.clamp(0.68, 1.58);
    let low = (target * 0.82).min(side_width * 2.);
    let high = (target * 1.36).min(1.78).min(side_width * 2.6);
    let stack = rng.random_range(low..high);
    let row_min = 0.15;
    let spacing = gap.min((stack - row_min * count as f32) / count as f32);
    let surplus = stack - spacing * (count - 1) as f32 - row_min * count as f32;
    let mut weights = [0.; 3];
    let weights = &mut weights[..count];
    for w in &mut *weights {
        *w = rng.random_range(0.4..1.6);
    }
    let sum = weights.iter().sum::<f32>();
    let mut y = -stack * 0.5 + rng.random_range(-0.20..0.20);
    for &weight in weights.iter() {
        let h = row_min + surplus * weight / sum;
        let wide = side_width.min(h * 3.35).min(3.);
        let narrow = (0.57 * wide).max(0.18).max(0.32 * h);
        let w = rng.random_range(narrow..wide);
        // Keep the side works together on long walls. Free wall beyond the
        // prints belongs to the group placement pass, not individual rows.
        let slack = (side_width - w).min(0.55 * w).min(0.30);
        let x = width * 0.5 - side_width + w * 0.5 + rng.random::<f32>() * slack;
        panels.push((
            ObjectKind::WallArt,
            Vec2::new(side * x, y),
            Vec3::new(w, h, rng.random_range(0.024..0.055)),
        ));
        y += h + spacing;
    }
    panels
}

pub(crate) fn standalone_size(kind: ObjectKind, rng: &mut ChaCha8Rng) -> Vec3 {
    let a = aspect(kind, rng);
    let (low, high, max_height, depth): (f32, f32, f32, std::ops::Range<f32>) = match kind {
        ObjectKind::Display => (0.48, 1.65, 1.65, 0.035..0.10),
        ObjectKind::Whiteboard => (0.46, 1.85, 1.85, 0.07..0.16),
        _ => (0.22, 1.40, 1.95, 0.02..0.07),
    };
    let max_scale = high.min(max_height * a.sqrt());
    let scale = rng
        .random_range(low.min(max_scale * 0.8).ln()..max_scale.ln())
        .exp();
    Vec3::new(scale * a.sqrt(), scale / a.sqrt(), rng.random_range(depth))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects;
    #[test]
    fn physical_displays_span_sizes_aspects_and_keep_valid_geometry() {
        for kind in [
            ObjectKind::WallArt,
            ObjectKind::Whiteboard,
            ObjectKind::Display,
        ] {
            let mut min = Vec2::splat(f32::INFINITY);
            let mut max = Vec2::ZERO;
            for seed in 0..256 {
                let size = standalone_size(kind, &mut stream(seed, 811));
                assert_eq!(size, standalone_size(kind, &mut stream(seed, 811)));
                let stats = Vec2::new(size.x * size.y, size.x / size.y);
                min = min.min(stats);
                max = max.max(stats);
                let mut object = objects::audit::fixture(kind, seed);
                object.size = size;
                let assembly = objects::build_object(&object);
                objects::audit::check(&object, &assembly)
                    .unwrap_or_else(|e| panic!("{kind:?}/{seed}/{size:?}: {e}"));
            }
            assert!(
                max.x / min.x > 8.,
                "{kind:?}: insufficient area range {min:?}..{max:?}"
            );
            assert!(
                max.y / min.y > 4.,
                "{kind:?}: insufficient aspect range {min:?}..{max:?}"
            );
        }
    }
}
