//! Bounded A* at lens height; every edge sweeps the actual camera clearance.
use super::super::layout::{segment_hits_box, CAMERA_CLEARANCE};
use super::*;
mod grid;
use grid::Band;
pub(super) use grid::Search as Grid;

/// Reflect a desired endpoint into the actual proposal domain instead of
/// discarding a free origin simply because a long draw crossed its boundary.
/// Bounded endpoint candidates still pass full swept-path and overlap checks.
pub(super) fn fit_endpoint(
    scene: &IndoorManifest,
    clearance: &super::clearance::Clearance,
    start: Vec3,
    end: Vec3,
    min: f32,
) -> Option<Vec3> {
    let (lo, hi) = if scene.camera_settings.primary_room {
        scene.primary_room_bounds()
    } else {
        (-scene.room_size.xz() * 0.5, scene.room_size.xz() * 0.5)
    };
    let lo = lo + Vec2::splat(0.55);
    let hi = hi - Vec2::splat(0.55);
    let size = hi - lo;
    if !size.is_finite() || size.min_element() <= 0. {
        return None;
    }
    let folded = Vec2::new(
        (end.x - lo.x).rem_euclid(size.x * 2.),
        (end.z - lo.y).rem_euclid(size.y * 2.),
    );
    let p = lo + size - (folded - size).abs();
    let reflected = Vec3::new(p.x, start.y, p.y);
    [
        reflected,
        start.lerp(reflected, 0.85),
        start.lerp(reflected, 0.70),
    ]
    .into_iter()
    .find(|p| p.distance(start) + 1e-4 >= min && clearance.point_clear(scene, *p))
}
pub(super) fn route(
    scene: &IndoorManifest,
    clearance: &super::clearance::Clearance,
    start: Vec3,
    end: Vec3,
) -> Option<Vec<Vec3>> {
    if clearance.path_clear(scene, start, end) {
        return Some(vec![start, end]);
    }
    if !clearance.point_clear(scene, end) {
        return None;
    }
    let step = 0.28;
    let point = |(x, z): (i32, i32)| Vec3::new(x as f32 * step, start.y, z as f32 * step);
    let cell = |p: Vec3| ((p.x / step).round() as i32, (p.z / step).round() as i32);
    let (a, b) = (cell(start), cell(end));
    let pad = Vec3::splat(CAMERA_CLEARANCE);
    let obstacles = |a: Vec3, b: Vec3| {
        clearance
            .near(scene, a, b, CAMERA_CLEARANCE)
            .iter()
            .map(move |&(lo, hi)| (lo - pad, hi + pad))
    };
    let primary = scene
        .camera_settings
        .primary_room
        .then(|| scene.primary_region());
    let inside = |a: Vec3, b: Vec3| {
        (a.x.abs().max(b.x.abs()) < scene.room_size.x * 0.5 - 0.5)
            && (a.z.abs().max(b.z.abs()) < scene.room_size.z * 0.5 - 0.5)
            && primary.as_ref().is_none_or(|region| {
                region.contains_projection(a.xz(), CAMERA_CLEARANCE)
                    && region.contains_projection(b.xz(), CAMERA_CLEARANCE)
            })
    };
    let clear = |a: Vec3, b: Vec3| {
        inside(a, b)
            && !obstacles(a, b).any(|(lo, hi)| segment_hits_box(a, b, lo, hi))
            && scene
                .envelope
                .as_ref()
                .is_none_or(|e| e.segment_clear(scene.room_size, a, b, CAMERA_CLEARANCE))
    };
    if !clear(start, point(a)) || !clear(point(b), end) {
        return None;
    }
    let cells = clearance
        .navigation
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .path(a, b, start.y, |from, to| {
            let (p, q) = (point(from), point(to));
            if !inside(p, q) {
                return Band::blocked();
            }
            Band::level(scene, p, q, obstacles(p, q))
        })?;
    let mut path = Vec::with_capacity(cells.len() + 2);
    path.push(start);
    path.extend(cells.into_iter().map(point));
    path.push(end);
    let mut simplified = vec![start];
    let mut i = 0;
    while i + 1 < path.len() {
        let j = (i + 1..path.len())
            .rev()
            .find(|&j| clear(path[i], path[j]))?;
        if path[j].distance(*simplified.last().unwrap()) > 0.001 {
            simplified.push(path[j]);
        }
        i = j;
    }
    // Round only corners whose entire swept arc is clear. Unsafe corner
    // cuts retain the original valid vertex instead of clipping furniture.
    let mut rounded = vec![start];
    for triple in simplified.windows(3) {
        let corner = triple[1];
        let trim = (corner.distance(triple[0]).min(corner.distance(triple[2])) * 0.22).min(0.4);
        let before = corner + (triple[0] - corner).normalize_or_zero() * trim;
        let after = corner + (triple[2] - corner).normalize_or_zero() * trim;
        let arc: Vec<_> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                before.lerp(corner, t).lerp(corner.lerp(after, t), t)
            })
            .collect();
        if arc.windows(2).all(|p| clear(p[0], p[1])) {
            rounded.extend(arc);
        } else {
            rounded.push(corner);
        }
    }
    rounded.push(end);
    Some(rounded)
}
