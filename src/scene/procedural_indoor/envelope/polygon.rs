//! Simple polygon operations in metric X/Z coordinates. Concave outlines are
//! triangulated before clipping, so a courtyard notch never acquires a floor.
use bevy::prelude::*;

mod outside;
pub use outside::outside;

/// Shortest buildable wall segment in a room footprint, in metres.
pub(super) const MIN_WALL_EDGE_M: f32 = 0.08;

pub fn area(p: &[Vec2]) -> f32 {
    signed_area(p) as f32
}

// Widen before subtracting: clipped f32 vertices can delimit a valid sliver
// much smaller than a fixed metric epsilon. Use the same determinant/sign for
// degeneracy, convexity and triangle containment, without inflating its edges.
fn orient(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.as_dvec2() - a.as_dvec2()).perp_dot(c.as_dvec2() - a.as_dvec2())
}

fn signed_area(p: &[Vec2]) -> f64 {
    p.get(1..).map_or(0., |tail| {
        tail.windows(2)
            .map(|edge| orient(p[0], edge[0], edge[1]))
            .sum::<f64>()
            * 0.5
    })
}

pub fn edges(p: &[Vec2]) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
    p.windows(2)
        .map(|pair| (pair[0], pair[1]))
        .chain(p.last().zip(p.first()).map(|(&last, &first)| (last, first)))
}

/// Offset from a CCW vertex which is one metre inside both incident wall
/// planes. The tangent component changes sign at a re-entrant corner.
pub(crate) fn inset_direction(outline: &[Vec2], vertex: usize) -> Vec2 {
    let n = outline.len();
    let previous = (outline[vertex] - outline[(vertex + n - 1) % n])
        .normalize()
        .perp();
    let next = (outline[(vertex + 1) % n] - outline[vertex])
        .normalize()
        .perp();
    let denominator = 1. + previous.dot(next);
    if denominator > 1e-5 {
        (previous + next) / denominator
    } else {
        // Close to a cusp use the squared bisector length to avoid cancellation
        // in 1 + dot. Exactly reversing edges do not admit mitred stock.
        let sum = previous.as_dvec2() + next.as_dvec2();
        (2. * sum / sum.length_squared().max(f64::MIN_POSITIVE)).as_vec2()
    }
}

/// X follows a counterclockwise wall, Y is up and +Z faces the occupied space.
pub(crate) fn wall_frame(a: Vec2, b: Vec2) -> Transform {
    let d = b - a;
    let c = (a + b) * 0.5;
    Transform::from_xyz(c.x, 0., c.y).with_rotation(Quat::from_rotation_y((-d.y).atan2(d.x)))
}

pub(crate) fn point_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    if a.distance_squared(b) < 1e-12 {
        return p.distance(a);
    }
    p.distance(a + (b - a) * ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0., 1.))
}

#[inline]
fn crosses_rightward_ray(p: Vec2, a: Vec2, b: Vec2) -> bool {
    (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
}

pub fn contains(poly: &[Vec2], p: Vec2, margin: f32) -> bool {
    let mut inside = false;
    // On an axis-aligned wall the projected point has exactly the wall's
    // constant coordinate. Its perpendicular distance bounds the segment
    // distance even beyond either endpoint. Keep a guard at the comparison.
    let band = (margin.max(1e-6) + 1e-6).next_up();
    for (a, b) in edges(poly) {
        if a.y == b.y && (p.y - a.y).abs() > band {
            continue; // Horizontal edges also contribute zero winding.
        }
        if a.x != b.x || (p.x - a.x).abs() <= band {
            let distance = point_segment(p, a, b);
            if distance < margin - 1e-6 {
                return false;
            }
            if distance < 1e-6 && margin <= 0. {
                return true;
            }
        }
        if crosses_rightward_ray(p, a, b) {
            inside = !inside;
        }
    }
    inside
}

fn intersects(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b - a;
    let cd = d - c;
    let denominator = ab.perp_dot(cd);
    if denominator.abs() < 1e-8 {
        if ab.length_squared() < 1e-12 {
            return point_segment(a, c, d) < 1e-6;
        }
        if (c - a).perp_dot(ab).abs() > 1e-6 {
            return false;
        }
        let lo = (c - a).dot(ab) / ab.length_squared();
        let hi = (d - a).dot(ab) / ab.length_squared();
        return lo.min(hi) <= 1. && lo.max(hi) >= 0.;
    }
    let t = (c - a).perp_dot(cd) / denominator;
    let u = (c - a).perp_dot(ab) / denominator;
    (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)
}

/// Continuous capsule containment, including concave boundaries and tangencies.
pub fn segment_inside(poly: &[Vec2], a: Vec2, b: Vec2, margin: f32) -> bool {
    contains(poly, a, margin) && segment_from_inside(poly, a, b, margin)
}

/// The preceding chord has already qualified `a` at this same margin.
pub(super) fn segment_from_inside(poly: &[Vec2], a: Vec2, b: Vec2, margin: f32) -> bool {
    if margin > 0. {
        // Test the endpoint and its swept chord in the same edge walk.
        segment_boundary_clear::<true>(poly, a, b, margin)
    } else {
        // At zero margin the endpoint may be on the boundary, where contains
        // accepts a point independently of the winding count.
        !margin.is_nan()
            && contains(poly, b, margin)
            && segment_boundary_clear::<false>(poly, a, b, margin)
    }
}

/// point_segment reconstructs a + (b-a)*t for clamped t. Include its rounded
/// endpoint as well as b when bounding the projection on either axis.
#[inline]
fn projection_bounds(a: Vec2, b: Vec2) -> (Vec2, Vec2) {
    let end = a + (b - a);
    (a.min(b).min(end), a.max(b).max(end))
}

fn segment_boundary_clear<const CHECK_END: bool>(
    poly: &[Vec2],
    a: Vec2,
    b: Vec2,
    margin: f32,
) -> bool {
    let (lo, hi) = projection_bounds(a, b);
    let band = (margin.max(0.) + 1e-6).next_up();
    let mut inside = !CHECK_END;
    for (c, d) in edges(poly) {
        if CHECK_END && crosses_rightward_ray(b, c, d) {
            inside = !inside;
        }
        // Preserve the exact crossing test even on short, nearly parallel
        // edges. Disjoint padded projections can skip all four distances.
        if intersects(a, b, c, d) {
            return false;
        }
        let (lower, upper) = projection_bounds(c, d);
        if lo.x - upper.x > band
            || lower.x - hi.x > band
            || lo.y - upper.y > band
            || lower.y - hi.y > band
        {
            continue;
        }
        // Keep both comparisons. Adding epsilon and subtracting it round
        // differently at a grazing contact.
        let endpoint = point_segment(b, c, d);
        if (CHECK_END && endpoint < margin - 1e-6)
            || ![
                endpoint,
                point_segment(a, c, d),
                point_segment(c, a, b),
                point_segment(d, a, b),
            ]
            .into_iter()
            .all(|x| x + 1e-6 >= margin)
        {
            return false;
        }
    }
    inside
}

pub fn box_inside(poly: &[Vec2], lo: Vec2, hi: Vec2, margin: f32) -> bool {
    contains(poly, lo, margin) && box_from_inside_corner(poly, lo, hi, margin)
}

/// Lower-left membership has been tested at the same margin. All four edges
/// share their endpoints, so qualify each remaining corner only once.
pub(in crate::scene::procedural_indoor) fn box_from_inside_corner(
    poly: &[Vec2],
    lo: Vec2,
    hi: Vec2,
    margin: f32,
) -> bool {
    let corners = [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)];
    !margin.is_nan()
        && corners[1..].iter().all(|&p| contains(poly, p, margin))
        && edges(&corners).all(|(a, b)| segment_boundary_clear::<false>(poly, a, b, margin))
}

/// Triangulate a simple polygon into CCW triangles, preserving thin pieces.
/// Degenerate/non-finite inputs produce no triangles. Untriangulable input is
/// reported and discarded as a whole, never emitted as a partial surface.
pub fn triangles(poly: &[Vec2]) -> Vec<[Vec2; 3]> {
    if poly.len() < 3 || !poly.iter().all(|p| p.is_finite()) {
        return Vec::new();
    }
    let winding = signed_area(poly);
    if winding == 0. {
        return Vec::new();
    }
    let mut indices: Vec<_> = (0..poly.len()).collect();
    if winding < 0. {
        indices.reverse();
    }
    let mut result = Vec::with_capacity(poly.len() - 2);
    // Half-plane clipping can repeat a vertex on a clip plane or retain a
    // collinear run. Ear removal can expose another such run, so normalize on
    // every iteration. Only exact zero-area vertices are redundant.
    loop {
        if indices.len() < 3 {
            return result;
        }
        let redundant = (0..indices.len()).find(|&i| {
            let a = poly[indices[(i + indices.len() - 1) % indices.len()]];
            let b = poly[indices[i]];
            let c = poly[indices[(i + 1) % indices.len()]];
            orient(a, b, c) == 0.
        });
        if let Some(i) = redundant {
            indices.remove(i);
            continue;
        }
        let ear = (0..indices.len()).find(|&i| {
            let ids = [
                indices[(i + indices.len() - 1) % indices.len()],
                indices[i],
                indices[(i + 1) % indices.len()],
            ];
            let [a, b, c] = ids.map(|j| poly[j]);
            orient(a, b, c) > 0.
                && indices.iter().all(|j| {
                    ids.contains(j) || {
                        let p = poly[*j];
                        orient(a, b, p) < 0. || orient(b, c, p) < 0. || orient(c, a, p) < 0.
                    }
                })
        });
        let Some(ear) = ear else {
            warn!("cannot triangulate envelope polygon: {poly:?}");
            return Vec::new();
        };
        result.push([
            poly[indices[(ear + indices.len() - 1) % indices.len()]],
            poly[indices[ear]],
            poly[indices[(ear + 1) % indices.len()]],
        ]);
        if indices.len() == 3 {
            return result;
        }
        indices.remove(ear);
    }
}

// A clipped convex polygon is still convex. Rounding intersections back to
// f32 can introduce a one-ULP backtracking edge (seed 106), so restore that
// invariant with sign predicates, not a distance/area epsilon. This helper is
// deliberately confined to convex clipping, never to a concave footprint.
pub(super) fn convex_hull(mut points: Vec<Vec2>) -> Vec<Vec2> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    fn append(hull: &mut Vec<Vec2>, p: Vec2) {
        while hull.len() >= 2 && orient(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0. {
            hull.pop();
        }
        hull.push(p);
    }
    let mut lower = Vec::with_capacity(points.len());
    let mut upper = Vec::with_capacity(points.len());
    for (&a, &b) in points.iter().zip(points.iter().rev()) {
        append(&mut lower, a);
        append(&mut upper, b);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Clip a convex polygon by one half plane, n.dot(p) >= offset.
/// The result is a convex CCW ring, or fewer than three vertices if collapsed.
pub fn clip(poly: &[Vec2], n: Vec2, offset: f32) -> Vec<Vec2> {
    let mut result = Vec::new();
    let n = n.as_dvec2();
    let offset = f64::from(offset);
    for (a, b) in edges(poly) {
        let da = n.dot(a.as_dvec2()) - offset;
        let db = n.dot(b.as_dvec2()) - offset;
        if da >= 0. {
            result.push(a);
        }
        if (da >= 0.) != (db >= 0.) {
            result
                .push((a.as_dvec2() + (b.as_dvec2() - a.as_dvec2()) * (da / (da - db))).as_vec2());
        }
    }
    convex_hull(result)
}

pub fn clip_box(poly: &[Vec2], lo: Vec2, hi: Vec2) -> Vec<Vec2> {
    let mut p = poly.to_vec();
    for (n, d) in [
        (Vec2::X, lo.x),
        (-Vec2::X, -hi.x),
        (Vec2::Y, lo.y),
        (-Vec2::Y, -hi.y),
    ] {
        p = clip(&p, n, d);
    }
    p
}

/// Integrate clipped signed fan triangles. Oppositely oriented pieces cancel
/// outside a concave outline, including disconnected intersections. Unlike
/// clipping a convex hull, this cannot fill a notch. Fixed scratch storage keeps
/// primary-domain queries allocation-free in camera clearance hot loops.
pub(crate) fn clipped_area(outline: &[Vec2], lo: Vec2, hi: Vec2) -> f64 {
    let Some(origin) = outline.first() else {
        return 0.;
    };
    let mut area = 0.;
    for edge in outline[1..].windows(2) {
        let mut points = [bevy::math::DVec2::ZERO; 12];
        points[..3].copy_from_slice(&[origin.as_dvec2(), edge[0].as_dvec2(), edge[1].as_dvec2()]);
        let mut length = 3;
        for (axis, boundary, sign) in [(0, lo.x, 1.), (0, hi.x, -1.), (1, lo.y, 1.), (1, hi.y, -1.)]
        {
            let mut next = [bevy::math::DVec2::ZERO; 12];
            let mut count = 0;
            for i in 0..length {
                let a = points[i];
                let b = points[(i + 1) % length];
                let da = (a[axis] - f64::from(boundary)) * sign;
                let db = (b[axis] - f64::from(boundary)) * sign;
                if da >= 0. {
                    next[count] = a;
                    count += 1;
                }
                if (da >= 0.) != (db >= 0.) {
                    next[count] = a + (b - a) * (da / (da - db));
                    count += 1;
                }
            }
            points = next;
            length = count;
        }
        for i in 1..length.saturating_sub(1) {
            area += (points[i] - points[0]).perp_dot(points[i + 1] - points[0]) * 0.5;
        }
    }
    area.abs()
}

pub fn line_intervals(poly: &[Vec2], axis: usize, coordinate: f32) -> Vec<(f32, f32)> {
    let other = 1 - axis;
    let mut hits = Vec::new();
    for (a, b) in edges(poly) {
        if (a[axis] <= coordinate && b[axis] > coordinate)
            || (b[axis] <= coordinate && a[axis] > coordinate)
        {
            hits.push(
                a[other] + (coordinate - a[axis]) / (b[axis] - a[axis]) * (b[other] - a[other]),
            );
        }
    }
    hits.sort_by(f32::total_cmp);
    hits.as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .collect()
}

/// Longest unoccupied interval in the extent. Obstacles must be sorted by start.
pub(crate) fn widest_clear_span(extent: Vec2, sorted_obstacles: &[Vec2]) -> Vec2 {
    let mut start = extent.x;
    let mut best = Vec2::splat(start);
    for &obstacle in sorted_obstacles {
        if obstacle.x >= extent.y {
            break;
        }
        if obstacle.y <= start {
            continue;
        }
        if obstacle.x - start > best.y - best.x {
            best = Vec2::new(start, obstacle.x);
        }
        start = start.max(obstacle.y);
    }
    if extent.y - start > best.y - best.x {
        Vec2::new(start, extent.y)
    } else {
        best
    }
}

pub fn validate(poly: &[Vec2]) -> Result<(), String> {
    if poly.len() < 3 || poly.len() > 32 || !poly.iter().all(|p| p.is_finite()) || area(poly) < 4. {
        return Err("invalid envelope footprint".into());
    }
    let e: Vec<_> = edges(poly).collect();
    for (i, &(a, b)) in e.iter().enumerate() {
        if a.distance(b) < MIN_WALL_EDGE_M {
            return Err("collapsed footprint edge".into());
        }
        for (j, &(c, d)) in e.iter().enumerate().skip(i + 1) {
            if j == i + 1 || (i == 0 && j + 1 == e.len()) {
                continue;
            }
            if intersects(a, b, c, d) {
                return Err("self-intersecting footprint".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod clearance_tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn scalar_contains(poly: &[Vec2], p: Vec2, margin: f32) -> bool {
        let mut inside = false;
        for (a, b) in edges(poly) {
            let distance = point_segment(p, a, b);
            if distance < margin - 1e-6 {
                return false;
            }
            if distance < 1e-6 && margin <= 0. {
                return true;
            }
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) {
                inside = !inside;
            }
        }
        inside
    }

    fn scalar_segment(poly: &[Vec2], a: Vec2, b: Vec2, margin: f32) -> bool {
        scalar_contains(poly, a, margin)
            && scalar_contains(poly, b, margin)
            && edges(poly).all(|(c, d)| {
                !intersects(a, b, c, d)
                    && [
                        point_segment(a, c, d),
                        point_segment(b, c, d),
                        point_segment(c, a, b),
                        point_segment(d, a, b),
                    ]
                    .into_iter()
                    .all(|v| v + 1e-6 >= margin)
            })
    }

    #[test]
    fn clearance_matches_scalar_for_tangencies_and_concave_rooms() {
        let outline = [
            Vec2::ZERO,
            Vec2::new(7., 0.),
            Vec2::new(7., 3.),
            Vec2::new(4., 3.),
            Vec2::new(4., 6.),
            Vec2::new(2., 7.),
            Vec2::new(0., 7.),
        ];
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(614449169);
        for (offset, angle) in [
            (Vec2::ZERO, 0.),
            (Vec2::splat(1000.), 0.),
            (Vec2::ZERO, 0.334),
            (Vec2::new(11., -1.7), -0.137),
        ] {
            let poly = outline.map(|p| Vec2::from_angle(angle).rotate(p) + offset);
            let check = |a: Vec2, b: Vec2, margin: f32| {
                assert_eq!(
                    contains(&poly, a, margin),
                    scalar_contains(&poly, a, margin)
                );
                assert_eq!(
                    segment_inside(&poly, a, b, margin),
                    scalar_segment(&poly, a, b, margin)
                );
                let corners = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                assert_eq!(
                    box_inside(&poly, a, b, margin),
                    edges(&corners).all(|(from, to)| scalar_segment(&poly, from, to, margin))
                );
            };
            check(offset + Vec2::ONE, offset + Vec2::splat(2.), f32::NAN);
            for (c, d) in edges(&poly) {
                for margin in [0.0_f32, 1e-6, 0.2, 0.7] {
                    for delta in [margin.next_down(), margin, margin.next_up(), margin - 1e-6] {
                        let a = c.lerp(d, 0.3) + (d - c).normalize().perp() * delta;
                        for b in [a, c, d, a + Vec2::splat(1e-7), a.lerp(d, 0.6)] {
                            check(a, b, margin);
                        }
                    }
                }
            }
            for _ in 0..2048 {
                let mut point =
                    || offset + Vec2::new(rng.random_range(-2.0..9.), rng.random_range(-2.0..9.));
                let (a, b) = (point(), point());
                check(a, b, rng.random_range(0.0..0.85));
            }
        }
    }
}
