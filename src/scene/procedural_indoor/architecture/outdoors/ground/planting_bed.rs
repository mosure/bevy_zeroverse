//! Distinguish edged planting beds from soft ground that grades into its site.
//! Both retain the root elevation of the actual planting plan.
use super::*;

pub(in super::super) fn build(a: &mut Assembly, p: &Parcel, plants: &[IndoorObject]) {
    let cover = Cover::garden(p.seed);
    let g = a.part(cover.surface(), &cover.label("floor"));
    let mut rng = stream(p.seed, u64::from_le_bytes(*b"BedEdges"));
    let tf =
        Transform::from_xyz(p.center.x, 0., p.center.y).with_rotation(Quat::from_rotation_y(p.yaw));
    if rng.random_bool(0.28) {
        g.cuboid(
            Vec3::new(p.size.x, 0.11, p.size.y),
            0.012,
            tf.with_translation(tf.translation - 0.025 * Vec3::Y),
        );
        return;
    }
    let half = p.size * 0.5;
    let frame = Frame::new(p.center, p.yaw);
    let roots = || plants.iter().map(|o| frame.local(o.position.xz()));
    let edge =
        |extent: f32, limit: f32, draw: f32| draw.min(extent * 0.20).min((limit - 0.075).max(0.));
    let mut lo = -half;
    let mut hi = half;
    for axis in 0..2 {
        let near = roots()
            .map(|r| r[axis] + half[axis])
            .fold(f32::INFINITY, f32::min);
        let far = roots()
            .map(|r| half[axis] - r[axis])
            .fold(f32::INFINITY, f32::min);
        lo[axis] += edge(half[axis], near, rng.random_range(0.09..0.46));
        hi[axis] -= edge(half[axis], far, rng.random_range(0.09..0.46));
    }
    let corners = |lo: Vec2, hi: Vec2| [lo, Vec2::new(lo.x, hi.y), hi, Vec2::new(hi.x, lo.y)];
    let top = corners(lo, hi);
    let foot = corners(-half, half);
    let cuts = top.map(|corner| {
        let clearance = roots()
            .map(|r| (r - corner).abs().element_sum())
            .fold(f32::INFINITY, f32::min);
        (rng.random_range(0.10..0.44_f32) * (hi - lo).min_element())
            .min((clearance - 0.12).max(0.035))
    });
    let ring = |corners: [Vec2; 4], y: f32| -> [Vec3; 8] {
        std::array::from_fn(|i| {
            let k = i / 2;
            let next = (k + if i % 2 == 0 { 3 } else { 1 }) % 4;
            let v = corners[k] + (corners[next] - corners[k]).normalize() * cuts[k];
            tf.transform_point(Vec3::new(v.x, y, v.y))
        })
    };
    let top = ring(top, PATIO);
    let foot = ring(foot, GRADE - 0.006);
    for i in [1, 3, 5] {
        let pts = [top[0], top[i], top[i + 1], top[i + 2]];
        g.vertex_quad(pts, [Vec3::Y; 4], pts.map(|v| [v.x, -v.z]));
    }
    for (i, &start) in foot.iter().enumerate() {
        let j = (i + 1) % 8;
        g.metric_quad([start, foot[j], top[j], top[i]], Vec3::Y);
    }
}
