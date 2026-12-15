use super::*;

/// The frame terminates at the inset face. The print and surround share edges.
pub(super) fn inset_panel(
    board: &mut Assembly,
    finish: Surface,
    label: &str,
    size: Vec3,
    center_m: Vec2,
    size_m: Vec2,
    slot: usize,
) {
    let half = size.truncate() * 0.5;
    let paper = size_m * 0.5;
    let front = size.z * 0.5;
    let bevel = (size.z * 0.14).min(size_m.min_element() * 0.012);
    let ring = |center: Vec2, half: Vec2, z: f32| {
        [
            Vec2::new(-1., -1.),
            Vec2::new(1., -1.),
            Vec2::ONE,
            Vec2::new(-1., 1.),
        ]
        .map(|corner| (center + half * corner).extend(z))
    };
    let back = ring(Vec2::ZERO, half, -front);
    let edge = ring(Vec2::ZERO, half, front - bevel);
    let rim = ring(Vec2::ZERO, half - bevel, front);
    let lip = ring(center_m, paper + bevel * 0.6, front);
    let insert = ring(center_m, paper, front - bevel);
    let g = board.part(finish, label);
    g.metric_quad(back, Vec3::NEG_Z);
    for (i, outside) in [Vec3::NEG_Y, Vec3::X, Vec3::Y, Vec3::NEG_X]
        .into_iter()
        .enumerate()
    {
        let j = (i + 1) % 4;
        for (a, b, normal) in [
            (back, edge, outside),
            (edge, rim, Vec3::Z),
            (rim, lip, Vec3::Z),
            (lip, insert, Vec3::Z),
        ] {
            g.metric_quad([a[i], a[j], b[j], b[i]], normal);
        }
    }
    let label = format!("{label}#finish{slot}#uv_local");
    board.part(Surface::PrintedPaper, &label).vertex_quad(
        insert,
        [Vec3::Z; 4],
        [[0., 1.], [1., 1.], [1., 0.], [0., 0.]],
    );
}
