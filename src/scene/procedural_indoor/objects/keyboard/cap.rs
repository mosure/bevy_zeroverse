//! A closed molded cap. Four lower corners support an octagonal lip. Two
//! interior stations form the finger trough (fore/aft) or thumb crest (across).
use super::*;

pub(super) const CROWN: std::ops::Range<usize> = 12..22;
pub(super) const VERTICES: usize = 26;
pub(super) const INDICES: usize = 72;

pub(super) fn build(
    g: &mut Geometry,
    stock: &Caps,
    field: &Field,
    legend: u8,
    center: Vec2,
    size: Vec2,
    mold: (Profile, f32),
) {
    let (profile, row) = mold;
    let base = size * 0.5;
    let rim = base - profile.taper(stock).min(base.min_element() * 0.24);
    let corner = (rim.min_element() * 0.19).clamp(0.00038, 0.0018);
    let shape = profile.crown(stock, rim, row, legend == b' ');
    let lower = [
        Vec3::new(-base.x, -0.0003, -base.y),
        Vec3::new(-base.x, -0.0003, base.y),
        Vec3::new(base.x, -0.0003, base.y),
        Vec3::new(base.x, -0.0003, -base.y),
    ];
    let top = |p: Vec2| Vec3::new(p.x, shape.height + shape.slope * p.y, p.y);
    let upper = [
        Vec2::new(-rim.x + corner, -rim.y),
        Vec2::new(-rim.x, -rim.y + corner),
        Vec2::new(-rim.x, rim.y - corner),
        Vec2::new(-rim.x + corner, rim.y),
        Vec2::new(rim.x - corner, rim.y),
        Vec2::new(rim.x, rim.y - corner),
        Vec2::new(rim.x, -rim.y + corner),
        Vec2::new(rim.x - corner, -rim.y),
    ]
    .map(top);

    let start = g.positions.len() as u32;
    let mut vertex = |p: Vec3, n: Vec3, uv: Vec2| {
        let z = p.z + center.y;
        g.positions.push(
            field
                .frame
                .transform_point(Vec3::new(
                    p.x + center.x,
                    p.y + field.deck_y - field.slope * z,
                    z,
                ))
                .to_array(),
        );
        let normal = (n + Vec3::Z * (field.slope * n.y)).normalize();
        g.normals.push((field.frame.rotation * normal).to_array());
        g.uvs.push(uv.to_array());
    };
    let mut bevel = [Vec3::ZERO; 4];
    let mut wall = [Vec3::ZERO; 4];
    for i in 0..4 {
        let j = (i + 1) % 4;
        bevel[i] = (upper[2 * i + 1] - lower[i])
            .cross(upper[2 * i] - lower[i])
            .normalize();
        // Sum the two face-area normals of the sloping wall along this edge.
        wall[i] = (lower[j] - upper[2 * i + 1])
            .cross(upper[2 * j] - lower[i])
            .normalize();
    }
    // Keep the blank stock in its atlas cell with a nonsingular UV frame.
    let uv_scale = Vec2::splat(0.5) / base;
    let blank = |p: Vec3| keycaps::uv(b' ', p.xz() * uv_scale + 0.5);
    for i in 0..4 {
        vertex(
            lower[i],
            wall[(i + 3) % 4] + bevel[i] + wall[i],
            blank(lower[i]),
        );
    }
    for i in 0..4 {
        vertex(
            upper[2 * i],
            wall[(i + 3) % 4] + bevel[i],
            blank(upper[2 * i]),
        );
        vertex(
            upper[2 * i + 1],
            bevel[i] + wall[i],
            blank(upper[2 * i + 1]),
        );
    }

    let axis = if shape.across_board { Vec2::X } else { Vec2::Y };
    for &p in &upper {
        let unit = p.xz() / rim;
        let nearest = axis
            * unit
                .dot(axis)
                .clamp(-shape.ridge_fraction, shape.ridge_fraction);
        let gradient = (unit - nearest) * shape.depth / rim;
        vertex(
            p,
            Vec3::new(-gradient.x, 1., -shape.slope - gradient.y),
            keycaps::uv(legend, unit * 0.5 + 0.5),
        );
    }
    let station = axis * rim * shape.ridge_fraction;
    for p in [-station, station] {
        vertex(
            top(p) - Vec3::Y * shape.depth,
            Vec3::new(0., 1., -shape.slope),
            keycaps::uv(legend, p / rim * 0.5 + 0.5),
        );
    }
    for p in lower {
        vertex(p, Vec3::NEG_Y, blank(p));
    }
    for i in 0..4u32 {
        let j = (i + 1) % 4;
        let a = start + i;
        let b = start + j;
        let lip = start + 4 + 2 * i;
        let next_lip = start + 4 + 2 * j;
        g.indices
            .extend([a, lip + 1, lip, a, b, next_lip, a, next_lip, lip + 1]);
    }
    // Local stations meet the back/front or left/right triplets of the lip.
    let shift = if shape.across_board { 2 } else { 0 };
    let edge = |i: u32| start + CROWN.start as u32 + (i + shift) % 8;
    let near = start + 20;
    let far = start + 21;
    for (i, station) in [
        (6, near),
        (7, near),
        (0, near),
        (2, far),
        (3, far),
        (4, far),
    ] {
        g.indices.extend([edge(i), edge(i + 1), station]);
    }
    g.indices.extend([
        edge(1),
        edge(2),
        far,
        edge(1),
        far,
        near,
        edge(5),
        edge(6),
        near,
        edge(5),
        near,
        far,
    ]);
    let bottom = start + CROWN.end as u32;
    g.indices.extend([
        bottom,
        bottom + 2,
        bottom + 1,
        bottom,
        bottom + 3,
        bottom + 2,
    ]);
}
