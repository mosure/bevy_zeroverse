//! Square, clipped and eased corners use the same wall box and insert.
use super::*;

struct Outline {
    corners: [Vec2; 12],
    len: usize,
}

impl Outline {
    fn new(size: Vec3, inset: f32, r: f32, segments: usize) -> Self {
        let mut corners = [Vec2::ZERO; 12];
        let left = -0.5 * size.x + inset;
        let bottom = inset;
        let n = segments + 1;
        let tangent = r * (1. - std::f32::consts::FRAC_1_SQRT_2);
        for i in 0..n {
            let (dx, dy) = if i == 0 {
                (0., r)
            } else if i == segments {
                (r, 0.)
            } else {
                (tangent, tangent)
            };
            let p = Vec2::new(left + dx, bottom + dy);
            corners[i] = p;
            corners[2 * n - 1 - i] = Vec2::new(-p.x, p.y);
        }
        for i in 0..2 * n {
            let p = corners[i];
            corners[2 * n + i] = Vec2::new(-p.x, size.y - p.y);
        }
        Self {
            corners,
            len: 4 * n,
        }
    }

    fn points(&self) -> &[Vec2] {
        &self.corners[..self.len]
    }
}

pub(super) fn build(
    b: &OutletBank,
    a: &mut Assembly,
    o: &IndoorObject,
    modules: &[Rect],
    plate: f32,
) {
    let s = b.case_size;
    let label = o.kind.class_name();
    let margin = (s.y - b.module_size.y) * 0.5 - b.edge_m;
    let screw_r = (s.y * 0.019).min(margin * 0.31);
    let space = if b.screws {
        margin * 0.5 - 1.18 * screw_r
    } else {
        margin
    };
    // Keep the shoulder, including the tightest corner of the casting,
    // clear of the plate's real cutouts. Front and rear share tangent lines.
    let style = seed_unit(o.seed ^ u64::from_le_bytes(*b"JackEdge"));
    let segments = if style < 0.17 {
        0
    } else if style < 0.44 {
        1
    } else {
        2
    };
    let radius = if segments == 0 {
        0.
    } else {
        let stock = seed_unit(o.seed ^ u64::from_le_bytes(*b"JackArch")) as f32;
        (0.001 + stock * 0.012).min(space * 0.80).min(s.x * 0.16)
    };
    let rear = -0.35 * s.z;
    let bevel = if segments == 0 { 0. } else { b.edge_m };
    let outside = Outline::new(s, 0., radius + bevel, segments);
    let face = Outline::new(s, b.edge_m, radius, segments);
    let p = outside.points();
    let q = face.points();
    let shoulder = plate - b.edge_m;
    super::reserve(b, a, label, p.len());
    let g = a.part(b.finish, label);
    sheet::cap(g, p, rear, false);
    for (i, &v) in p.iter().enumerate() {
        let j = (i + 1) % p.len();
        let normal = (v - p[j]).perp().extend(0.);
        g.metric_quad(
            [
                v.extend(rear),
                p[j].extend(rear),
                p[j].extend(shoulder),
                v.extend(shoulder),
            ],
            normal,
        );
        g.metric_quad(
            [
                v.extend(shoulder),
                p[j].extend(shoulder),
                q[j].extend(plate),
                q[i].extend(plate),
            ],
            normal,
        );
    }
    let mid = q.len() / 2;
    let frame = Rect {
        lo: q[0],
        hi: q[mid],
    };
    if segments > 0 {
        sheet::cap(g, &q[..mid], plate, true);
        sheet::cap(g, &q[mid..], plate, true);
    }
    if !b.screws {
        sheet::panel(g, frame, plate, &[modules]);
        return;
    }
    let y = b.edge_m + margin * 0.5;
    let centers = [Vec2::Y * y, Vec2::Y * (s.y - y)];
    let patches = centers.map(|c| Rect::new(c, Vec2::splat(2.36 * screw_r)));
    sheet::panel(g, frame, plate, &[&patches[..1], modules, &patches[1..]]);
    // Let each head replace the underlying face. One cap per head, with
    // a shared rim and smooth normals across the shallow dome.
    let dirs = directions(8);
    for (center, patch) in centers.into_iter().zip(patches) {
        let rim: [Vec2; 8] = std::array::from_fn(|i| center + dirs[i] * screw_r);
        sheet::collar(a.part(b.finish, label), patch, rim, plate, false);
        let head = a.part(Surface::Metal, label);
        let base = head.positions.len() as u32;
        head.positions
            .push(center.extend(plate + 0.00055).to_array());
        head.normals.push(Vec3::Z.to_array());
        head.uvs.push(center.to_array());
        for (i, p) in rim.into_iter().enumerate() {
            head.positions.push(p.extend(plate).to_array());
            head.normals
                .push((p - center).extend(screw_r).normalize().to_array());
            head.uvs.push(p.to_array());
            let j = i as u32;
            head.indices
                .extend([base, base + 1 + j, base + 1 + (j + 1) % 8]);
        }
    }
}
