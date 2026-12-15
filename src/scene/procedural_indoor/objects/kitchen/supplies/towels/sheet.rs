use super::*;

/// The rows trace a single cut from one free edge to the other. Both skins
/// carry the same unfolded metre coordinates, including around creases.
pub(super) fn cut<const W: usize>(g: &mut Geometry, rows: &[[Vec3; W]], thickness: f32) {
    let count = rows.len();
    let base = g.positions.len() as u32;
    let vertices = 2 * count * W + 8 * (count + W - 2);
    let mut traveled = [0.; W];
    g.positions.reserve(vertices);
    g.normals.reserve(vertices);
    g.uvs.reserve(vertices);
    g.indices
        .reserve((count - 1) * (W - 1) * 12 + (count + W - 2) * 12);
    for (k, row) in rows.iter().enumerate() {
        let prev = &rows[k.saturating_sub(1)];
        let next = &rows[(k + 1).min(count - 1)];
        for j in 0..W {
            // Give both segments equal weight so the normal at a small crease
            // stays independent of the span of the adjoining panel.
            let incoming = row[j] - prev[j];
            let outgoing = next[j] - row[j];
            let width = row[(j + 1).min(W - 1)] - row[j.saturating_sub(1)];
            let normal = (incoming.normalize_or_zero() + outgoing.normalize_or_zero())
                .cross(width)
                .normalize();
            let offset = normal * (0.5 * thickness);
            traveled[j] += incoming.length();
            g.positions
                .extend([(row[j] + offset).to_array(), (row[j] - offset).to_array()]);
            g.normals.extend([normal.to_array(), (-normal).to_array()]);
            g.uvs.extend([[row[j].x, traveled[j]]; 2]);
            if k + 1 < count && j + 1 < W {
                let a = base + 2 * (k * W + j) as u32;
                let b = a + 2 * W as u32;
                g.indices.extend([
                    a,
                    b,
                    b + 2,
                    a,
                    b + 2,
                    a + 2,
                    a + 1,
                    b + 3,
                    b + 1,
                    a + 1,
                    a + 3,
                    b + 3,
                ]);
            }
        }
    }
    let mut hem = |i: usize, j: usize| {
        let point = |k: usize| Vec3::from_array(g.positions[base as usize + k]);
        let p = [
            point(2 * i),
            point(2 * i + 1),
            point(2 * j + 1),
            point(2 * j),
        ];
        let normal = (p[1] - p[0]).cross(p[3] - p[0]).normalize();
        // Continue the weave from the actual skin along the cut edge. Restarting
        // the pattern at each segment produces isolated patches on the hems.
        let uv = |k: usize| Vec2::from_array(g.uvs[base as usize + 2 * k]);
        let (u, v) = (uv(i), uv(j));
        let across = (v - u).perp().normalize_or_zero() * thickness;
        g.vertex_quad(
            p,
            [normal; 4],
            [u, u + across, v + across, v].map(|uv| uv.to_array()),
        );
    };
    for k in 0..count - 1 {
        hem(k * W, (k + 1) * W);
        hem((k + 2) * W - 1, (k + 1) * W - 1);
    }
    for j in 0..W - 1 {
        hem(j + 1, j);
        hem((count - 1) * W + j, (count - 1) * W + j + 1);
    }
}

/// Compress a soft item to its finished height and put its lowest skin on the support.
pub(super) fn rest(g: &mut Geometry, start: usize, height: f32) {
    let (lo, hi) = g.positions[start..]
        .iter()
        .map(|p| p[1])
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), y| {
            (a.min(y), b.max(y))
        });
    let scale = height / (hi - lo);
    for (p, n) in g.positions[start..].iter_mut().zip(&mut g.normals[start..]) {
        p[1] = (p[1] - lo) * scale;
        *n = Vec3::new(n[0], n[1] / scale, n[2]).normalize().to_array();
    }
}
