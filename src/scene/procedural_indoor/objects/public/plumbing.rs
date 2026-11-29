//! Shared wall installation and continuous hollow shells for plumbed fixtures.
use super::*;

/// Height in metres from the finished floor to the base of a wall-mounted plumbing fixture.
pub fn mount_height(o: &IndoorObject) -> Option<f32> {
    match o.kind {
        ObjectKind::DrinkingFountain => Some(fountain::mount_height_m(o.seed)),
        ObjectKind::HandwashBasin => Some(washbasin::mount_height_m(o.seed)),
        _ => None,
    }
}

pub(super) enum SheetUv<'a> {
    /// Arc length along the rim and over the formed section, both in metres.
    Developed(&'a [f32; 33]),
    /// Straight grain applied to the flat stock before pressing.
    BrushedBlank(f32),
}

/// Each cross-section runs in the same angular order from the waste, over the
/// outside and the lip, and back down the inside. Flat lands keep a planar
/// chart. Formed ceramic follows the developed surface; brushed steel retains the mill direction.
pub(super) fn shell(
    g: &mut Geometry,
    sections: &[[Vec3; 32]],
    chart: SheetUv,
    smooth_rings: &[usize],
) {
    let strips = sections.len().saturating_sub(1);
    g.positions.reserve(strips * 66);
    g.normals.reserve(strips * 66);
    g.uvs.reserve(strips * 66);
    g.indices.reserve(strips * 32 * 6);
    let mut v = [0.; 32];
    for (band, pair) in sections.windows(2).enumerate() {
        let adjacent = [
            (band > 0 && smooth_rings.contains(&band)).then(|| &sections[band - 1]),
            (band + 2 < sections.len() && smooth_rings.contains(&(band + 1)))
                .then(|| &sections[band + 2]),
        ];
        let next_v: [f32; 32] = match chart {
            SheetUv::Developed(_) => {
                std::array::from_fn(|i| v[i] + pair[1][i].distance(pair[0][i]))
            }
            SheetUv::BrushedBlank(_) => v,
        };
        let flat = pair[1][0].y == pair[0][0].y;
        // The cut wall of the drain has no area in the flat stock chart.
        // Unwrap its actual perimeter and height independently of the pressed sheet.
        let bore =
            !flat && pair[0][0].xz() == pair[1][0].xz() && pair[0][8].xz() == pair[1][8].xz();
        let base = g.positions.len() as u32;
        let mut cut_u = [0.; 33];
        if bore && matches!(chart, SheetUv::BrushedBlank(_)) {
            for i in 0..32 {
                cut_u[i + 1] = cut_u[i] + pair[0][i].distance(pair[0][(i + 1) % 32]);
            }
        }
        for (row, ring) in pair.iter().enumerate() {
            let positions = ring.map(|p| p.to_array());
            g.positions.extend_from_slice(&positions);
            g.positions.push(positions[0]);
            let normals: [[f32; 3]; 32] = std::array::from_fn(|k| {
                let tangent = ring[(k + 1) % 32] - ring[(k + 31) % 32];
                let step = pair[1][k] - pair[0][k];
                let n = step.cross(tangent).normalize();
                if let Some(neighbor) = adjacent[row] {
                    let next = if row == 0 {
                        ring[k] - neighbor[k]
                    } else {
                        neighbor[k] - ring[k]
                    };
                    (n + next.cross(tangent).normalize()).normalize().to_array()
                } else {
                    n.to_array()
                }
            });
            g.normals.extend_from_slice(&normals);
            g.normals.push(normals[0]);
            let uv: [[f32; 2]; 33] = match chart {
                SheetUv::BrushedBlank(scale) if bore => {
                    std::array::from_fn(|i| [cut_u[i] * scale, ring[i % 32].y * scale])
                }
                SheetUv::BrushedBlank(scale) => {
                    std::array::from_fn(|i| (ring[i % 32].xz() * scale).to_array())
                }
                SheetUv::Developed(_) if flat => {
                    std::array::from_fn(|i| ring[i % 32].xz().to_array())
                }
                SheetUv::Developed(perimeter) => {
                    let heights = if row == 0 { &v } else { &next_v };
                    std::array::from_fn(|i| [perimeter[i], heights[i % 32]])
                }
            };
            g.uvs.extend_from_slice(&uv);
        }
        for i in 0..32 {
            let lo = base + i;
            let hi = lo + 33;
            g.indices.extend([lo, hi, hi + 1, lo, hi + 1, lo + 1]);
        }
        v = next_v;
    }
}
