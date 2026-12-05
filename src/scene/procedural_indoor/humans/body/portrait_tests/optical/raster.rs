use super::*;
use crate::{sample::View, scene::procedural_indoor::geometry::Geometry};

/// Independent pinhole z-buffer at the centres of a regular subset of capture pixels.
pub(super) fn surface_depth(
    g: &Geometry,
    actor: &IndoorHuman,
    view: &View,
    stride: usize,
) -> Vec<f32> {
    indexed_depth(g, &g.indices, actor, view, stride)
}

pub(super) fn indexed_depth(
    g: &Geometry,
    indices: &[u32],
    actor: &IndoorHuman,
    view: &View,
    stride: usize,
) -> Vec<f32> {
    let k = view.calibration.as_ref().unwrap();
    let [w, h] = k.image_size.map(|n| n as usize / stride);
    let mut depth = vec![f32::INFINITY; w * h];
    let to_view =
        Mat4::from_cols_array_2d(&view.world_from_view).inverse() * actor.transform().to_matrix();
    let vertices: Vec<_> = g
        .positions
        .iter()
        .map(|v| {
            let p = to_view.transform_point3(Vec3::from_array(*v));
            k.project(p.to_array()).map(|px| {
                (
                    (Vec2::from_array(px) - ((stride / 2) as f32 + 0.5)) / stride as f32,
                    -p.z.recip(),
                )
            })
        })
        .collect();
    for f in indices.as_chunks::<3>().0 {
        let [Some((a, za)), Some((b, zb)), Some((c, zc))] = f.map(|i| vertices[i as usize]) else {
            continue;
        };
        let ab = b - a;
        let ac = c - a;
        let area = ab.perp_dot(ac);
        if area.abs() < 1e-7 {
            continue;
        }
        let lo = a.min(b.min(c)).ceil().max(Vec2::ZERO).as_ivec2();
        let hi = a
            .max(b.max(c))
            .floor()
            .min(Vec2::new(w as f32 - 1., h as f32 - 1.))
            .as_ivec2();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let at = Vec2::new(x as f32, y as f32) - a;
                let u = at.perp_dot(ac) / area;
                let v = ab.perp_dot(at) / area;
                if u >= 0. && v >= 0. && u + v <= 1. {
                    let z = (za + u * (zb - za) + v * (zc - za)).recip();
                    let cell = &mut depth[y as usize * w + x as usize];
                    *cell = cell.min(z);
                }
            }
        }
    }
    depth
}
