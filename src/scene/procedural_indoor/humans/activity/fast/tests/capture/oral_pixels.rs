//! Confirm that an actual RGB/depth exposure resolves the fitted tooth surface.
//! A bright lip or a second layer behind the lips must not count as enamel.
use crate::{
    render::semantic::SemanticLabel,
    sample::View,
    scene::procedural_indoor::humans::{
        activity::Frame, oral::Tissue, HumanAssembly, HumanSurface,
    },
};
use bevy::prelude::*;

pub(super) fn visible_enamel(
    body: &HumanAssembly,
    frame: &Frame,
    view_from_actor: Mat4,
    view: &View,
) -> (usize, Vec3) {
    let g = &body.parts[&HumanSurface::Lip];
    let skin = body.activity_skin.as_ref().unwrap();
    let matrices: Vec<_> = skin
        .palette
        .iter()
        .map(|b| view_from_actor * b.matrix(frame))
        .collect();
    let cal = view.calibration.as_ref().unwrap();
    let [w, h] = cal.image_size;
    let depths: &[[f32; 4]] = bytemuck::cast_slice(&view.depth);
    let sem: &[[f32; 4]] = bytemuck::cast_slice(&view.semantic);
    let rgb: &[[f32; 4]] = bytemuck::cast_slice(&view.color);
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let mut hit = std::collections::BTreeSet::new();
    for t in g.indices.as_chunks::<3>().0 {
        if !matches!(
            Tissue::chart(Vec2::from(g.uvs[t[0] as usize])),
            Some((Tissue::Enamel, _))
        ) {
            continue;
        }
        let proj = t.map(|i| {
            let i = i as usize;
            let q = matrices[usize::from(skin.parts[&HumanSurface::Lip][i])]
                .transform_point3(Vec3::from(g.positions[i]));
            cal.project(q.to_array())
                .map(|[x, y]| Vec3::new(x, y, 1. / (-q.z)))
        });
        let [Some(a), Some(b), Some(c)] = proj else {
            continue;
        };
        let ab = b - a;
        let ac = c - a;
        let det = ab.truncate().perp_dot(ac.truncate());
        if det.abs() < 0.005 {
            continue;
        }
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        for y in lo.y.floor().max(0.) as u32..=hi.y.ceil().min(h as f32 - 1.) as u32 {
            for x in lo.x.floor().max(0.) as u32..=hi.x.ceil().min(w as f32 - 1.) as u32 {
                // The exported top-left pixel centre is (0.5, 0.5).
                let q = Vec2::new(x as f32 + 0.5 - a.x, y as f32 + 0.5 - a.y);
                let u = q.perp_dot(ac.truncate()) / det;
                let v = ab.truncate().perp_dot(q) / det;
                if u.min(v) < 0. || u + v > 1. {
                    continue;
                }
                let z = 1. / (a.z + u * ab.z + v * ac.z);
                let idx = (y * w + x) as usize;
                if sem[idx] == person && (depths[idx][0] - z).abs() < 0.00035 {
                    hit.insert(idx);
                }
            }
        }
    }
    let mean = hit
        .iter()
        .map(|&i| Vec3::new(rgb[i][0], rgb[i][1], rgb[i][2]))
        .sum::<Vec3>()
        / hit.len().max(1) as f32;
    (hit.len(), mean)
}
