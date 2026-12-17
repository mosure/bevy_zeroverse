//! Transfer the wearer's cheek pigment across the real cut. The beard and
//! face have different projections. Mapping the actual clipped edges keeps
//! the blush and lighting-independent colour variation on both sides.
use super::{smooth, SIZE};
use crate::scene::procedural_indoor::humans::{complexion::FACE_CHART_SIZE, grooming::CutEdge};
use bevy::prelude::*;

fn sample(skin: &[[u8; 4]], uv: Vec2) -> Vec3 {
    let side = FACE_CHART_SIZE;
    let p = (uv * side as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat((side - 1) as f32));
    let lo = p.as_uvec2();
    let i = (lo.y as usize).min(side - 2) * side + (lo.x as usize).min(side - 2);
    let d = p - Vec2::new((i % side) as f32, (i / side) as f32);
    let colour = |i: usize| {
        let [r, g, b, _] = skin[i];
        Vec3::new(r as f32, g as f32, b as f32)
    };
    let row = |j| colour(j).lerp(colour(j + 1), d.x);
    row(i).lerp(row(i + side), d.y)
}

/// Preserve the original opaque pigment and whisker detail in the interior.
/// The nearest shared edge supplies the bare skin at each boundary texel,
/// including where the anatomical jaw truncates a much larger pigment patch.
pub(super) fn feather(pixels: &mut [u8], skin: &Image, line: &[CutEdge], short: bool) {
    let base = skin.data.as_deref().unwrap().as_chunks::<4>().0;
    let width = if short { 3.8 } else { 2.3 };
    let mut edge = vec![[0u8; 4]; (SIZE * SIZE) as usize];
    for guide in line {
        let [a, b] = guide.skin.map(|uv| sample(base, uv));
        super::super::contour::visit::<{ SIZE as usize }>(guide.stubble, width, |i, t, d| {
            let w = (255. * smooth((width - d) / (width - 0.60))).round() as u8;
            if w > edge[i][3] {
                let [r, g, b] = a.lerp(b, t).round().to_array().map(|c| c as u8);
                edge[i] = [r, g, b, w];
            }
        });
    }
    for (dst, p) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(edge) {
        if p[3] != 0 {
            let w = u32::from(p[3]);
            for j in 0..3 {
                dst[j] = ((u32::from(dst[j]) * (255 - w) + u32::from(p[j]) * w + 127) / 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests;
