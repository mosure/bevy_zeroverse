//! Visit texel centres in a narrow band around a fitted grooming cut.
//! Parameters and radii live in the destination chart, before mip filtering.
use bevy::prelude::Vec2;

#[inline]
pub(super) fn visit<const SIDE: usize>(
    segment: [Vec2; 2],
    width: f32,
    mut sample: impl FnMut(usize, f32, f32),
) {
    let [a, b] = segment.map(|point| point * SIDE as f32 - 0.5);
    let v = b - a;
    let inv = v.length_squared().max(1e-12).recip();
    let lo = (a.min(b) - width).ceil().max(Vec2::ZERO).as_uvec2();
    let hi = (a.max(b) + width)
        .floor()
        .min(Vec2::splat((SIDE - 1) as f32))
        .as_uvec2();
    for y in lo.y..=hi.y {
        for x in lo.x..=hi.x {
            let p = Vec2::new(x as f32, y as f32) - a;
            let t = (p.dot(v) * inv).clamp(0., 1.);
            let r = (p - v * t).length();
            if r < width {
                sample(y as usize * SIDE + x as usize, t, r);
            }
        }
    }
}
