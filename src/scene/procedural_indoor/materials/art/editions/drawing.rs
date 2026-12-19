//! Shared 256-unit drawing coordinates. Rasterize the original paths at
//! twice the resolution on plaster. Expanding a finished print instead
//! makes diagonal edges and organic silhouettes conspicuously blocky.
use super::super::super::raster::{Canvas, Raster};
use super::{Ink, Vec2, N};
pub(super) enum Drawing<'a> {
    Print(&'a mut Canvas),
    Wall(&'a mut Raster<512>),
}

fn twice(p: [f32; 2]) -> [f32; 2] {
    p.map(|v| v * 2.)
}

impl Drawing<'_> {
    pub(super) fn polygon<const K: usize>(&mut self, points: [Vec2; K], ink: Ink) {
        match self {
            Self::Print(c) => c.polygon(&points.map(|v| v.to_array()), ink),
            Self::Wall(c) => c.polygon(&points.map(|v| (v * 2.).to_array()), ink),
        }
    }
    pub(super) fn ellipse(&mut self, center: [f32; 2], radii: [f32; 2], ink: Ink) {
        self.ellipse_clipped(center, radii, ink, [0, 0, N, N]);
    }
    pub(super) fn ellipse_clipped(
        &mut self,
        center: [f32; 2],
        radii: [f32; 2],
        ink: Ink,
        bounds: [i32; 4],
    ) {
        match self {
            Self::Print(c) => c.ellipse_clipped(center, radii, ink, bounds),
            Self::Wall(c) => {
                c.ellipse_clipped(twice(center), twice(radii), ink, bounds.map(|v| 2 * v))
            }
        }
    }
    pub(super) fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, ink: Ink) {
        match self {
            Self::Print(c) => c.rect(x, y, w, h, ink),
            Self::Wall(c) => c.rect(2 * x, 2 * y, 2 * w, 2 * h, ink),
        }
    }
    pub(super) fn ink_stroke(&mut self, a: [f32; 2], b: [f32; 2], width: i32, ink: Ink) {
        match self {
            Self::Print(c) => c.ink_stroke(a, b, width, ink),
            Self::Wall(c) => c.ink_stroke(twice(a), twice(b), 2 * width, ink),
        }
    }
    // Read back the matching point when reflecting the shoreline.
    pub(super) fn color_at(&self, x: i32, y: i32) -> Ink {
        let (data, k) = match self {
            Self::Print(c) => (&c.0, (y * N + x) * 4),
            Self::Wall(c) => (&c.0, (2 * y * 512 + 2 * x) * 4),
        };
        data[k as usize..][..3].try_into().unwrap()
    }
}
