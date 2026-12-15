//! Fine folds in the existing face chart. Work in millimetres relative to
//! the fitted eyes, with 64 mm between them. A shallow trough has a narrow
//! pigment transition and broader shoulders that catch light as a head turns.
//! Neither the color nor the slope field contains a light direction.
use super::{face_uv, stream, FACE_CHART_SIZE as SIDE};
use crate::scene::procedural_indoor::{geometry::Geometry, humans::IndoorHuman};
use bevy::prelude::*;
use rand::Rng;

const ROWS: usize = SIDE * 3 / 4;
const RADIUS: f32 = 72.;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Fold {
    a: Vec2,
    b: Vec2,
    bow: f32,
    width: f32,
    weight: f32,
    skew: f32,
}

pub(crate) struct Lines {
    folds: Vec<Fold>,
}

impl Lines {
    pub(crate) fn for_wearer(h: &IndoorHuman) -> Option<Self> {
        h.portrait()?;
        // Without a fitted pigment chart the skin still carries the
        // source atlas, including the arms and neck in the unit square.
        h.face_pigment()?;
        let form = h.appearance.as_ref()?.body_program.as_ref()?;
        Self::sample(h.seed, form.age)
    }

    fn sample(seed: u64, age: f64) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"FineFold"));
        // Anny's adult interpolation coordinate is a weak prior. It is
        // neither a chronological age nor a label for silver hair.
        let maturity = ((age as f32 - 0.67) / 0.33).clamp(0., 1.);
        let wear = (0.80 * maturity + r.random_range(-0.25..0.44)).clamp(0., 1.);
        if wear < 0.11 {
            return None;
        }
        let mut folds = Vec::with_capacity(12);
        let amount = (0.20 + wear * 0.80) * r.random_range(0.76..1.18);
        let mut add = |a, b, bow, width, weight, r: &mut rand_chacha::ChaCha8Rng| {
            folds.push(Fold {
                a,
                b,
                bow,
                width,
                weight: amount * weight * r.random_range(0.73..1.16),
                skew: r.random_range(-1.5..1.5),
            })
        };
        if r.random::<f32>() < 0.10 + wear * 0.67 {
            // Vary the run and end heights of the interrupted forehead arcs.
            let mut y = r.random_range(34.0..43.0);
            let offset = r.random_range(-11.0..11.0);
            let bow = r.random_range(-3.8..3.0);
            for _ in 0..r.random_range(1..=3) {
                let a = Vec2::new(offset - r.random_range(14.0..39.), y);
                let b = Vec2::new(
                    offset + r.random_range(12.0..40.),
                    y + r.random_range(-3.0..3.),
                );
                add(
                    a,
                    b,
                    bow + r.random_range(-1.0..1.),
                    r.random_range(1.6..2.8),
                    0.83,
                    &mut r,
                );
                y += r.random_range(6.2..10.);
            }
        }
        let smile = r.random::<f32>() < 0.27 + 0.66 * wear;
        let angle = r.random_range(0.22..0.57);
        let fan = r.random::<f32>() < 0.13 + 0.78 * wear;
        let trough = r.random::<f32>() < 0.35 + 0.42 * wear;
        for side in [-1., 1.] {
            if smile {
                // Sweep out from beside the nose, passing outside the
                // lip corners. The two sides share a direction, not a mask.
                let x = r.random_range(14.0..19.);
                let y = -r.random_range(27.0..37.);
                let span = r.random_range(26.0..46.);
                add(
                    Vec2::new(side * x, y),
                    Vec2::new(side * (x + 9. + span * angle), y - span),
                    side * r.random_range(2.0..5.2),
                    r.random_range(2.8..4.7),
                    1.0,
                    &mut r,
                );
            }
            if trough && r.random_bool(0.91) {
                add(
                    Vec2::new(side * r.random_range(14.0..22.), -r.random_range(7.0..13.)),
                    Vec2::new(side * r.random_range(37.0..49.), -r.random_range(11.0..16.)),
                    -side * r.random_range(2.6..5.6),
                    r.random_range(2.0..4.6),
                    0.73,
                    &mut r,
                );
            }
            if fan {
                let bias = r.random_range(-0.48..0.09);
                let count = r.random_range(1..=3);
                for i in 0..count {
                    let slope = bias + (i as f32 - 0.5 * (count - 1) as f32) * 0.37;
                    let x = r.random_range(45.0..54.);
                    let y = r.random_range(-2.5..1.8) + 6. * slope;
                    let run = r.random_range(13.0..30.);
                    add(
                        Vec2::new(side * x, y),
                        Vec2::new(side * (x + run), y + slope * run),
                        r.random_range(-2.3..1.5),
                        r.random_range(1.3..2.6),
                        0.82,
                        &mut r,
                    );
                }
            }
        }
        (!folds.is_empty()).then_some(Self { folds })
    }

    /// Rasterize compact strokes in their own bounds. Soften fine pigment
    /// to a pixel footprint and filter the slopes to the wider vertex pitch.
    fn raster(&self, mut tap: impl FnMut(usize, f32, Vec2)) {
        let pixel = |p: Vec2| face_uv(p.x / RADIUS, p.y * 0.001) * SIDE as f32;
        let step = Vec2::new(3.20 * RADIUS, -1000. / 3.45) / SIDE as f32;
        let origin = pixel(Vec2::ZERO) - Vec2::splat(0.5);
        for &Fold {
            a,
            b,
            bow,
            width,
            weight,
            skew,
        } in &self.folds
        {
            let axis = b - a;
            let inv_span = axis.length_recip();
            let tangent = axis * inv_span;
            let normal = tangent.perp();
            let relief = width.max(3.7);
            let extend = Vec2::splat(bow.abs() + skew.abs() + relief + 1.);
            let lo = pixel(a.min(b) - extend);
            let hi = pixel(a.max(b) + extend);
            let bounds = Vec2::new((SIDE - 2) as f32, (ROWS - 1) as f32);
            let start = lo.min(hi).floor().max(Vec2::ONE).as_uvec2();
            let end = lo.max(hi).ceil().min(bounds).as_uvec2();
            for y in start.y..end.y {
                for x in start.x..end.x {
                    let point = (Vec2::new(x as f32, y as f32) - origin) * step - a;
                    let t = point.dot(tangent) * inv_span;
                    if !(0.0..1.0).contains(&t) {
                        continue;
                    }
                    let arch = 4. * t * (1. - t);
                    let bend = bow + (2. * t - 1.) * skew;
                    let across = point.dot(normal) - arch * bend;
                    let d = across / relief;
                    if d.abs() >= 1. {
                        continue;
                    }
                    let amount = weight * arch * arch;
                    let u = across / (width * width + 1.5).sqrt();
                    let color = (1. - u * u).max(0.).powi(2) * amount;
                    let gradient =
                        normal - tangent * ((4. - 8. * t) * bend + 2. * skew * arch) * inv_span;
                    let tilt = gradient * (amount * 0.28 * d * (1. - d * d));
                    tap(y as usize * SIDE + x as usize, color, tilt);
                }
            }
        }
    }

    pub(crate) fn tint(&self, pixels: &mut [[u8; 4]]) {
        debug_assert_eq!(pixels.len(), SIDE * SIDE);
        self.raster(|i, color, _| {
            let weight = color.min(1.);
            for (c, k) in pixels[i].iter_mut().zip([0.101, 0.127, 0.139]) {
                *c = (f32::from(*c) * (1. - weight * k)).round() as u8;
            }
        });
    }

    pub(crate) fn shade(&self, skin: &mut Geometry, head: Quat) {
        let mut grid = vec![Vec2::ZERO; SIDE * ROWS];
        self.raster(|i, _, slope| grid[i] += slope);
        for (n, &[u, v]) in skin.normals.iter_mut().zip(&skin.uvs) {
            // The body and the pigment-only strips live outside this area.
            if !(0.10..0.90).contains(&u) || !(0.07..0.68).contains(&v) {
                continue;
            }
            let pixel = Vec2::new(u, v) * SIDE as f32 - Vec2::splat(0.5);
            let cell = pixel.as_uvec2();
            let i = cell.y as usize * SIDE + cell.x as usize;
            let t = pixel.fract();
            let line = |i: usize| grid[i].lerp(grid[i + 1], t.x);
            let d = line(i).lerp(line(i + SIDE), t.y).clamp_length_max(0.115);
            if d.length_squared() < 1e-9 {
                continue;
            }
            let (sin, cos) = ((u - 0.5) * 3.2).sin_cos();
            let normal = Vec3::from_array(*n);
            let radial = head * Vec3::new(sin, 0., -cos);
            // Leave the silhouette, folded interior faces, ears and hard
            // corners alone. This is a shallow change of surface normal.
            let w = ((normal.dot(radial) - 0.35) / 0.45).clamp(0., 1.);
            if w == 0. {
                continue;
            }
            let tilt = head * Vec3::new(cos * d.x, d.y, sin * d.x);
            *n = (normal - tilt * w).normalize_or(normal).to_array();
        }
    }
}

#[cfg(test)]
impl Lines {
    pub(crate) fn exemplar(h: &IndoorHuman) -> bool {
        let Some(a) = &h.appearance else {
            return false;
        };
        let Some(body) = a.body_program.as_ref() else {
            return false;
        };
        if h.glasses || body.age < 0.83 {
            return false;
        }
        Self::sample(h.seed, body.age).is_some_and(|s| {
            s.folds.len() >= 5
                && s.folds.iter().any(|f| f.a.y > 25.)
                && s.folds.iter().any(|f| f.a.y < -22.)
        })
    }
}
