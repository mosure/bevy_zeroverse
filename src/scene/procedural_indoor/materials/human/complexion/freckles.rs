//! Area-filtered pigmentation in the existing front-of-head chart. Integrate
//! small marks before quantizing them. Repeated marks on one texel approach
//! the local melanin contrast instead of multiplying the skin towards black.
use super::{face_uv, rgb, stream, FacePigment, SIZE};
use bevy::prelude::*;
use rand::Rng;

const START: usize = SIZE / 3 * SIZE;

pub(super) fn paint(pixels: &mut [[u8; 4]], coverage: &mut [f32], seed: u64, tone: FacePigment) {
    if tone.freckles <= 0. {
        return;
    }
    let mut r = stream(seed, u64::from_le_bytes(*b"Freckle2"));
    // Bridge and cheek concentrations vary independently. Keep the clouds
    // related between the two cheeks without reflecting individual marks.
    let bridge = r.random_range(0.04..0.61);
    let centre = r.random_range(0.34..0.86);
    let spread = r.random_range(0.22..0.54);
    let depth = r.random_range(0.012..0.031);
    let side_bias = r.random_range(0.34..0.66);
    let offset = r.random_range(-0.005..0.005);
    let tilt = r.random_range(-0.024..0.009);
    let scale = r.random_range(0.72..1.16);
    let contrast = r.random_range(0.115..0.21);
    let count = (tone.freckles * r.random_range(96.0..184.0)).round() as usize;
    for _ in 0..count {
        let side = if r.random_bool(side_bias) { 1. } else { -1. };
        let u = r.random::<f32>() - r.random::<f32>();
        let v = r.random::<f32>() - r.random::<f32>();
        let (azimuth, height) = if r.random_bool(bridge) {
            (0.36 * u, -0.020 + 0.014 * v)
        } else {
            let a = (centre + u * spread).abs();
            (
                side * a,
                tone.cheek_height_m + depth * v + side * offset + tilt * (a - centre),
            )
        };
        let at = face_uv(azimuth, height.clamp(-0.061, -0.009)) * SIZE as f32;
        // A texel spans roughly 2 mm here. Blend a compact footprint across
        // the four nearest centres, conserving area even at texel corners.
        let radius = (0.17 + 0.45 * r.random::<f32>().powi(2)) * scale;
        let area = (std::f32::consts::PI * radius * radius * r.random_range(0.60..1.0)).min(1.);
        let p = at - 0.5;
        let origin = p.floor();
        let f = p - origin;
        let i = origin.y as usize * SIZE + origin.x as usize - START;
        for (j, w) in [
            (i, (1. - f.x) * (1. - f.y)),
            (i + 1, f.x * (1. - f.y)),
            (i + SIZE, (1. - f.x) * f.y),
            (i + SIZE + 1, f.x * f.y),
        ] {
            let old = &mut coverage[j];
            *old += (1. - *old) * area * w;
        }
    }
    for (pixel, amount) in pixels[START..].iter_mut().zip(coverage) {
        if *amount > 0. {
            let color = Vec3::new(pixel[0] as f32, pixel[1] as f32, pixel[2] as f32) / 255.;
            *pixel = rgb(color * (Vec3::ONE - Vec3::new(0.76, 0.94, 1.) * (contrast * *amount)));
            *amount = 0.;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};

    #[test]
    fn even_dense_marks_preserve_skin_colour_and_leave_the_brow_scratch_clean() {
        let room = IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let mut pigment = room.humans[0].face_pigment().unwrap();
        let skin = [138, 89, 60, 255];
        let mut spread = [usize::MAX, 0];
        let mut bridge = [1_f32, 0.];
        let render = |seed, tone| {
            let mut coverage = vec![0.; SIZE * SIZE / 4];
            let mut pixels = vec![skin; SIZE * SIZE];
            paint(&mut pixels, &mut coverage, seed, tone);
            assert!(coverage.iter().all(|v| *v == 0.));
            pixels
        };
        pigment.freckles = 0.;
        assert!(render(0, pigment).into_iter().all(|c| c == skin));
        pigment.freckles = 1.;
        for seed in 0..64 {
            let pixels = render(seed, pigment);
            assert_eq!(pixels, render(seed, pigment));
            let mut count = 0;
            let mut nose = 0;
            for (i, p) in pixels.iter().enumerate().filter(|(_, p)| **p != skin) {
                let x = i % SIZE;
                let y = i / SIZE;
                assert!((3..SIZE - 3).contains(&x) && (46..73).contains(&y));
                assert_eq!(p[3], 255);
                for c in 0..3 {
                    assert!(p[c] <= skin[c] && f32::from(p[c]) >= 0.77 * f32::from(skin[c]));
                }
                count += 1;
                nose += usize::from(x.abs_diff(SIZE / 2) < 11);
            }
            let frac = nose as f32 / count as f32;
            bridge = [bridge[0].min(frac), bridge[1].max(frac)];
            spread = [spread[0].min(count), spread[1].max(count)];
        }
        assert!(spread[0] > 55 && spread[1] > spread[0] + 40, "{spread:?}");
        assert!(bridge[1] - bridge[0] > 0.25, "{bridge:?}");
    }
}
