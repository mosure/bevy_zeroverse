//! Periodic, overlapping fibre turns for the albedo, normal and roughness of
//! short curls. Bundles share a local direction while individual tips separate.
use super::SIZE;
use bevy::prelude::*;
use rand::Rng;
use std::f32::consts::TAU;

pub(super) fn heights(seed: u64) -> Vec<f32> {
    let mut rng =
        crate::scene::procedural_indoor::layout::stream(seed, u64::from_le_bytes(*b"FibrTurn"));
    let mut out = vec![0.; SIZE * SIZE];
    let cells = 6;
    let pitch = SIZE as f32 / cells as f32;
    for y in 0..cells {
        for x in 0..cells {
            let centre =
                (Vec2::new(x as f32, y as f32) + Vec2::new(rng.random(), rng.random())) * pitch;
            let axis = Vec2::from_angle(rng.random_range(0.0..TAU));
            let aspect = rng.random_range(0.48..0.94);
            let start = rng.random_range(0.0..TAU);
            let span = rng.random_range(1.4..3.8);
            let radius = rng.random_range(0.22..0.49) * pitch;
            let fibres = rng.random_range(4..=8);
            let winding = if rng.random() { 1. } else { -1. };
            for j in 0..fibres {
                let r = radius * (0.48 + 0.50 * j as f32 / (fibres - 1) as f32);
                let angle = start + rng.random_range(-0.72..0.72);
                let length = span * rng.random_range(0.63..1.26);
                let width = rng.random_range(0.75..1.46);
                let strength = rng.random_range(0.6..1.0);
                let drift = rng.random_range(-0.27..0.38);
                let steps = (r * length * 1.45).ceil() as u32;
                for i in 0..=steps {
                    let t = i as f32 / steps as f32;
                    let (s, c) = (angle + winding * length * t).sin_cos();
                    let p = centre + axis.rotate(Vec2::new(c, aspect * s)) * r * (1. + drift * t);
                    let feather = (t * 6.).min((1. - t) * 6.).min(1.);
                    stamp(&mut out, p, width, strength * feather);
                }
            }
        }
    }
    out
}

fn stamp(out: &mut [f32], p: Vec2, width: f32, strength: f32) {
    let (lo, hi) = (
        (p - width).ceil().as_ivec2(),
        (p + width).floor().as_ivec2(),
    );
    for y in lo.y..=hi.y {
        for x in lo.x..=hi.x {
            let d = Vec2::new(x as f32, y as f32) - p;
            let w = (1. - d.length_squared() / (width * width)).max(0.);
            let i = (x.rem_euclid(SIZE as i32) + SIZE as i32 * y.rem_euclid(SIZE as i32)) as usize;
            out[i] = out[i].max(strength * w * w);
        }
    }
}
