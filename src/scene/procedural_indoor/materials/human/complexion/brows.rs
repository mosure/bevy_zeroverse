//! Filter the area of an individual brow hair into the existing pair of
//! opaque strips. The inner fan grows up, the opposing margins converge
//! into a ridge, and the fine tail follows the direction of the temple.
use super::{paired_brow_uv, stream, SIZE};
use bevy::prelude::*;
use rand::Rng;

// Splat subtexel coverage along a strand instead of repeatedly darkening a
// pixel with overlapping disks. Sample at about one step per major-axis texel.
// The bilinear footprint and taper keep even a short stroke continuous.
fn strand(coverage: &mut [f32], a: Vec2, b: Vec2, strength: f32) {
    let d = b - a;
    let count = d.abs().max_element().ceil().max(1.) as usize;
    let step = d / count as f32;
    let weight = strength * step.length();
    for i in 0..count {
        let s = i as f32 + 0.5;
        let p = a + step * s - 0.5;
        let [x, y] = p.as_uvec2().to_array();
        let f = p.fract();
        let index = y as usize * SIZE + x as usize;
        let mass = weight * (1. - 0.72 * (s / count as f32).powi(2));
        for (j, w) in [(index, mass * (1. - f.y)), (index + SIZE, mass * f.y)] {
            for (k, alpha) in [(j, w * (1. - f.x)), (j + 1, w * f.x)] {
                coverage[k] += (1. - coverage[k]) * alpha;
            }
        }
    }
}

pub(super) fn paint(coverage: &mut [f32], seed: u64, side: usize, density: f32, sweep: f32) {
    let mut rng = stream(seed, u64::from_le_bytes(*b"BrowFlow") + side as u64);
    let ridge = rng.random_range(0.4..0.62);
    let roots = rng.random_range(0.17..0.29) - 0.09 * sweep;
    let chart = |u: f32, v: f32| {
        (paired_brow_uv(side, u.clamp(0., 1.), v.clamp(0., 1.), true) - Vec2::Y * 0.75)
            * SIZE as f32
    };
    // The second row of upper roots grows down into the fan. Varying its
    // extent keeps the arch from looking like a uniformly filled stencil.
    let hairs = (126. + 218. * density).round() as usize;
    for _ in 0..hairs {
        let u = rng.random_range(0.008..0.973);
        let fan = ((u - 0.025) / roots).clamp(0., 1.);
        let from_top = rng.random::<f32>() < fan * (0.22 + 0.32 * u);
        let low = rng.random_range(0.04..0.43);
        let start = if from_top { 1. - low } else { low };
        let target = ridge + (1. - fan) * 0.27 + rng.random_range(-0.15..0.15);
        let tip = target + (target - start) * rng.random_range(0.2..0.95);
        let run =
            (0.009 + fan * (0.022 + 0.044 * sweep + 0.039 * u)) * rng.random_range(0.60..1.32);
        let strength = rng.random_range(0.34..0.67) * (1. - 0.28 * u);
        strand(coverage, chart(u, start), chart(u + run, tip), strength);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        humans::HumanSurface,
        layout::{IndoorLayout, IndoorManifest},
    };

    #[test]
    fn fibre_area_has_texture_and_neutral_gutters_on_both_sides() {
        for seed in 0..64 {
            for (sweep, density) in [(0., 0.), (0.5, 0.7), (1., 1.)] {
                let mut both = vec![0.; SIZE * SIZE / 4];
                let mut count = 0;
                for side in 0..2 {
                    let last = both.clone();
                    paint(&mut both, seed, side, density, sweep);
                    for (i, (&v, old)) in both.iter().zip(last).enumerate() {
                        assert!((0.0..=1.).contains(&v));
                        if v != old {
                            let y = (i / SIZE) as f32 + 0.5;
                            let top = (paired_brow_uv(side, 0., 0., true).y - 0.75) * SIZE as f32;
                            assert!((top - 1.0..top + 0.079 * SIZE as f32 + 1.).contains(&y));
                            assert!((4..SIZE - 3).contains(&(i % SIZE)));
                            count += 1;
                        }
                    }
                }
                assert!(count > 460);
            }
        }
    }

    #[test]
    fn fitted_brows_keep_pigment_but_break_up_solid_bands() {
        let mut count = 0;
        let mut full = [0; 2];
        let mut coverage = [0.; 2];
        for seed in 541..547 {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Coworking, 0.52, 0, 1.)
                    .unwrap();
            for person in room.humans.iter().take(6) {
                let base = person.material_color(HumanSurface::Skin).to_srgba().red * 0.985;
                let dye = person.material_color(HumanSurface::Brow).to_srgba().red;
                if (base - dye).abs() < 0.1 {
                    continue;
                }
                let mut control = person.clone();
                control
                    .appearance
                    .as_mut()
                    .unwrap()
                    .face
                    .portrait
                    .as_mut()
                    .unwrap()
                    .detail = None;
                for (i, p) in [&control, person].into_iter().enumerate() {
                    let map = super::super::chart(p, p.face_pigment().unwrap());
                    let data = map.data.unwrap();
                    for side in 0..2 {
                        for x in 0..64 {
                            for y in 0..6 {
                                let uv = paired_brow_uv(
                                    side,
                                    0.13 + 0.011 * x as f32,
                                    0.25 + 0.10 * y as f32,
                                    true,
                                );
                                let q = (uv * SIZE as f32).as_uvec2();
                                let red =
                                    data[4 * (q.y as usize * SIZE + q.x as usize)] as f32 / 255.;
                                let t = ((red - base) / (dye - base)).clamp(0., 1.);
                                full[i] += usize::from(t > 0.91);
                                coverage[i] += t;
                                if i == 0 {
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        let means = coverage.map(|c| c / count as f32);
        println!("Brow core, {count} samples: solid pigment {full:?}, mean sRGB contrast fraction {means:?}");
        assert!(count > 5000 && full[1] * 2 < full[0]);
        assert!((0.30..0.82).contains(&means[1]));
    }
}
