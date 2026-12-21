//! A 64² cube face can see a bright aperture in only one ray. Linear
//! magnification of that sample draws a large square on clear glass. Limit
//! the angular bandwidth of the highlight before sampling polished surfaces.
use super::{ConvolutionKernel, Vec3, SIZE};

pub(super) const VERSION: u32 = 538;
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
// Leave ordinary reflected detail linear. Above this radiance, interpolate
// the excess in stops so a single luminous sample cannot light a whole tile.
const KNEE: f32 = 160.;
const N: usize = SIZE as usize;
const STRIDE: usize = N + 2;

/// Existing padded face addresses already wrap across each of the 12 edges.
/// Three faces meet at a corner. Keep the missing diagonal's weight at the
/// source rather than bias one of the other two faces.
fn spread(taps: &[usize], index: usize, mut add: impl FnMut(usize, f32)) {
    let x = index % N;
    let y = index / N % N;
    let face = index / (N * N);
    let base = (face * STRIDE + y) * STRIDE + x;
    const W: [f32; 3] = [0.2, 0.6, 0.2];
    for (j, wy) in W.into_iter().enumerate() {
        for (i, wx) in W.into_iter().enumerate() {
            let outside = |a: usize| a == 0 || a == N + 1;
            let target = if outside(x + i) && outside(y + j) {
                index
            } else {
                taps[base + j * STRIDE + i]
            };
            add(target, wx * wy);
        }
    }
}

/// Scatter only the bright residual, keeping its linear RGB chromaticity.
/// Use the output level as scratch. No additional rays, images or GPU passes.
pub(super) fn reconstruct(pixels: &[Vec3]) -> Vec<Vec3> {
    let taps = &ConvolutionKernel::production().taps[0].addresses;
    let mut sharp = vec![Vec3::ZERO; pixels.len()];
    for (index, &color) in pixels.iter().enumerate() {
        let l = color.dot(LUMA);
        if l > KNEE {
            let residual = color * ((l / KNEE).ln() / l);
            spread(taps, index, |target, weight| {
                sharp[target] += residual * weight
            });
        }
    }
    for (sample, &color) in sharp.iter_mut().zip(pixels) {
        let log_l = sample.dot(LUMA);
        *sample = if log_l > 0. {
            let base = color * (KNEE / color.dot(LUMA).max(KNEE));
            base + *sample * (KNEE * log_l.exp_m1() / log_l)
        } else {
            color
        };
    }
    sharp
}

#[cfg(test)]
mod tests {
    use super::super::RadianceMips;
    use super::*;

    const COUNT: usize = 6 * N * N;

    #[test]
    fn a_constant_light_stays_constant_across_all_cube_edges_and_corners() {
        let taps = &ConvolutionKernel::production().taps[0].addresses;
        let mut sums = vec![0.; COUNT];
        for i in 0..COUNT {
            spread(taps, i, |q, w| sums[q] += w);
        }
        assert!(sums.into_iter().all(|s| (s - 1.).abs() < 1e-6));
        for constant in [Vec3::splat(64000.), Vec3::new(166., 1400., 331.)] {
            let input = vec![constant; COUNT];
            let output = reconstruct(&input);
            for rgb in output {
                assert!((rgb / constant - Vec3::ONE).abs().max_element() < 3e-6);
            }
        }
    }

    #[test]
    fn a_single_hot_ray_stays_local_and_keeps_its_chroma() {
        let mut input = vec![Vec3::ZERO; COUNT];
        let bright = Vec3::new(46000., 18000., 6300.);
        for i in [
            0,
            N - 1,
            4 * N * N + N * (N / 2),
            5 * N * N + N * (N / 2) + N / 2,
        ] {
            input[i] = bright;
            let output = reconstruct(&input);
            let peak = output[i];
            assert!(peak.dot(LUMA) > KNEE && peak.x < bright.x * 0.2);
            let mut touched = 0;
            let mut faces = [false; 6];
            for (j, &v) in output.iter().enumerate().filter(|(_, v)| **v != Vec3::ZERO) {
                assert!(v.is_finite() && v.max_element() <= peak.x);
                assert!(v.normalize().distance(bright.normalize()) < 2e-6);
                touched += 1;
                faces[j / (N * N)] = true;
            }
            assert!((8..=9).contains(&touched));
            let sides = faces.into_iter().filter(|b| *b).count();
            assert_eq!(
                sides,
                if i < N {
                    3
                } else if i % N == 0 {
                    2
                } else {
                    1
                }
            );
            input[i] = Vec3::ZERO;
        }
    }

    #[test]
    fn linear_irradiance_and_archived_sources_keep_their_original_samples() {
        let mut input: Vec<_> = (0..COUNT)
            .map(|i| Vec3::new((i % 131) as f32, (i % 51) as f32, (i % 79) as f32))
            .collect();
        let dull = RadianceMips::room(&input, VERSION);
        assert_eq!(dull.0[0].1, input);
        for i in (0..COUNT).step_by(435) {
            input[i] = Vec3::new(9000., 6000., 890.);
        }
        let raw = RadianceMips::new(&input, SIZE);
        let archived = RadianceMips::room(&input, VERSION - 1);
        let adjusted = RadianceMips::room(&input, VERSION);
        assert_eq!(archived.0, raw.0);
        assert_ne!(adjusted.0[0], raw.0[0]);
        assert_eq!(adjusted.0[1..], raw.0[1..]);
        let kernel = ConvolutionKernel::production();
        assert!(kernel.diffuse.iter().all(|q| q.lod >= 1.));
        assert!(kernel.specular[2..].iter().flatten().all(|q| q.lod >= 1.));
    }
}
