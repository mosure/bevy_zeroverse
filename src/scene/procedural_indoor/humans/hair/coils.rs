//! Rounded locks and curved crests in metric rest-scalp coordinates. All views
//! and bone poses see the same opaque surface, including the cut at the nape.
use super::{groom::Groom, HairStyle};
use bevy::prelude::*;
pub(super) mod groups;

/// Each actor modulates the room's shared coiled fibre maps. Unresolved turns
/// spread the highlight across the warped tangent chart.
pub(super) fn finish(material: &mut StandardMaterial, style: HairStyle, radius_m: f32) {
    let radius = ((radius_m - 0.006) / 0.021).clamp(0., 1.);
    let tight = 1. - radius;
    let (roughness, sheen) = match style {
        HairStyle::Afro => (0.86, 0.06),
        // Matted fibres have short curved highlights along a longer lock.
        HairStyle::Locs => (0.81, 0.16),
        _ => (0.77, 0.12),
    };
    material.perceptual_roughness = roughness + 0.065 * tight;
    material.anisotropy_strength = sheen + 0.09 * radius;
    material.uv_transform *=
        bevy::math::Affine2::from_scale(Vec2::new(1.14 + 0.23 * tight, 0.87 + 0.22 * radius));
}

/// Tight bundles hide much of the reflecting fibre area. Allow both
/// matte and more defined curls without tying shine to pigment or skin.
/// An offset in tile space keeps the three shared maps registered.
pub(super) fn fibre_finish(material: &mut StandardMaterial, seed: u64, style: HairStyle) {
    use rand::Rng;
    let mut rng =
        crate::scene::procedural_indoor::layout::stream(seed, u64::from_le_bytes(*b"CoilSilk"));
    let sheen = rng.random_range(0.0_f32..1.);
    let (low, span) = match style {
        HairStyle::Afro => (0.107, 0.083),
        HairStyle::Locs => (0.152, 0.101),
        _ => (0.125, 0.108),
    };
    material.reflectance = low + span * sheen;
    material.perceptual_roughness = (material.perceptual_roughness + 0.06 - 0.074 * sheen).min(1.);
    material.anisotropy_strength *= 0.64 + 0.52 * sheen;
    material.uv_transform.translation = Vec2::new(rng.random(), rng.random());
}

pub(super) fn sample(
    groom: &Groom,
    style: HairStyle,
    p: Vec3,
    local: Vec3,
    field: f32,
    uv: Vec2,
) -> (f32, f32, Vec2) {
    let afro = style == HairStyle::Afro;
    // Resolve groups of fibres at the mesh scale. Individual hair fibres are
    // represented by the mipmapped fibre arcs inside each lock.
    let pitch = 0.012 + groom.program.curl_radius_m * 0.64 + groom.program.clump_width_m * 0.37;
    let mut q = (p - groom.centre) / pitch;
    let flow = groom.noise(local + Vec3::new(0.37, 0.21, -0.16), 2.7);
    q.x += 0.42 * flow + q.y * groom.program.sweep * 0.20;
    q.z += 0.34 * flow;
    let lock = (0.5 + 0.87 * groom.noise(q, 0.84)).clamp(0., 1.);
    let bend = groom.noise(q + Vec3::new(1.6 * lock, -0.8 * lock, 1.73), 1.27);
    let crest = (1. - (bend.abs() * 3.0).min(1.)).powi(2) * (0.35 + 0.65 * lock);

    let crown = local.y.clamp(0., 1.);
    let fullness = if afro {
        groom
            .program
            .coil_loft_m
            .unwrap_or(0.045 + 0.037 * groom.volume)
            * (0.42 + 0.58 * crown)
    } else {
        (0.004 + groom.length * groom.volume * (0.19 + 0.18 * groom.curl)) * (0.56 + 0.44 * crown)
    };
    let fullness = if let Some(cut) = groom.program.coil_groups {
        let flank = local.x.abs().min(1.) * (1. - crown * 0.5);
        fullness * (1. + cut.crown_bias * (crown - flank) + cut.side_bias * local.x.clamp(-1., 1.))
    } else {
        fullness
    };
    let relief = (0.009 + 0.28 * pitch) * (0.57 * lock + 0.43 * crest);
    let (fullness, relief) = if let Some(cut) = groom.program.coil_profile {
        // A cut can keep the top full and graduate the sides back toward
        // the temple. The relief follows the same locks as the fibre chart.
        let temple = local.x.abs().min(1.) * (1. - crown).powi(2);
        let length = fullness * (1. - cut.temple_taper * temple);
        let turn = (0.25 + 0.75 * lock) * (0.30 + 0.70 * crest);
        let contour =
            relief * (0.66 + 0.75 * cut.definition) + pitch * 0.43 * cut.definition * turn;
        (length, contour)
    } else {
        (fullness, relief)
    };
    let hairline = field + pitch * (0.46 * (lock - 0.5) + 0.20 * flow);
    let mut graduation = if afro { 0.043 } else { 0.018 };
    if groom.program.coil_groups.is_some() {
        // Longer cuts graduate over a wider band; squeezing all that loft
        // into the same short run above the ears makes a shelf in profile.
        graduation += 0.32 * fullness;
    }
    let taper = (hairline / graduation).clamp(0., 1.);
    let height = 0.0012 + taper * taper * (3. - 2. * taper) * (fullness + relief);
    // Bend the tangent chart with its own group. Using the same displacement
    // on both sides of the periodic seam preserves both the atlas and its mips.
    let warp = if groom.program.coil_groups.is_some() {
        0.24
    } else {
        1.
    };
    let uv = uv + (pitch * warp) * Vec2::new(0.55 * lock + 0.31 * flow, 0.28 * bend);
    (height, hairline, uv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};
    use std::f32::consts::TAU;

    #[test]
    fn new_fibre_chart_retains_area_over_the_front_crown_temples_and_nape() {
        let radii = Vec3::new(0.080, 0.12, 0.096);
        let mut min_area = f32::INFINITY;
        for seed in 0..24 {
            for style in [HairStyle::Afro, HairStyle::TightCurls] {
                let mut h = sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    HumanPoseKind::StandingRelaxed,
                    None,
                    false,
                );
                h.hairstyle = style as u8;
                h.appearance
                    .as_mut()
                    .unwrap()
                    .hair_program
                    .fit_style(h.seed, style);
                let groom = Groom::new(&h, -radii, radii);
                for dir in [
                    Vec3::Y,
                    Vec3::X,
                    Vec3::NEG_X,
                    Vec3::new(0., 0.58, -0.82),
                    Vec3::new(0., -0.20, 0.98),
                ] {
                    let dir = dir.normalize();
                    let p = radii * dir;
                    let n = (dir / radii).normalize();
                    let tangent = n.any_orthonormal_vector();
                    let delta = |d: Vec3| {
                        (groom.sample(p + d * 0.0005).2 - groom.sample(p - d * 0.0005).2) / 0.001
                    };
                    let area = delta(tangent).perp_dot(delta(n.cross(tangent)));
                    assert!(
                        area.is_finite() && area.abs() > 0.22 && area.abs() < 16.,
                        "{style:?} {dir} {area}"
                    );
                    min_area = min_area.min(area.abs());
                }
            }
        }
        println!("minimum fibre-chart area per unit scalp at five cut landmarks {min_area:.3}");
    }

    #[test]
    fn curled_and_locked_fibres_vary_by_wearer_without_recolouring_or_moving_the_cut() {
        use super::super::finish_material;
        for style in [HairStyle::Afro, HairStyle::TightCurls, HairStyle::Locs] {
            let mut bins = [0; 4];
            let mut phases = [0; 4];
            let mut count = 0;
            for seed in 0..128 {
                let mut h = sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    HumanPoseKind::StandingRelaxed,
                    None,
                    false,
                );
                h.set_hairstyle(style);
                if h.coiled_fibre_style() != Some(style) {
                    continue;
                }
                let response = |h: &crate::scene::procedural_indoor::humans::IndoorHuman| {
                    let mut m = StandardMaterial::default();
                    finish_material(&mut m, h);
                    assert_eq!(m.base_color, Color::WHITE);
                    assert_eq!(m.alpha_mode, AlphaMode::Opaque);
                    (m.reflectance, m.perceptual_roughness, m.uv_transform)
                };
                let (spec, rough, uv) = response(&h);
                assert_eq!(response(&h), (spec, rough, uv));
                assert!((0.10..0.26).contains(&spec));
                assert!((0.74..=1.).contains(&rough));
                bins[((spec - 0.10) * 25.).floor() as usize] += 1;
                phases[(uv.translation.x * 4.) as usize] += 1;
                h.appearance
                    .as_mut()
                    .unwrap()
                    .face
                    .portrait
                    .as_mut()
                    .unwrap()
                    .detail = None;
                let (prior, _, legacy) = response(&h);
                assert_eq!(prior, 0.28);
                assert_eq!(uv.matrix2, legacy.matrix2);
                assert_eq!(legacy.translation, Vec2::ZERO);
                count += 1;
            }
            println!("{style:?} {count} sheen bins {bins:?} phases {phases:?}");
            assert!(
                count > 80
                    && bins.iter().filter(|&&n| n > 0).count() >= 3
                    && phases.iter().all(|&n| n > 0)
            );
        }
    }

    #[test]
    fn coiled_finishes_keep_the_shared_pbr_maps_and_broaden_the_smallest_coils() {
        let mut images = Assets::<Image>::default();
        let map = images.add(Image::default());
        for style in [HairStyle::TightCurls, HairStyle::Afro, HairStyle::Locs] {
            let mut small = StandardMaterial {
                base_color_texture: Some(map.clone()),
                metallic_roughness_texture: Some(map.clone()),
                normal_map_texture: Some(map.clone()),
                ..default()
            };
            let mut large = small.clone();
            finish(&mut small, style, 0.006);
            finish(&mut large, style, 0.027);
            assert!(
                small.perceptual_roughness > large.perceptual_roughness
                    && small.anisotropy_strength < large.anisotropy_strength
            );
            for mat in [small, large] {
                assert_eq!(mat.base_color_texture.as_ref(), Some(&map));
                assert_eq!(mat.normal_map_texture.as_ref(), Some(&map));
                assert_eq!(mat.metallic_roughness_texture.as_ref(), Some(&map));
                assert_eq!(mat.alpha_mode, AlphaMode::Opaque);
                assert_eq!(mat.metallic, 0.);
            }
        }
    }

    #[test]
    fn taper_removes_temple_bulk_while_retaining_crown_and_fibre_alignment() {
        use super::super::program::CoilProfile;
        let mut h = sample_person(
            43,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        h.hairstyle = HairStyle::Afro as u8;
        let size = Vec3::new(0.15, 0.24, 0.19);
        let mut groom = Groom::new(&h, -size * 0.5, size * 0.5);
        groom.program.coil_loft_m = Some(0.070);
        let samples = |g: &Groom| {
            [Vec3::X, Vec3::Y]
                .map(|n| sample(g, HairStyle::Afro, n * size * 0.5, n, 0.08, Vec2::ZERO))
        };
        groom.program.coil_profile = Some(CoilProfile {
            temple_taper: 0.22,
            definition: 0.7,
        });
        let round = samples(&groom);
        groom.program.coil_profile.as_mut().unwrap().temple_taper = 0.90;
        let tapered = samples(&groom);
        assert!(round[0].0 - tapered[0].0 > 0.018);
        assert_eq!(round[1], tapered[1]);
        assert_eq!(round[0].2, tapered[0].2);
    }

    #[test]
    fn curl_group_relief_and_fibre_direction_follow_seeded_scalp_coordinates() {
        let size = Vec3::new(0.147, 0.258, 0.187);
        let center = Vec3::new(0., 1.62, 0.);
        for style in [HairStyle::TightCurls, HairStyle::Afro] {
            let mut signatures = std::collections::HashSet::new();
            for seed in 30..46 {
                let mut h = sample_person(
                    seed,
                    0,
                    Vec3::ZERO,
                    0.,
                    HumanPoseKind::StandingRelaxed,
                    None,
                    false,
                );
                h.hairstyle = style as u8;
                let mut g = Groom::new(&h, center - size * 0.5, center + size * 0.5);
                // This fixture supplies a zero UV chart to isolate the original
                // lock displacement. The fitted chart is tested at the landmarks above.
                g.program.coil_groups = None;
                let y = 0.69_f32;
                let ring = (1. - y * y).sqrt();
                let mut offsets = Vec::new();
                let mut shifts = Vec::new();
                for i in 0..96 {
                    let angle = TAU * i as f32 / 96.;
                    let local = Vec3::new(angle.sin() * ring, y, angle.cos() * ring);
                    let p = center + local * size * 0.5;
                    let (height, _, uv) = sample(&g, style, p, local, 0.09, Vec2::ZERO);
                    assert!((0.001..0.18).contains(&height) && uv.is_finite());
                    offsets.push(height);
                    shifts.push(uv);
                    let (root, field, _) = sample(&g, style, p, local, -0.04, Vec2::ZERO);
                    assert!(field < 0. && (root - 0.0012).abs() < 1e-6);
                }
                let differences = offsets
                    .windows(4)
                    .map(|window| (window[3] - window[0]).abs());
                assert!(
                    differences.clone().fold(0., f32::max) > 0.0035,
                    "smooth cap for {seed}"
                );
                assert!(shifts.windows(4).any(|w| w[3].distance(w[0]) > 0.003));
                signatures.insert(offsets[..4].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(signatures.len(), 16);
        }
    }
}
