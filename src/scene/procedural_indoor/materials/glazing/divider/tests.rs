use super::*;
use crate::scene::procedural_indoor::{
    architecture::interior_glazing::InteriorGlazing, floorplan, layout::IndoorLayout,
    objects::Assembly,
};
use std::collections::BTreeMap;

#[test]
fn privacy_has_clear_alternatives_and_replays_with_physical_height() {
    let mut counts = BTreeMap::new();
    let mut foils = 0;
    for seed in 0..4096 {
        let Some(film) = DividerFilm::sample(seed) else {
            continue;
        };
        foils += 1;
        film.validate().unwrap();
        assert_eq!(Some(film), DividerFilm::sample(seed));
        assert_eq!(
            film,
            serde_json::from_str(&serde_json::to_string(&film).unwrap()).unwrap()
        );
        *counts.entry(film.name()).or_insert(0) += 1;
        assert!(!film.overlaps(film.band_m.y + 0.01, HEIGHT_M));
        assert!(film.overlaps(0., HEIGHT_M));
        assert_eq!(film.coverage(HEIGHT_M), 0.);
        let mut peak = 0_f32;
        for i in 0..512 {
            let value = film.coverage(i as f32 * 0.005);
            assert!((0.0..=1.0).contains(&value));
            peak = peak.max(value);
        }
        assert!(peak > 0.97, "{film:?}");
    }
    assert!((1650..2100).contains(&foils));
    assert_eq!(counts.len(), 4);
    assert!(counts.values().all(|&n| n > 225), "{counts:?}");
}

#[test]
fn malformed_divider_records_fail_before_texture_creation() {
    let mut film = (0..).find_map(DividerFilm::sample).unwrap();
    film.pattern = DividerPattern::Lines {
        pitch_m: 0.,
        duty: 0.5,
    };
    assert!(film.validate().is_err());
    film.pattern = DividerPattern::Twin { width_m: f32::NAN };
    assert!(film.validate().is_err());
    film.pattern = DividerPattern::Band;
    film.band_m.y = film.band_m.x;
    assert!(film.validate().is_err());
}

#[test]
fn full_and_portable_stock_have_one_prefiltered_strip_and_matching_registration() {
    let clear = 0.024f32;
    for film in (0..128).filter_map(DividerFilm::sample) {
        for quality in [IndoorQuality::Auto, IndoorQuality::Portable] {
            let portable = !quality.specular_transmission();
            let mut images = Assets::<Image>::default();
            let mat = film.material(416, quality, &mut images);
            assert_eq!(images.len(), 1);
            assert_eq!(mat.metallic_roughness_texture.is_none(), portable);
            assert_eq!(mat.base_color_texture.is_some(), portable);
            assert_eq!(mat.alpha_mode == AlphaMode::Blend, portable);
            let image = film.image(clear, portable);
            assert_eq!(image.texture_descriptor.size.width, 1);
            assert_eq!(image.texture_descriptor.mip_level_count, 9);
            let texels = image.data.unwrap();
            assert_eq!(texels.len(), 2044);
            let channel = if portable { 3 } else { 1 };
            let mut sum = 0.;
            // Independent dense integration checks phase, coverage and final mip.
            let mut worst = 0_f32;
            for i in 0..ROWS {
                let expected = (0..128)
                    .map(|j| {
                        let h = (i as f32 + (j as f32 + 0.5) / 128.) * (HEIGHT_M / ROWS as f32);
                        let rough = clear.lerp(film.frost_roughness, film.coverage(h));
                        if portable {
                            0.06 + rough * 0.65
                        } else {
                            rough.powi(4)
                        }
                    })
                    .sum::<f32>()
                    / 128.;
                sum += expected;
                let actual = f32::from(texels[i as usize * 4 + channel]) / 255.;
                let moment = if portable { actual } else { actual.powi(4) };
                worst = worst.max((moment - expected).abs());
            }
            assert!(
                worst < if portable { 0.011 } else { 0.003 },
                "{film:?} {worst}"
            );
            let avg = sum / ROWS as f32;
            let expected = if portable {
                (avg * 255.).round() as u8
            } else {
                roughness_texel(avg)
            };
            assert!(expected.abs_diff(texels[texels.len() - 4 + channel]) <= 1);
        }
    }
}

#[test]
fn a_divider_shares_one_height_field_across_doors_and_transoms() {
    let mut active = 0;
    let mut crossed = 0;
    let mut stock = 0;
    for seed in 7202800..7202880 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.).unwrap();
        let g = InteriorGlazing::for_scene(&room).unwrap();
        let Some(film) = g.divider_film else {
            stock += 1;
            continue;
        };
        let product = film.label();
        let mut a = Assembly::default();
        floorplan::build(&room, &mut a);
        let panes = &a.parts[&(Surface::GlassInterior, product)];
        assert!(panes.positions.len() >= 8);
        let mut sides = [0; 4];
        for ((p, n), uv) in panes.positions.iter().zip(&panes.normals).zip(&panes.uvs) {
            if n[1].abs() > 0.5 {
                continue;
            }
            assert!((uv[1] * HEIGHT_M - p[1]).abs() < 1e-6);
            let index = 2 * usize::from(n[2].abs() > 0.5) + usize::from(n[0] + n[2] < 0.);
            sides[index] += 1;
        }
        assert_eq!(sides[0], sides[1]);
        assert_eq!(sides[2], sides[3]);
        let openings: Vec<_> = room
            .program
            .as_ref()
            .unwrap()
            .partitions
            .iter()
            .flat_map(|p| p.fitted_panes(&room))
            .collect();
        assert_eq!(panes.indices.len(), openings.len() * 12);
        assert_eq!(panes.positions.len(), openings.len() * 8);
        let marked = openings
            .iter()
            .filter(|rect| film.overlaps(rect.min.y, rect.max.y))
            .count();
        assert!(marked > 0);
        crossed += usize::from(marked > 1);
        active += 1;
        // Removing the finish alone cannot change the physical pane or its triangles.
        room.program
            .as_mut()
            .unwrap()
            .finishes
            .as_mut()
            .unwrap()
            .interior_glazing
            .as_mut()
            .unwrap()
            .divider_film = None;
        let mut b = Assembly::default();
        floorplan::build(&room, &mut b);
        let plain = &b.parts[&(Surface::GlassInterior, "window".into())];
        assert_eq!(panes.positions, plain.positions);
        assert_eq!(panes.indices, plain.indices);
        assert_eq!(a.parts.len(), b.parts.len());
    }
    assert!(
        active >= 15 && crossed >= 12 && stock >= 20,
        "{active} rooms, {crossed} spanning, {stock} plain"
    );
}
