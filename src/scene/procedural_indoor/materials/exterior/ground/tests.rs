use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

#[test]
fn district_mix_and_pigment_have_bounded_independent_spread() {
    let mut suburban = [0; 8];
    let mut urban = [0; 8];
    let luma = Vec3::new(0.2126, 0.7152, 0.0722);
    let mut luminances = Vec::new();
    for seed in 0..2048 {
        for (fraction, counts) in [(0.25, &mut suburban), (0.88, &mut urban)] {
            let cover = Cover::site(seed, fraction);
            counts[cover as usize] += 1;
            assert_eq!(cover, Cover::site(seed, fraction));
            let c = cover.pigment(seed);
            assert!(c.min_element() > 0. && c.max_element() < 0.7);
            luminances.push(c.dot(luma));
        }
    }
    for counts in [suburban, urban] {
        assert!(counts[..7].iter().all(|n| *n > 6));
        assert_eq!(counts[Cover::Brick as usize], 0);
    }
    assert!(urban[Cover::Asphalt as usize] > 3 * suburban[Cover::Asphalt as usize]);
    assert!(suburban[Cover::Lawn as usize] > 2 * urban[Cover::Lawn as usize]);
    luminances.sort_unstable_by(f32::total_cmp);
    eprintln!("grade stock sparse={suburban:?} dense={urban:?} base reflectance p10={:.3} p50={:.3} p90={:.3}",
        luminances[luminances.len()/10],luminances[luminances.len()/2],luminances[luminances.len()*9/10]);
    for cover in Cover::ALL {
        let mut ys: Vec<_> = (0..128).map(|seed| cover.pigment(seed).dot(luma)).collect();
        ys.sort_unstable_by(f32::total_cmp);
        assert!(ys[115] - ys[12] > 0.05);
        let slot = finish_slot(
            cover.surface(),
            &format!("{}#exterior", cover.label("floor")),
        )
        .unwrap();
        assert!(registered_finish(cover.surface(), slot));
        assert!(!supports(Surface::Glass, slot));
    }
}

#[test]
fn courtyard_inset_installs_one_filtered_metric_sheet_only_when_used() {
    let mut chosen = [false; 8];
    for seed in 0..64 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let Some(cover) = courtyard::surface(&s) else {
            continue;
        };
        if std::mem::replace(&mut chosen[cover as usize], true) {
            continue;
        }
        let key = (cover.surface(), FIRST + cover as usize);
        let mut selection = MaterialSelection {
            surfaces: [key.0].into_iter().collect(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let mut images = Assets::<Image>::default();
        let mut materials = Assets::<StandardMaterial>::default();
        let mut variants = BTreeMap::new();
        install(
            &s,
            &mut images,
            &mut materials,
            Some(&selection),
            &mut variants,
        );
        assert!(variants.is_empty() && images.is_empty());
        selection.select_finish(key.0, key.1);
        install(
            &s,
            &mut images,
            &mut materials,
            Some(&selection),
            &mut variants,
        );
        let m = materials.get(&variants[&key]).unwrap();
        assert_eq!((variants.len(), images.len()), (1, 3));
        assert_eq!(m.alpha_mode, AlphaMode::Opaque);
        assert_eq!(m.metallic, 0.);
        let period = m.uv_transform.transform_vector2(Vec2::ONE).recip();
        assert!(period.min_element() > 0.21 && period.max_element() <= 3.6);
        if !cover.is_paving() {
            assert!(period.abs_diff_eq(cover.period(s.material_seed()), 1e-5));
        }
        for (j, h) in [
            &m.base_color_texture,
            &m.normal_map_texture,
            &m.metallic_roughness_texture,
        ]
        .into_iter()
        .enumerate()
        {
            let image = images.get(h.as_ref().unwrap()).unwrap();
            assert_eq!(image.texture_descriptor.size.width, 128);
            assert_eq!(image.texture_descriptor.mip_level_count, 8);
            assert_eq!(image.texture_descriptor.format.is_srgb(), j == 0);
            let (samples, tail) = image.data.as_ref().unwrap().as_chunks::<4>();
            assert!(tail.is_empty());
            assert!(samples.iter().any(|p| p != &samples[0]));
            if j == 2 {
                assert!(samples.iter().all(|p| p[1] >= 155 && p[2] == 0));
            }
        }
    }
    assert_eq!(chosen.iter().filter(|&&yes| yes).count(), 5);
}

#[test]
fn selected_finishes_share_complete_filtered_dielectric_maps_and_legacy_uses_none() {
    let mut scene =
        IndoorManifest::generate_with_humans(491, IndoorLayout::Lounge, 0.65, 0, 0.).unwrap();
    let mut images = Assets::<Image>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let mut variants = BTreeMap::new();
    let mut selection = MaterialSelection {
        surfaces: Default::default(),
        finishes: Default::default(),
        direct_surfaces: Default::default(),
    };
    install(
        &scene,
        &mut images,
        &mut materials,
        Some(&selection),
        &mut variants,
    );
    assert!(images.is_empty() && variants.is_empty());
    let begin = std::time::Instant::now();
    for cover in Cover::ALL {
        selection.surfaces.insert(cover.surface());
        selection.select_finish(cover.surface(), FIRST + cover as usize);
        assert!(selection.omits_parent_maps(&scene, cover.surface()));
    }
    install(
        &scene,
        &mut images,
        &mut materials,
        Some(&selection),
        &mut variants,
    );
    eprintln!(
        "all eight ground finishes and {} shared maps prepared in {:?}",
        images.len(),
        begin.elapsed()
    );
    assert_eq!(variants.len(), 8);
    assert_eq!(images.len(), 9);
    assert_eq!(
        images
            .iter()
            .map(|(_, im)| im.data.as_ref().unwrap().len())
            .sum::<usize>(),
        196_596
    );
    for cover in Cover::ALL {
        let m = materials
            .get(&variants[&(cover.surface(), FIRST + cover as usize)])
            .unwrap();
        assert_eq!(m.alpha_mode, AlphaMode::Opaque);
        assert_eq!(m.metallic, 0.);
        assert_eq!(m.emissive, LinearRgba::BLACK);
        for (j, h) in [
            &m.base_color_texture,
            &m.normal_map_texture,
            &m.metallic_roughness_texture,
        ]
        .into_iter()
        .enumerate()
        {
            let image = images.get(h.as_ref().unwrap()).unwrap();
            assert_eq!(image.texture_descriptor.size.width, 64);
            assert_eq!(image.texture_descriptor.mip_level_count, 7);
            assert_eq!(image.texture_descriptor.format.is_srgb(), j == 0);
            let bytes = image.data.as_ref().unwrap();
            if j == 2 {
                let (texels, tail) = bytes.as_chunks::<4>();
                assert!(tail.is_empty());
                assert!(texels.iter().all(|p| p[1] >= 175 && p[2] == 0));
            }
        }
    }
    scene.generator_version = VERSION - 1;
    variants.clear();
    install(&scene, &mut images, &mut materials, None, &mut variants);
    assert!(variants.is_empty());
    assert_eq!(images.len(), 9);
}
