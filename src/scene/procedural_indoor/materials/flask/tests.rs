use super::*;
use crate::scene::procedural_indoor::{
    layout::IndoorLayout,
    materials::glass::tableware,
    objects::{audit, build_object},
    IndoorQuality,
};
use std::collections::BTreeSet;

#[test]
fn choose_bottle_finishes_from_mesh_demand_or_directly_from_stock() {
    let mut scene =
        IndoorManifest::generate_with_humans(13, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.objects.clear();
    let mut sel = MaterialSelection {
        surfaces: Default::default(),
        finishes: Default::default(),
        direct_surfaces: Default::default(),
    };
    let keys = |scene: &IndoorManifest, selection: Option<&MaterialSelection>| {
        let mut maps = Assets::default();
        let mut mats = Assets::default();
        let mut variants = BTreeMap::new();
        install(scene, &mut maps, &mut mats, selection, &mut variants);
        tableware::install(
            scene,
            IndoorQuality::Auto,
            &mut mats,
            selection,
            &mut variants,
        );
        assert_eq!(variants.len(), mats.len());
        variants.into_keys().collect::<BTreeSet<_>>()
    };
    assert!(keys(&scene, None).is_empty());
    let mut observed = BTreeSet::new();
    for seed in 0..256 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = beverages::parameters(&o);
        let stock = Stock::sample(&o, &p);
        let mesh = build_object(&o);
        let (s, label) = stock.finish();
        observed.insert((p.style, stock.name()));
        if matches!(stock, Stock::Coated(_)) {
            let body = &mesh.parts[&(s, label.into())];
            for uv in &body.uvs {
                assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
            }
            assert!(body
                .uvs
                .as_chunks::<33>()
                .0
                .iter()
                .all(|row| row[0][0] == 1. && row[32][0] == 0.));
        }
        for (s, label) in mesh.parts.into_keys() {
            if let Some(i) =
                finish_slot(s, &label).filter(|&i| supports(s, i) || tableware::supports(s, i))
            {
                assert!(registered_finish(s, i));
                sel.finishes.insert((s, i));
            }
        }
        scene.objects.push(o);
        if seed < 14 {
            assert_eq!(keys(&scene, None), sel.finishes);
        }
    }
    assert_eq!(sel.finishes.len(), LOTS + 4);
    assert_eq!(sel.finishes, keys(&scene, None));
    assert_eq!(sel.finishes, keys(&scene, Some(&sel)));
    assert!(observed.len() >= 13);
    sel.finishes.retain(|key| key.1 == FIRST + 2);
    assert_eq!(sel.finishes, keys(&scene, Some(&sel)));
    scene.generator_version = bottle::WALL_CONTACT - 1;
    assert!(keys(&scene, None).is_empty());
}

#[test]
fn flask_paint_is_opaque_and_filtered_in_the_correct_spaces() {
    let (mut solid, mut patterned, mut rim) = (0, 0, 0);
    for seed in 0..18 {
        for lot in 0..LOTS {
            let mut maps = Assets::default();
            let mat = paint(seed, lot, &mut maps);
            assert_eq!(mat.alpha_mode, AlphaMode::Opaque);
            assert_eq!(mat.specular_transmission, 0.);
            if mat.base_color_texture.is_none() {
                assert!(maps.is_empty());
                assert_eq!(mat.metallic, 0.);
                solid += 1;
            } else {
                patterned += 1;
                assert_eq!(maps.len(), 2);
                for (key, data) in [
                    (mat.base_color_texture, false),
                    (mat.metallic_roughness_texture, true),
                ] {
                    let map = maps.get(&key.unwrap()).unwrap();
                    let d = &map.texture_descriptor;
                    assert_eq!(
                        d.format,
                        if data {
                            TextureFormat::Rgba8Unorm
                        } else {
                            TextureFormat::Rgba8UnormSrgb
                        }
                    );
                    assert_eq!(d.mip_level_count, 7);
                    let ImageSampler::Descriptor(sampler) = &map.sampler else {
                        panic!()
                    };
                    assert_eq!(sampler.address_mode_u, ImageAddressMode::Repeat);
                    assert_eq!(sampler.address_mode_v, ImageAddressMode::ClampToEdge);
                    assert_eq!(sampler.mipmap_filter, ImageFilterMode::Linear);
                    let rgba = map.data.as_ref().unwrap();
                    assert_eq!(rgba.len(), 4 * SIDE * SIDE + mip_bytes(SIDE));
                    let pixels = rgba.as_chunks::<4>().0;
                    assert!(pixels.iter().all(|p| p[3] == 255));
                    if data {
                        assert!(pixels
                            .iter()
                            .all(|p| p[0] == 255 && (70..=186).contains(&p[1])));
                        assert!(pixels.iter().any(|p| p[2] == 0));
                        rim += usize::from(pixels.iter().any(|p| p[2] == 255));
                    }
                }
            }
        }
    }
    assert!(solid > 10 && patterned > 40 && rim > 20);
}
