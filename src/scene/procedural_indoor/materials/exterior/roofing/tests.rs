use super::*;

#[test]
fn dielectric_roughness_survives_packing_in_every_mip() {
    use super::super::super::mipmaps::mip_bytes;
    for metal in [false, true] {
        let program = Profile::sample(14, metal);
        let mut images = Assets::<Image>::default();
        let m = dielectric_sheet::<32>(&mut images, program.period, |uv| program.texel(uv));
        assert_eq!(m.metallic, 0.);
        assert!(m.occlusion_texture.is_none());
        let image = images
            .get(m.metallic_roughness_texture.as_ref().unwrap())
            .unwrap();
        assert_eq!(image.texture_descriptor.format, TextureFormat::Rg8Unorm);
        assert_eq!(image.texture_descriptor.mip_level_count, 6);
        let bytes = image.data.as_deref().unwrap();
        let raw = sheet::metric_maps::<32>(program.period, |uv| program.texel(uv));
        let [_, _, control] = filter::images(raw, 32);
        let orm = control.data.as_deref().unwrap();
        assert_eq!(bytes.len(), 2 * 32 * 32 + mip_bytes(32) / 2);
        assert_eq!(orm.len(), 2 * bytes.len());
        for (rg, pixel) in bytes.as_chunks::<2>().0.iter().zip(orm.as_chunks::<4>().0) {
            assert_eq!(*rg, [pixel[1], pixel[1]]);
            assert_eq!(pixel[2], 0);
        }
    }
}

#[test]
fn an_evening_neighbourhood_with_every_finish_stays_below_one_mib() {
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let mut room =
        IndoorManifest::generate_with_humans(7652819, IndoorLayout::LectureHall, 0.65, 0, 0.)
            .unwrap();
    room.generator_version =
        crate::scene::procedural_indoor::architecture::outdoors::ELEVATION_VERSION;
    let mut keys = BTreeSet::from([solar::KEY, glazing::KEY]);
    for s in SURFACES {
        for k in 0..FIRST + TINTS {
            if super::super::independent_finish(s, k) {
                assert!(registered_finish(s, k));
                keys.insert((s, k));
            }
        }
    }
    let mut images = Assets::<Image>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let palette = super::super::build(&room, &[], &mut images, &mut materials, Some(&keys));
    assert_eq!(palette.len(), 2 + 6 + 9);
    assert_eq!(images.len(), 2 + 1 + 4 * 3);
    let bytes: usize = images
        .iter()
        .map(|(_, im)| im.data.as_ref().unwrap().len())
        .sum();
    assert!(bytes < (1 << 20), "{bytes}");
    let key = |s| materials.get(&palette[&(s, FIRST)]).unwrap();
    let clay = key(Surface::Terracotta);
    let cement = key(Surface::Concrete);
    assert_eq!(clay.normal_map_texture, cement.normal_map_texture);
    assert_ne!(clay.base_color, cement.base_color);
    assert_ne!(
        clay.normal_map_texture,
        key(Surface::Metal).normal_map_texture
    );
    let mut images = Assets::<Image>::default();
    let keys = BTreeSet::from([(Surface::Metal, FIRST + 1)]);
    let installed = super::super::build(&room, &[], &mut images, &mut materials, Some(&keys));
    assert_eq!(images.len(), 3);
    assert_eq!(installed.keys().copied().collect::<BTreeSet<_>>(), keys);
}

#[test]
fn lap_overhangs_downhill_and_the_seam_runs_all_the_way_to_the_eaves() {
    for seed in 0..96 {
        let roll = Profile::sample(seed, true);
        let tile = Profile::sample(seed, false);
        let ridge = roll.texel(Vec2::new(0.1, 0.5));
        assert!(ridge.1 >= 0.018 && ridge == roll.texel(Vec2::new(0.9, 0.5)));
        assert!(roll.texel(Vec2::new(0.2, 0.3)).1 < ridge.1);
        let at = |u, v| tile.texel(Vec2::new(u, v) * 0.25);
        assert!(at(0.1, 0.5).1 > at(0.9, 0.5).1);
        assert!(at(0.5, 0.).0.x < at(0.5, 0.5).0.x);
        assert!(at(1.5, 0.).0.x > at(1.5, 0.5).0.x);
        assert_eq!(at(0.5, 0.), at(4.5, 4.));
    }
}
