//! A curved manufacturer's label, shared across views, mipped down to one texel.
use super::*;
use crate::scene::procedural_indoor::objects::{
    equipment::signals::extinguisher::PRINT_SLOT, ObjectKind,
};
use std::collections::BTreeMap;

pub(crate) fn supports(s: Surface, slot: usize) -> bool {
    (s, slot) == (Surface::PrintedPaper, PRINT_SLOT)
}

fn print(seed: u64) -> Vec<u8> {
    let mut r = stream(seed, u64::from_le_bytes(*b"ExtPrint"));
    let stock = [246, 242, 224];
    let ink = [38, 43, 45];
    let accent = [[149, 29, 27], [35, 63, 92], [31, 87, 72], [56, 59, 61]][r.random_range(0..4)];
    let mut c = Canvas::new(stock);
    let left = r.random_range(13..24);
    let width = 256 - 2 * left;
    let band = r.random_range(39..56);
    c.rect(left, 13, width, band, accent);
    let kind = if r.random_bool(0.70) {
        "EXTINGUISHER"
    } else {
        "FIRE UNIT"
    };
    let heading = lettering::Type::on_sheet(kind, (width - 12) as f32, (band - 16) as f32, 1., 2);
    heading.draw(
        &mut c,
        kind,
        Vec2::new((left + 6) as f32, 21.),
        false,
        stock,
    );
    let top = 23 + band;
    let cols = r.random_range(2..=3);
    let cell = width / cols;
    for i in 0..cols {
        let x = left + i * cell;
        c.rect(x, top, cell - 4, 40, ink);
        let code = ["A", "B", "C"][i as usize];
        lettering::Type::on_sheet(code, (cell - 18) as f32, 25., 1., 2).draw(
            &mut c,
            code,
            Vec2::new((x + 9) as f32, (top + 7) as f32),
            false,
            stock,
        );
    }
    let mut y = top + 51;
    for _ in 0..r.random_range(4..7) {
        c.rect(
            left,
            y,
            r.random_range(width / 2..width),
            r.random_range(2..5),
            ink,
        );
        y += r.random_range(7..12);
    }
    let lot = format!("NO {:05}", r.random_range(0..100000));
    lettering::Type::on_sheet(&lot, 110., 19., 1., 1).draw(
        &mut c,
        &lot,
        Vec2::new(left as f32, 214.),
        false,
        ink,
    );
    for x in (162..240).step_by(5) {
        c.rect(x, 212, r.random_range(1..4), 20, ink);
    }
    c.0
}

pub(crate) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let key = (Surface::PrintedPaper, PRINT_SLOT);
    if !selection.map_or_else(
        || {
            scene
                .objects
                .iter()
                .any(|o| o.kind == ObjectKind::FireExtinguisher)
        },
        |s| s.finishes.contains(&key),
    ) {
        return;
    }
    variants.insert(
        key,
        materials.add(StandardMaterial {
            base_color_texture: Some(images.add(texture(
                print(scene.material_seed()),
                256,
                MapType::Color,
            ))),
            perceptual_roughness: 0.52,
            ..default()
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{layout::IndoorLayout, objects::audit};
    #[test]
    fn extinguisher_print_is_demand_loaded_filtered_and_repeatable() {
        let mut scene =
            IndoorManifest::generate_with_humans(67, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        scene.objects.clear();
        let bake = |s: &IndoorManifest, sel: Option<&MaterialSelection>| {
            let (mut images, mut materials, mut variants) =
                (Assets::default(), Assets::default(), BTreeMap::new());
            install(s, &mut images, &mut materials, sel, &mut variants);
            assert_eq!(
                (images.len(), materials.len()),
                (variants.len(), variants.len())
            );
            let mat = materials.get(variants.get(&(Surface::PrintedPaper, PRINT_SLOT))?)?;
            let map = images
                .get(mat.base_color_texture.as_ref().unwrap())
                .unwrap();
            assert_eq!(mat.alpha_mode, AlphaMode::Opaque);
            assert_eq!(map.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
            assert_eq!(map.texture_descriptor.mip_level_count, 9);
            map.data.clone()
        };
        assert!(bake(&scene, None).is_none());
        scene
            .objects
            .push(audit::fixture(ObjectKind::FireExtinguisher, 12));
        let mut selection = MaterialSelection {
            surfaces: default(),
            finishes: default(),
            direct_surfaces: default(),
        };
        assert!(bake(&scene, Some(&selection)).is_none());
        selection.select_finish(Surface::PrintedPaper, PRINT_SLOT);
        assert_eq!(
            bake(&scene, None).unwrap(),
            bake(&scene, Some(&selection)).unwrap()
        );
        assert_ne!(print(2103), print(2104));
    }
}
