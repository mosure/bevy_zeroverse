//! One filtered edition per service and physical format in the room.
use super::*;
use crate::scene::procedural_indoor::objects::public::signage::menu::{
    MenuForm, MenuStand, FIRST_SLOT, VERSION,
};
use std::collections::BTreeMap;

pub(crate) fn supports(surface: Surface, slot: usize) -> bool {
    surface == Surface::PrintedPaper && MenuStand::from_slot(slot).is_some()
}

pub(crate) fn pixels(menu: MenuStand, seed: u64) -> Vec<u8> {
    let doc = menu.document(seed);
    let chalk = menu.form == MenuForm::FoldingChalkboard;
    let mut r = stream(seed, u64::from_le_bytes(*b"MenuType") ^ menu.slot() as u64);
    let (page, ink, accent) = if chalk {
        [
            ([34, 47, 42], [238, 235, 213], [247, 197, 126]),
            ([43, 43, 48], [243, 239, 225], [148, 214, 221]),
            ([35, 53, 55], [239, 234, 215], [238, 171, 158]),
        ][r.random_range(0..3)]
    } else {
        [
            ([245, 238, 215], [44, 43, 38], [119, 56, 36]),
            ([245, 245, 238], [36, 46, 58], [46, 93, 105]),
            ([233, 228, 215], [47, 43, 47], [90, 57, 91]),
            ([236, 233, 214], [48, 48, 40], [61, 87, 53]),
        ][r.random_range(0..4)]
    };
    let mut c = Canvas::new(page);
    if chalk {
        // Light chalk dust across the writing area. The full mip chain filters the grain.
        for _ in 0..1250 {
            let x = r.random_range(2..254);
            let y = r.random_range(2..254);
            c.rect(x, y, r.random_range(1..4), 1, page.map(|v| v + 6));
        }
    }
    let margin = r.random_range(12..24);
    let band = !chalk && r.random_bool(0.49);
    let heading = r.random_range(29..44);
    if band {
        c.rect(0, 0, 256, heading + 6, accent);
    }
    let mut text = |c: &mut Canvas, line: &str, x: i32, y: i32, w: i32, h: i32, stroke, color| {
        let ty = lettering::Type::on_sheet(line, w as f32, h as f32, menu.aspect(), stroke);
        let pos = Vec2::new(x as f32, y as f32);
        if chalk {
            ty.handwritten(c, line, pos, color, &mut r);
        } else {
            ty.draw(c, line, pos, false, color);
        }
    };
    text(
        &mut c,
        doc.title,
        margin,
        8,
        256 - 2 * margin,
        heading - 11,
        2,
        if band { page } else { ink },
    );
    if !band {
        c.rect(margin, heading + 4, 256 - 2 * margin, 2, accent);
    }
    let landscape = menu.form == MenuForm::LandscapePrint;
    for (i, (section, rows)) in doc.sections.iter().enumerate() {
        let (left, width, y, section_height, row_spacing) = if landscape {
            let column = (256 - 2 * margin - 12) / 2;
            (
                margin + i as i32 * (column + 12),
                column,
                heading + 24,
                15,
                47,
            )
        } else {
            (
                margin,
                256 - 2 * margin,
                heading + 16 + i as i32 * 99,
                12,
                21,
            )
        };
        text(&mut c, section, left, y, width, section_height, 1, accent);
        for (row, item) in rows.iter().enumerate() {
            let dy = y + section_height + 9 + row as i32 * row_spacing;
            let price = format!("{}.{:02}", item.price_cents / 100, item.price_cents % 100);
            if landscape {
                text(&mut c, item.name, left, dy, width, 15, 1, ink);
                text(&mut c, &price, left, dy + 17, width, 13, 1, accent);
            } else {
                let price_width = 49;
                text(
                    &mut c,
                    item.name,
                    left,
                    dy,
                    width - price_width - 7,
                    13,
                    1,
                    ink,
                );
                text(
                    &mut c,
                    &price,
                    left + width - price_width,
                    dy,
                    price_width,
                    13,
                    1,
                    ink,
                );
            }
        }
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
    if scene.generator_version < VERSION {
        return;
    }
    let surface = Surface::PrintedPaper;
    let mut needed = [false; 9];
    if let Some(s) = selection {
        for &(_, slot) in s
            .finishes
            .range((surface, FIRST_SLOT)..(surface, FIRST_SLOT + needed.len()))
        {
            needed[slot - FIRST_SLOT] = true;
        }
    } else {
        for o in &scene.objects {
            if let Some(menu) = MenuStand::for_object(o, scene.generator_version) {
                needed[menu.slot() - FIRST_SLOT] = true;
            }
        }
    }
    for (index, used) in needed.into_iter().enumerate() {
        if !used {
            continue;
        }
        let slot = FIRST_SLOT + index;
        let menu = MenuStand::from_slot(slot).expect("valid menu edition");
        let print = texture(pixels(menu, scene.material_seed()), 256, MapType::Color);
        variants.insert(
            (surface, slot),
            materials.add(StandardMaterial {
                base_color_texture: Some(images.add(print)),
                perceptual_roughness: if menu.form == MenuForm::FoldingChalkboard {
                    0.88
                } else {
                    0.70
                },
                reflectance: 0.31,
                ..default()
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, ObjectKind},
        objects::audit,
    };

    #[test]
    fn menu_stock_is_filtered_opaque_and_shared_only_for_demanded_editions() {
        let mut scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Cafe, 0.65, 0, 0.).unwrap();
        let menu = MenuStand::from_slot(FIRST_SLOT).unwrap();
        let mut o = audit::fixture(ObjectKind::InformationStand, 18);
        menu.identify(&mut o);
        scene.objects = vec![o.clone(), o];
        let run = |selection: Option<&MaterialSelection>| {
            let mut images = Assets::<Image>::default();
            let mut mats = Assets::<StandardMaterial>::default();
            let mut variants = BTreeMap::new();
            install(&scene, &mut images, &mut mats, selection, &mut variants);
            assert_eq!((images.len(), mats.len()), (variants.len(), variants.len()));
            variants
                .into_iter()
                .map(|(key, h)| {
                    let m = mats.get(&h).unwrap();
                    assert_eq!(m.alpha_mode, AlphaMode::Opaque);
                    assert!(m.emissive_texture.is_none() && m.metallic == 0.);
                    let im = images.get(m.base_color_texture.as_ref().unwrap()).unwrap();
                    assert_eq!(im.texture_descriptor.mip_level_count, 9);
                    let data = im.data.as_ref().unwrap();
                    assert!(data.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
                    (key, data.clone())
                })
                .collect::<BTreeMap<_, _>>()
        };
        let mut selection = MaterialSelection {
            surfaces: Default::default(),
            direct_surfaces: Default::default(),
            finishes: Default::default(),
        };
        assert!(run(Some(&selection)).is_empty());
        selection.select_finish(Surface::PrintedPaper, menu.slot());
        let filtered = run(Some(&selection));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered, run(None));
        for i in 0..9 {
            let edition = MenuStand::from_slot(FIRST_SLOT + i).unwrap();
            assert_ne!(pixels(edition, 12), pixels(edition, 13));
        }
    }
}
