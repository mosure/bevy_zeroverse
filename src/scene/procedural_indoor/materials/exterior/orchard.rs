//! Foliage finishes. Each dye keeps the leaf's vein normals,
//! microstructure, two-sided shading and material classification. The
//! chlorophyll in the green sRGB map would mask most of the red pigment.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const AMBER: usize = 224;
const RUSSET: usize = 225;
pub(crate) const SILVER: usize = 226;
const CHARTREUSE: usize = 227;
pub(crate) const WINE: usize = 228;
pub(crate) const OAT: usize = 229;
pub(crate) const REED: usize = 230;
pub(crate) const GOLD: &str = "plant#finish224";
pub(crate) const COPPER: &str = "plant#finish225";
pub(crate) const SAGE: &str = "plant#finish226";
pub(crate) const LIME: &str = "plant#finish227";
pub(crate) const CLARET: &str = "plant#finish228";

pub(super) fn supports(surface: Surface, slot: usize) -> bool {
    matches!(slot, AMBER..=REED) && matches!(surface, Surface::Leaf | Surface::LeafLight)
}

pub(super) fn install(
    seed: u64,
    base: &[Handle<StandardMaterial>],
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    result: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    for slot in AMBER..=REED {
        let targets = [Surface::Leaf, Surface::LeafLight].map(|s| (s, slot));
        if used.is_some_and(|set| targets.iter().all(|key| !set.contains(key))) {
            continue;
        }
        let mut dye = stream(seed, u64::from_le_bytes(*b"LeafTint") + slot as u64);
        // Keep the spring tips related to the older shoots. Light, matte
        // sage and yellow-green new growth need different saturation ranges.
        let (h, l, s) = match slot {
            AMBER => (21.0..44.0, 0.29..0.42, 0.49..0.77),
            RUSSET => (-19.0..11.0, 0.205..0.32, 0.49..0.77),
            SILVER => (102.0..174.0, 0.35..0.53, 0.08..0.24),
            CHARTREUSE => (68.0..97.0, 0.29..0.44, 0.40..0.67),
            WINE => (324.0..358.0, 0.17..0.29, 0.32..0.55),
            // Straw and olive. The same stock supplies culms and panicles.
            OAT => (27.0..42.0, 0.35..0.53, 0.23..0.46),
            REED => (49.0..77.0, 0.24..0.39, 0.19..0.38),
            _ => unreachable!(),
        };
        let hue: f32 = dye.random_range(h);
        let light: f32 = dye.random_range(l);
        let saturation = dye.random_range(s);
        let shift = dye.random_range(7.0..17.0);
        for key in targets {
            if used.is_some_and(|s| !s.contains(&key)) {
                continue;
            }
            let mut mat = materials.get(&base[key.0 as usize]).unwrap().clone();
            let tip = f32::from(key.0 == Surface::LeafLight);
            mat.base_color = Color::hsl(
                (hue + tip * shift).rem_euclid(360.),
                saturation,
                light + tip * 0.10,
            );
            mat.base_color_texture = None;
            result.insert(key, materials.add(mat));
        }
    }
}

#[cfg(test)]
#[test]
fn courtyard_leaf_pigments_share_baked_structure_and_select_only_visible_stock() {
    let mut materials = Assets::<StandardMaterial>::default();
    let mut images = Assets::<Image>::default();
    let parent = materials.add(StandardMaterial {
        cull_mode: None,
        double_sided: true,
        base_color_texture: Some(images.add(Image::default())),
        normal_map_texture: Some(images.add(Image::default())),
        metallic_roughness_texture: Some(images.add(Image::default())),
        ..default()
    });
    let base = vec![parent.clone(); (Surface::LeafLight as usize).max(Surface::Leaf as usize) + 1];
    let mut selected = BTreeMap::new();
    let mut used = BTreeSet::new();
    install(53, &base, &mut materials, Some(&used), &mut selected);
    assert!(selected.is_empty());
    for (label, slot) in [
        (GOLD, AMBER),
        (COPPER, RUSSET),
        (SAGE, SILVER),
        (LIME, CHARTREUSE),
        (CLARET, WINE),
        ("vase#finish229", OAT),
        ("vase#finish230", REED),
    ] {
        assert_eq!(
            finish_slot(Surface::Leaf, &format!("{label}#exterior")),
            Some(slot)
        );
        assert!(!supports(Surface::Fabric, slot));
        used.insert((Surface::LeafLight, slot));
    }
    install(53, &base, &mut materials, Some(&used), &mut selected);
    assert_eq!(selected.len(), 7);
    let mut all = BTreeMap::new();
    install(53, &base, &mut materials, None, &mut all);
    assert_eq!(all.len(), 14);
    let source = materials.get(&parent).unwrap();
    for (key, handle) in &all {
        let mat = materials.get(handle).unwrap();
        assert!(mat.base_color_texture.is_none());
        assert_eq!(mat.normal_map_texture, source.normal_map_texture);
        assert_eq!(
            mat.metallic_roughness_texture,
            source.metallic_roughness_texture
        );
        assert!(mat.double_sided && mat.cull_mode.is_none() && mat.alpha_mode == AlphaMode::Opaque);
        let tip = materials
            .get(&selected[&(Surface::LeafLight, key.1)])
            .unwrap();
        assert_eq!(
            tip.base_color == mat.base_color,
            key.0 == Surface::LeafLight
        );
    }
    assert_eq!(images.len(), 3);
}
