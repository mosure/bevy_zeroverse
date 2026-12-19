//! Dyed polypropylene and lacquered parts share the room's molded-polymer
//! relief and roughness maps. A coating is independent of architectural
//! paint and wall coverings, even for products described as "accent".
use super::*;
use crate::scene::procedural_indoor::{layout::stream, preparation::AssetStore};
use rand::Rng;
use std::collections::BTreeMap;

const FIRST: usize = 1072;
const COLORS: usize = 6;
const PRODUCT: usize = FIRST + COLORS;
const END: usize = PRODUCT + 2 * variants::COUNT;
pub(crate) const VERSION: u32 = 498;

pub(crate) fn product_slot(base: Surface, lot: u64) -> Option<usize> {
    let offset = match base {
        Surface::Paint => 0,
        Surface::Accent => variants::COUNT,
        _ => return None,
    };
    Some(PRODUCT + offset + variants::slot(lot))
}

/// A run of moulded chairs or laminated storage can share a batch of
/// coloured resin. Keep the ordinary neutral bias for electronics, controls
/// and contents, including objects built into a shelf or workstation.
pub(crate) fn part_slot(
    o: &crate::scene::procedural_indoor::layout::IndoorObject,
    base: Surface,
    label: &str,
    version: u32,
) -> Option<usize> {
    use crate::scene::procedural_indoor::{layout::ObjectKind::*, objects};
    if version < VERSION {
        return None;
    }
    let lot = o.finish_seed.unwrap_or(o.seed);
    if base != Surface::Plastic {
        return product_slot(base, lot);
    }
    let chance = match o.kind {
        Chair if o.variant % objects::chairs::FAMILIES == 4 => 0.48,
        Locker => 0.41,
        Cabinet | Bookcase | LibraryStack | DrawerUnit => 0.29,
        WallShelf | Bench | SideTable => 0.22,
        _ => return None,
    };
    if objects::part_label(label) != o.kind.class_name() {
        return None;
    }
    let mut r = stream(lot, u64::from_le_bytes(*b"ResinLot"));
    if !r.random_bool(chance) {
        return None;
    }
    product_slot(Surface::Accent, r.random())
}

fn lacquer(seed: u64, slot: usize) -> (f32, f32, f32) {
    let mut r = stream(seed, u64::from_le_bytes(*b"LacqTint") ^ slot as u64);
    let chromatic = slot >= PRODUCT + variants::COUNT;
    if chromatic {
        let hue = if r.random_bool(0.55) {
            r.random_range(0.0..360.)
        } else {
            let base = [8., 39., 170., 207., 245., 337.][r.random_range(0..6)];
            (base + r.random_range(-22.0_f32..19.)).rem_euclid(360.)
        };
        (hue, r.random_range(0.32..0.81), r.random_range(0.23..0.63))
    } else {
        let warm = r.random_bool(0.57);
        let hue = if warm {
            r.random_range(18.0..60.)
        } else {
            r.random_range(151.0..239.)
        };
        let tone = if r.random_bool(0.58) {
            r.random_range(0.62..0.92)
        } else {
            r.random_range(0.115..0.56)
        };
        (hue, r.random_range(0.025..0.19), tone)
    }
}

pub(crate) fn sample_slot(r: &mut impl Rng) -> usize {
    FIRST + r.random_range(0..COLORS)
}
pub(super) fn parent(surface: Surface, slot: usize) -> Option<usize> {
    (surface == Surface::Plastic && (FIRST..END).contains(&slot)).then_some(0)
}
fn resin(stock: &StandardMaterial, seed: u64, slot: usize) -> StandardMaterial {
    let mut r = stream(seed, u64::from_le_bytes(*b"BasketPP") ^ slot as u64);
    let (h, s, l) = match slot - FIRST {
        0 => (
            r.random_range(-12_f32..14.).rem_euclid(360.),
            r.random_range(0.60..0.83),
            r.random_range(0.32..0.49),
        ),
        1 => (
            r.random_range(198.0..235.),
            r.random_range(0.54..0.82),
            r.random_range(0.29..0.47),
        ),
        2 => (
            r.random_range(124.0..172.),
            r.random_range(0.38..0.72),
            r.random_range(0.22..0.39),
        ),
        3 => (
            r.random_range(18.0..53.),
            r.random_range(0.68..0.91),
            r.random_range(0.44..0.60),
        ),
        4 => (
            r.random_range(152.0..238.),
            r.random_range(0.03..0.15),
            r.random_range(0.09..0.24),
        ),
        5 => (
            r.random_range(30.0..220.),
            r.random_range(0.035..0.16),
            r.random_range(0.60..0.84),
        ),
        _ => lacquer(seed, slot),
    };
    let mut m = stock.clone();
    m.base_color = Color::hsl(h, s, l);
    m.base_color_texture = None;
    m.metallic = 0.;
    m.perceptual_roughness = r.random_range(0.38..0.60);
    m
}
pub(super) fn install(
    scene: &IndoorManifest,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    use crate::scene::procedural_indoor::{
        layout::ObjectKind,
        objects::public::{baskets, retail},
    };
    if scene.generator_version < baskets::VERSION {
        return;
    }
    let mut add = |slot: usize| {
        let key = (Surface::Plastic, slot);
        if !variants.contains_key(&key) {
            let stock = materials
                .get(&variants[&(Surface::Plastic, 0)])
                .expect("prepared molded stock");
            let m = resin(stock, scene.material_seed(), slot);
            variants.insert(key, materials.add(m));
        }
    };
    if let Some(s) = selection {
        for &(_, slot) in s
            .finishes
            .range((Surface::Plastic, FIRST)..(Surface::Plastic, END))
        {
            add(slot)
        }
    } else {
        // Without mesh selection the caller may bind arbitrary product lots
        // later. These are light handles sharing the reference normal and ORM.
        if scene.generator_version >= VERSION {
            for slot in PRODUCT..END {
                add(slot);
            }
        }
        for o in &scene.objects {
            match o.kind {
                ObjectKind::BasketStack => {
                    let p = baskets::BasketStack::for_object(o);
                    if p.shell == baskets::BasketShell::Molded || p.coated_wire {
                        add(p.dye_slot);
                    }
                }
                ObjectKind::GroceryDisplay
                    if scene.generator_version >= retail::PRODUCE_VERSION && o.size.y < 1.15 =>
                {
                    // Eager material callers need the same dye as selective preparation.
                    // One stock per stand, with shared relief and no new texture synthesis.
                    add(retail::produce_resin(o));
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moulded_furniture_uses_the_installed_finish_lot_without_changing_hardware_or_archive_meshes()
    {
        use crate::scene::procedural_indoor::{
            layout::ObjectKind::*,
            materials::finish_slot,
            objects::{audit, build_object_at_version},
        };
        let mut seen = 0;
        for kind in [
            Chair,
            Locker,
            Cabinet,
            Bookcase,
            LibraryStack,
            DrawerUnit,
            WallShelf,
            Bench,
            SideTable,
        ] {
            let mut o = audit::fixture(kind, 0);
            if kind == Chair {
                o.variant = 4;
            }
            let label = kind.class_name();
            let mut n = 0;
            for lot in 0..192 {
                o.finish_seed = Some(lot);
                let slot = part_slot(&o, Surface::Plastic, label, VERSION);
                o.seed = o.seed.wrapping_add(1);
                assert_eq!(slot, part_slot(&o, Surface::Plastic, label, VERSION));
                for (base, part, v) in [
                    (Surface::Plastic, "cabinet_hardware", VERSION),
                    (Surface::Plastic, "book", VERSION),
                    (Surface::Wood, label, VERSION),
                    (Surface::Plastic, label, VERSION - 1),
                ] {
                    assert_eq!(part_slot(&o, base, part, v), None);
                }
                if let Some(expected) = slot {
                    assert!(parent(Surface::Plastic, expected).is_some());
                    n += 1;
                    if n > 7 {
                        continue;
                    }
                    let before = build_object_at_version(&o, None, VERSION - 1);
                    let after = build_object_at_version(&o, None, VERSION);
                    for ((s, key), g) in &after.parts {
                        if *s != Surface::Plastic || finish_slot(*s, key) != Some(expected) {
                            continue;
                        }
                        let (name, _) = key.rsplit_once("#finish").unwrap();
                        let original = variants::object_slot(*s, o.seed, o.finish_seed);
                        let h = &before.parts[&(*s, format!("{name}#finish{original}"))];
                        assert_eq!(g.positions, h.positions);
                        assert_eq!(g.indices, h.indices);
                        seen += 1;
                    }
                }
            }
            assert!((16..125).contains(&n), "{kind:?} changed {n} of 192 lots");
        }
        for kind in [Laptop, Monitor, Keyboard, SecurityCamera, Phone] {
            let o = audit::fixture(kind, 3251);
            assert!(part_slot(&o, Surface::Plastic, kind.class_name(), VERSION).is_none());
        }
        assert!(seen > 5);
    }

    #[test]
    fn paint_and_lacquer_use_distinct_lots_and_independent_relief_from_wallpaper() {
        let stock = StandardMaterial {
            base_color_texture: Some(Handle::default()),
            normal_map_texture: Some(Handle::default()),
            metallic_roughness_texture: Some(Handle::default()),
            ..default()
        };
        let mut lots = std::collections::BTreeSet::new();
        for lot in 0..128 {
            for role in [Surface::Paint, Surface::Accent] {
                let slot = product_slot(role, lot).unwrap();
                assert_eq!(slot, product_slot(role, lot).unwrap());
                assert_eq!(parent(Surface::Plastic, slot), Some(0));
                assert_eq!(parent(Surface::Metal, slot), None);
                assert_eq!(slot >= PRODUCT + variants::COUNT, role == Surface::Accent);
                let m = resin(&stock, 17438, slot);
                assert!(m.base_color_texture.is_none());
                assert_eq!(m.metallic, 0.);
                assert_eq!(m.normal_map_texture, stock.normal_map_texture);
                assert_eq!(
                    m.metallic_roughness_texture,
                    stock.metallic_roughness_texture
                );
                assert!(super::super::registered_finish(Surface::Plastic, slot));
                lots.insert(m.base_color.to_srgba().to_u8_array());
            }
        }
        assert_eq!(lots.len(), 2 * variants::COUNT);
        assert!(product_slot(Surface::Wood, 0).is_none());
    }
    #[test]
    fn products_keep_pre_coating_archives_and_geometry() {
        use crate::scene::procedural_indoor::objects::{
            audit, build_object_at_version, ObjectKind,
        };
        let mut colored = 0;
        let mut neutral = 0;
        for i in 0..96 {
            let mut o = audit::fixture(ObjectKind::ReceptionDesk, i);
            o.finish_seed = Some(i);
            let before = build_object_at_version(&o, None, VERSION - 1);
            let after = build_object_at_version(&o, None, VERSION);
            let points = |a: &crate::scene::procedural_indoor::objects::Assembly| {
                let mut p = a
                    .parts
                    .values()
                    .flat_map(|g| g.positions.iter().map(|v| v.map(f32::to_bits)))
                    .collect::<Vec<_>>();
                p.sort_unstable();
                p
            };
            assert_eq!(points(&before), points(&after));
            for (s, l) in before.parts.keys() {
                if let Some(new) = product_slot(*s, i) {
                    let name = format!("{l}#finish{new}");
                    assert!(after.parts.contains_key(&(Surface::Plastic, name)));
                    colored += usize::from(*s == Surface::Accent);
                    neutral += usize::from(*s == Surface::Paint);
                }
            }
        }
        assert!(colored > 10 && neutral > 10);
    }
    #[test]
    fn basket_pigments_share_stock_relief_and_remain_dielectric() {
        let stock = StandardMaterial {
            normal_map_texture: Some(Handle::default()),
            metallic_roughness_texture: Some(Handle::default()),
            ..default()
        };
        let mut colors = std::collections::BTreeSet::new();
        for slot in FIRST..FIRST + COLORS {
            let m = resin(&stock, 412, slot);
            assert!(super::super::registered_finish(Surface::Plastic, slot));
            assert_eq!(m.normal_map_texture, stock.normal_map_texture);
            assert_eq!(
                m.metallic_roughness_texture,
                stock.metallic_roughness_texture
            );
            assert_eq!(m.metallic, 0.);
            colors.insert(m.base_color.to_srgba().to_u8_array());
        }
        assert_eq!(colors.len(), COLORS);
    }
}
