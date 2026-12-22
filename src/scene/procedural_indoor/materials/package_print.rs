//! Printed drink packaging, drawn aluminium ends and moulded closures. Product lots
//! share one mipmapped label per room. Ink and substrate keep distinct optical responses.
use super::*;
use crate::scene::procedural_indoor::{
    clutter::beverages,
    layout::{stream, IndoorObject, ObjectKind},
    preparation::AssetStore,
};
mod artwork;
pub(crate) mod drinks;
pub(crate) mod tickets;
use artwork::label_pixels;
use rand::Rng;
use std::collections::{BTreeMap, BTreeSet};

const FIRST: usize = 496;
const BACKED_LABELS: u32 = 506;
// Glass needs a two-sided film. Solid supermarket packaging keeps back
// face culling even when it carries exactly the same artwork.
const FILM: usize = 2510;
pub(crate) const STOCK_PRINT_VERSION: u32 = 558;
pub(crate) const LOTS: usize = 6;
pub(crate) fn bottle_film(lot: usize) -> usize {
    FILM + lot % LOTS
}
pub(crate) fn retail_finish(lot: usize) -> usize {
    FIRST + lot % LOTS
}
/// Bounded print runs shared across neighboring product facings.
pub(crate) fn retail_label(class: &str, lot: usize) -> String {
    format!("{class}#finish{}#uv_local", retail_finish(lot))
}
const CHILLED: usize = 2230;
pub(crate) fn chilled_finish(lot: usize) -> usize {
    CHILLED + lot % LOTS
}

fn chilled_print(s: Surface, i: usize) -> bool {
    (CHILLED..CHILLED + LOTS).contains(&i) && matches!(s, Surface::Paper | Surface::Plastic)
}
const ALLOY: usize = 504;
const CAP: usize = 505;
const SODA: usize = 508;
pub(crate) const ALUMINUM: &str = "drink_container#finish504";
pub(crate) const DRINK: &str = "drink_container#finish508";

#[derive(Clone, Copy)]
pub(crate) struct Print {
    bottle: bool,
    slot: usize,
}
impl Print {
    pub fn for_object(o: &IndoorObject) -> Self {
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"PackLot "),
        );
        Self {
            bottle: o.kind == ObjectKind::WaterBottle,
            slot: FIRST + r.random_range(0..LOTS),
        }
    }
    pub fn at_version(mut self, version: u32) -> Self {
        if self.bottle && version >= BACKED_LABELS {
            self.slot = bottle_film(self.slot - FIRST);
        }
        self
    }

    pub fn surface(self) -> Surface {
        if self.bottle {
            Surface::Plastic
        } else {
            Surface::Metal
        }
    }
    pub fn label(self) -> String {
        format!("drink_container#finish{}#uv_local", self.slot)
    }
}
fn cap_slot(o: &IndoorObject) -> usize {
    CAP + stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"CapDye  "),
    )
    .random_range(0..3)
}
pub(crate) fn cap(o: &IndoorObject) -> &'static str {
    [
        "drink_container#finish505",
        "drink_container#finish506",
        "drink_container#finish507",
    ][cap_slot(o) - CAP]
}
pub(super) fn supports(s: Surface, i: usize) -> bool {
    ((FIRST..FIRST + LOTS).contains(&i)
        && matches!(s, Surface::Metal | Surface::Plastic | Surface::Paper))
        || (s == Surface::Plastic && (FILM..FILM + LOTS).contains(&i))
        || chilled_print(s, i)
        || (s == Surface::Paper && i == tickets::FINISH)
        || (s == Surface::Plastic && i == drinks::FINISH)
        || (s == Surface::Drink && drinks::juice_color(i).is_some())
        || (s == Surface::Metal && i == ALLOY)
        || (s == Surface::Drink && i == SODA)
        || (s == Surface::Plastic && (CAP..CAP + 3).contains(&i))
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let keys: BTreeSet<_> = if let Some(s) = selection {
        s.finishes
            .iter()
            .filter(|&&(s, i)| supports(s, i))
            .copied()
            .collect()
    } else {
        let mut keys = BTreeSet::new();
        for o in scene
            .objects
            .iter()
            .filter(|o| matches!(o.kind, ObjectKind::SodaCan | ObjectKind::WaterBottle))
        {
            let printed = if o.kind == ObjectKind::SodaCan {
                let p = beverages::can::parameters(o);
                keys.insert((Surface::Metal, ALLOY));
                if p.opened && p.end.fill_fraction.is_some() {
                    keys.insert((Surface::Drink, SODA));
                }
                !p.bare
            } else {
                keys.insert((Surface::Plastic, cap_slot(o)));
                beverages::parameters(o).style < 2
            };
            if printed {
                let p = Print::for_object(o).at_version(scene.generator_version);
                keys.insert((p.surface(), p.slot));
            }
        }
        for o in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::GroceryDisplay && o.size.y >= 1.15)
        {
            if tickets::used(o, scene.generator_version) {
                keys.insert((Surface::Paper, tickets::FINISH));
            }
            keys.extend(
                crate::scene::procedural_indoor::objects::public::retail::print_finishes(
                    o,
                    scene.generator_version,
                ),
            );
        }
        use crate::scene::procedural_indoor::objects::{containers::bins, public::dispenser};
        if scene.generator_version >= STOCK_PRINT_VERSION {
            // Unfiltered catalogue views have no part list. Ask the same shelf
            // recipes for their actual lots. Normal capture uses the keys above.
            for o in &scene.objects {
                crate::scene::procedural_indoor::objects::kitchen::contents::visit_prints(
                    o,
                    scene.generator_version,
                    |key| {
                        keys.insert(key);
                    },
                );
            }
        }
        if scene.generator_version >= dispenser::VERSION {
            for o in scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::DrinkDispenser)
            {
                keys.insert((Surface::Plastic, drinks::FINISH));
                keys.extend(dispenser::juices(o).map(|slot| (Surface::Drink, slot)));
            }
        }
        if scene.generator_version >= bins::CONTENTS_VERSION
            && !keys.contains(&(Surface::Metal, ALLOY))
            && scene
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::TrashCan)
                .any(|o| {
                    bins::parameters(o)
                        .contents
                        .iter()
                        .any(|c| c.kind == bins::DiscardKind::CrushedCan)
                })
        {
            keys.insert((Surface::Metal, ALLOY));
        }
        keys
    };
    for (s, slot) in keys {
        // A single opaque film replaces the wall on the labelled band.
        // Its inside is visible through the shoulder, even in through-glass
        // annotations. Reuse the same dye lot and its uploaded texture.
        let film = s == Surface::Plastic && (FILM..FILM + LOTS).contains(&slot);
        let i = if film { FIRST + slot - FILM } else { slot };
        let stock = if film {
            variants
                .get(&(s, i))
                .and_then(|h| materials.get(h))
                .cloned()
        } else {
            None
        };
        let mut r = stream(
            scene.material_seed(),
            u64::from_le_bytes(*b"PackCoat") ^ (s as u64).rotate_left(20) ^ i as u64,
        );
        let chilled = chilled_print(s, i);
        let mut mat = if let Some(m) = stock {
            m
        } else if (FIRST..FIRST + LOTS).contains(&i)
            || chilled
            || matches!(i, tickets::FINISH | drinks::FINISH)
        {
            let pixels = if i == tickets::FINISH {
                tickets::pixels(&mut r)
            } else if i == drinks::FINISH {
                drinks::pixels(&mut r)
            } else {
                label_pixels(&mut r, s, chilled)
            };
            let mut texture = mip_image(pixels, 256, MapType::Color);
            if let ImageSampler::Descriptor(sampler) = &mut texture.sampler {
                sampler.address_mode_v = ImageAddressMode::ClampToEdge;
            }
            StandardMaterial {
                base_color_texture: Some(images.add(texture)),
                perceptual_roughness: r.random_range(match s {
                    Surface::Paper => 0.57..0.84,
                    Surface::Plastic => 0.37..0.64,
                    _ => 0.27..0.50,
                }),
                clearcoat: if s == Surface::Paper {
                    r.random_range(0.02..0.11)
                } else {
                    r.random_range(0.16..0.43)
                },
                clearcoat_perceptual_roughness: r.random_range(0.19..0.43),
                ..default()
            }
        } else {
            let (color, roughness, metallic) = match (s, i) {
                (Surface::Metal, ALLOY) => (
                    Color::srgb(0.88, 0.89, 0.90),
                    r.random_range(0.25..0.43),
                    0.97,
                ),
                (Surface::Drink, SODA) => {
                    let rgb = [
                        [0.16, 0.072, 0.032],
                        [0.33, 0.15, 0.043],
                        [0.52, 0.34, 0.11],
                        [0.29, 0.15, 0.18],
                    ][r.random_range(0..4)];
                    (
                        Color::srgb(rgb[0], rgb[1], rgb[2]),
                        r.random_range(0.10..0.20),
                        0.,
                    )
                }
                (Surface::Drink, slot) => {
                    let [red, green, blue] =
                        drinks::juice_color(slot).expect("registered juice slot");
                    (
                        Color::srgb_u8(red, green, blue),
                        r.random_range(0.10..0.23),
                        0.,
                    )
                }
                (_, CAP) => (
                    Color::hsl(r.random_range(0.0..360.), 0.09, r.random_range(0.74..0.93)),
                    r.random_range(0.44..0.66),
                    0.,
                ),
                (_, 506) => (
                    Color::hsl(r.random_range(0.0..360.), 0.15, r.random_range(0.10..0.24)),
                    r.random_range(0.47..0.68),
                    0.,
                ),
                _ => (
                    Color::hsl(
                        r.random_range(0.0..360.),
                        r.random_range(0.50..0.77),
                        r.random_range(0.29..0.52),
                    ),
                    r.random_range(0.42..0.61),
                    0.,
                ),
            };
            StandardMaterial {
                base_color: color,
                perceptual_roughness: roughness,
                metallic,
                ..default()
            }
        };
        if film {
            mat.cull_mode = None;
            mat.double_sided = true;
        }
        variants.insert((s, slot), materials.add(mat));
    }
}

#[cfg(test)]
mod tests;
