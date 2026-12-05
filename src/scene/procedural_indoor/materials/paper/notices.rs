//! Printed postings share one opaque, filtered atlas per four physical sheets.
//! Each tile follows its own paper seed and actual aspect, including the curl.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorObject, ObjectKind},
    objects::equipment::{
        self,
        pinups::{self, Pinup},
    },
};
use std::collections::BTreeMap;

mod artwork;
mod copy;
#[cfg(test)]
mod tests;

pub(crate) const VERSION: u32 = 363;
pub(crate) const TILES: usize = 4;
const FIRST: usize = 1 << 20;
// Room object IDs are stable across the mesh, material and annotation builders.
const PAGES: usize = pinups::MAX_POSTINGS.div_ceil(TILES);
const END: usize = 1 << 31;
const TILE: i32 = 128;
const GUTTER: i32 = 4;

pub(crate) fn supports(s: Surface, slot: usize) -> bool {
    s == Surface::PrintedPaper && (FIRST..END).contains(&slot)
}
pub(crate) fn slot(o: &IndoorObject, page: usize) -> usize {
    // Every real manifest index fits in this range, also on WASM32. Catalog callers
    // may supply arbitrary instance IDs when constructing standalone objects.
    FIRST + (o.id % ((END - FIRST) / PAGES)) * PAGES + page
}
fn tile_origin(tile: usize) -> [i32; 2] {
    [tile as i32 % 2 * TILE, tile as i32 / 2 * TILE]
}
pub(crate) fn uv(tile: usize, unit: Vec2) -> [f32; 2] {
    let origin = Vec2::from_array(tile_origin(tile).map(|n| n as f32));
    ((origin + Vec2::splat(GUTTER as f32) + unit * (TILE - 2 * GUTTER) as f32) / 256.).to_array()
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, serde::Serialize)]
pub(crate) enum Posting {
    Reminder,
    Announcement,
    EventPoster,
    WeeklyRota,
    MonthPlanner,
}

impl Posting {
    pub(crate) fn for_sheet(note: &Pinup) -> Self {
        let mut r = stream(note.seed, u64::from_le_bytes(*b"PrintJob"));
        let small = note.size.min_element() < 0.113 || note.size.element_product() < 0.020;
        let n = r.random_range(0..100);
        if small {
            return if n < 78 {
                Self::Reminder
            } else {
                Self::Announcement
            };
        }
        match n {
            0..=8 => Self::Reminder,
            9..=32 => Self::Announcement,
            33..=62 => Self::EventPoster,
            63..=80 => Self::WeeklyRota,
            _ => Self::MonthPlanner,
        }
    }
}

fn atlas(scene: &IndoorManifest, notes: &[Pinup]) -> Image {
    let mut c = Canvas::new([240, 237, 224]);
    let month = artwork::Month::for_room(scene.seed);
    for (i, n) in notes.iter().enumerate() {
        artwork::draw(&mut c, i, n, scene.layout, scene.material_seed(), month);
    }
    texture(c.0, 256, MapType::Color)
}

pub(crate) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    mats: &mut impl AssetStore<StandardMaterial>,
    sel: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let paper = Surface::PrintedPaper;
    let wanted = |start, end| {
        sel.is_none_or(|s| {
            s.finishes
                .range((paper, start)..(paper, end))
                .next()
                .is_some()
        })
    };
    if scene.generator_version < VERSION || !wanted(FIRST, END) {
        return;
    }
    for o in scene
        .objects
        .iter()
        .filter(|o| o.kind == ObjectKind::NoticeBoard)
    {
        let first = slot(o, 0);
        if !wanted(first, first + PAGES) {
            continue;
        }
        let p = equipment::parameters_at(o, scene.generator_version);
        let sheets = pinups::placements_at(o, &p, scene.generator_version);
        for (page, notes) in sheets.chunks(TILES).enumerate() {
            let key = (paper, first + page);
            if sel.is_none_or(|s| s.finishes.contains(&key)) {
                variants.insert(
                    key,
                    mats.add(StandardMaterial {
                        base_color_texture: Some(images.add(atlas(scene, notes))),
                        perceptual_roughness: 0.88,
                        reflectance: 0.32,
                        ..default()
                    }),
                );
            }
        }
    }
}
