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
mod tasks;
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
    fn for_sheet(note: &Pinup) -> Self {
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

    /// All monthly planners show the room's current month. Keep one copy
    /// on a board. Decide before selecting atlas pages so a partial upload
    /// and the full room always see the same printed matter.
    pub(crate) fn for_board(notes: &[Pinup], version: u32) -> Vec<Self> {
        let mut has_calendar = false;
        notes
            .iter()
            .map(|note| {
                let kind = Self::for_sheet(note);
                if kind != Self::MonthPlanner || version < pinups::ARRANGEMENT_VERSION {
                    return kind;
                }
                if !has_calendar {
                    has_calendar = true;
                    return kind;
                }
                if note.seed & 1 == 0 {
                    Self::EventPoster
                } else {
                    Self::Announcement
                }
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Edition {
    kind: Posting,
    topic: Option<copy::Topic>,
    task: Option<tasks::Task>,
    ink_top: i32,
}

/// A request for a later texture page must see the same choices as a full
/// bake. Reserve topics before filtering pages, without painting unused tiles.
fn editions(
    scene: &IndoorManifest,
    board: &IndoorObject,
    count: usize,
    notes: &[Pinup],
) -> Vec<Edition> {
    let style = pinups::Arrangement::for_board(board, count, scene.generator_version);
    let seed = board.seed ^ scene.material_seed();
    let mut next = copy::topics(scene.layout, stream(seed, u64::from_le_bytes(*b"BoardAds")));
    let mut plan = (style == pinups::Arrangement::TaskGroups).then(|| tasks::assignments(seed));
    Posting::for_board(notes, scene.generator_version)
        .into_iter()
        .zip(notes)
        .map(|(kind, note)| {
            let printed = matches!(
                kind,
                Posting::Announcement | Posting::EventPoster | Posting::WeeklyRota
            );
            Edition {
                kind,
                ink_top: if scene.generator_version >= pinups::PIN_STRIP_VERSION {
                    let height = (TILE - 2 * GUTTER) as f32;
                    (note.pin_strip_fraction() * height).ceil() as i32 + 2
                } else {
                    0
                },
                topic: (printed && scene.generator_version >= pinups::ARRANGEMENT_VERSION)
                    .then(&mut next),
                task: if kind == Posting::Reminder {
                    plan.as_mut().and_then(|draw| draw())
                } else {
                    None
                },
            }
        })
        .collect()
}

fn atlas(scene: &IndoorManifest, notes: &[Pinup], editions: &[Edition]) -> Image {
    debug_assert_eq!(notes.len(), editions.len());
    let mut c = Canvas::new([240, 237, 224]);
    let month = artwork::Month::for_room(scene.seed);
    for (i, (n, &edition)) in notes.iter().zip(editions).enumerate() {
        artwork::draw(
            &mut c,
            i,
            n,
            edition,
            scene.layout,
            scene.material_seed(),
            month,
        );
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
        let print = editions(scene, o, p.note_count, &sheets);
        for (page, (notes, tiles)) in sheets.chunks(TILES).zip(print.chunks(TILES)).enumerate() {
            let key = (paper, first + page);
            if sel.is_none_or(|s| s.finishes.contains(&key)) {
                variants.insert(
                    key,
                    mats.add(StandardMaterial {
                        base_color_texture: Some(images.add(atlas(scene, notes, tiles))),
                        perceptual_roughness: 0.88,
                        reflectance: 0.32,
                        ..default()
                    }),
                );
            }
        }
    }
}
