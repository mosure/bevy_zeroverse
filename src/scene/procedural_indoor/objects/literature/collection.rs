//! Coordinate bindings across objects that share a physical support.
//! Retain the small room atlas. Series and file labels stay local to each
//! holder, while an unrelated stack can draw the remaining titles first.
use super::{parameters_at, Assembly, IndoorObject, ObjectKind, Surface};
use crate::scene::procedural_indoor::{
    materials::paper::jacket::{BookRun, BOOK_EDITIONS, FIRST},
    objects::storage::bookcase::shelf_set::{installed, ShelfSet},
};

pub(crate) const VERSION: u32 = 569;
pub(crate) const FIXED_TITLES: u32 = 575;

// The low twelve bits encode format, holder, file stock and copy count.
// Record prior ink in the product itself: a detached object, its audit
// descriptor and the room mesh must resolve the same jacket slots.
const OFFSET: u32 = 12;
const _: () = assert!(BOOK_EDITIONS == u8::BITS as usize);

pub(crate) fn prints(o: &IndoorObject) -> BookRun {
    BookRun::after((o.variant >> OFFSET) as u8)
}

fn defer(o: &mut IndoorObject, used: u8) {
    o.variant = (o.variant & !(0xff << OFFSET)) | (u32::from(used) << OFFSET);
}

fn covers(o: &IndoorObject, version: u32) -> u8 {
    let add = |mask, slot: usize| mask | (1 << (slot - FIRST));
    if installed(o, version) {
        ShelfSet::sample(o).printed().fold(0, add)
    } else {
        parameters_at(o, version)
            .volumes(o, version)
            .filter_map(|v| v.print)
            .fold(0, add)
    }
}

pub(crate) fn arrange(objects: &mut [IndoorObject], version: u32) {
    if version < VERSION {
        return;
    }
    let mut books = Vec::new();
    for (id, o) in objects.iter_mut().enumerate() {
        if o.kind == ObjectKind::Books {
            defer(o, 0);
            if let Some(support) = o.support {
                books.push((support, o.seed, id));
            }
        }
    }
    // Seed order gives neither the leftmost nor the earliest placed
    // group first choice. A different support cannot shift this stream.
    books.sort_unstable();
    for row in books
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|row| row.len() > 1)
    {
        let mut used = 0u8;
        for (i, &(_, _, id)) in row.iter().enumerate() {
            let o = &mut objects[id];
            defer(o, used);
            // Only resolve preceding groups on shared decks. No mesh or
            // print texture is built here.
            if i + 1 < row.len() && used != u8::MAX {
                used |= covers(o, version);
            }
        }
    }
}

/// An occasional table's lower shelf is filled after seating. Reserve the
/// titles in product order, before testing access through the occupied space.
/// A blocked stack cannot change the cover on a later stack or on the table.
#[derive(Default)]
pub(crate) struct LowerShelf {
    used: Option<u8>,
}

impl LowerShelf {
    pub(crate) fn reserve(
        &mut self,
        objects: &[IndoorObject],
        item: &mut IndoorObject,
        version: u32,
        more_slots: bool,
    ) {
        if version < FIXED_TITLES || item.kind != ObjectKind::Books {
            return;
        }
        // Only inspect the top if this deck actually requests books. The
        // first proposal precedes every lower-shelf item on this support.
        let used = self.used.get_or_insert_with(|| {
            objects
                .iter()
                .filter(|o| o.kind == ObjectKind::Books && o.support == item.support)
                .fold(0, |mask, o| mask | covers(o, version))
        });
        defer(item, *used);
        if more_slots && *used != u8::MAX {
            *used |= covers(item, version);
        }
    }
}

pub(in crate::scene::procedural_indoor::objects) fn order_moving_parts(a: &mut Assembly) {
    for joint in &mut a.joints {
        // Each printed volume has a separate jacket, batched by ink.
        // Swept boxes are compacted in joint order. Visit the jackets from
        // bottom to top so a neighbour's print choice cannot affect which
        // volumes share a collision box. Rendering keeps its material keys.
        // A face-down book and the next face-up book can have the same
        // first vertex height at the shared contact. Use the lower board.
        let height = |key: &(Surface, String)| {
            a.parts[key]
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
        };
        joint.parts.sort_unstable_by(|l, r| {
            if l.0 == Surface::PrintedPaper && r.0 == Surface::PrintedPaper {
                height(l).total_cmp(&height(r))
            } else {
                l.cmp(r)
            }
        });
    }
}

#[cfg(test)]
mod tests;
