//! A freestanding collection with shelving on both sides of one structural spine.
use super::*;
use crate::scene::procedural_indoor::materials::paper::jacket;
mod covers;
mod display;
mod folios;
mod shelving;
mod stock;
pub use display::{BookRest, FeaturedBook};
pub use folios::FlatFolio;
pub use shelving::ShelfFace;
pub(crate) use stock::{Book, Cell};
#[cfg(test)]
mod tests;

pub fn dimensions(seed: u64) -> Vec3 {
    let mut r = stream(seed, u64::from_le_bytes(*b"LibSizes"));
    Vec3::new(
        r.random_range(1.05..2.45),
        r.random_range(0.99..2.12),
        r.random_range(0.50..0.76),
    )
}

/// Clear floor depth in metres, measured outward from either shelf front.
pub fn browsing_depth_m(o: &IndoorObject) -> f32 {
    0.78 + (o.seed >> 48) as f32 / u16::MAX as f32 * 0.34
}

#[derive(Debug, serde::Serialize)]
pub struct Stack {
    pub bays: usize,
    pub levels: usize,
    pub open_ends: bool,
    pub frame: Surface,
    pub deck: Surface,
    pub board_m: f32,
    pub base_m: f32,
    pub fill: f32,
}

#[derive(Debug, serde::Serialize)]
pub struct StackInventory {
    pub shelf_faces: Vec<ShelfFace>,
    pub featured_books: Vec<FeaturedBook>,
    pub flat_folios: Vec<FlatFolio>,
}

impl StackInventory {
    /// Room print slots in the same order as `featured_books`. An unprinted
    /// legacy binding has no slot. The two aisles have independent selections.
    pub fn featured_jacket_slots(&self, version: u32) -> impl Iterator<Item = Option<usize>> + '_ {
        let mut covers = covers::Display::new();
        self.featured_books
            .iter()
            .map(move |b| covers.for_title(b, version))
    }
}

#[derive(Clone, Copy)]
struct Stocking {
    feature: Option<display::Selection>,
    folio_chance: Option<f64>,
}

impl Stocking {
    fn for_stack(o: &IndoorObject, version: u32) -> Self {
        let mut collection = stream(o.seed, u64::from_le_bytes(*b"ArtBooks"));
        Self {
            feature: display::Selection::for_stack(o, version),
            folio_chance: (version >= shelving::INTRODUCED && collection.random_bool(0.53))
                .then(|| collection.random_range(0.09..0.28)),
        }
    }

    fn fit(
        self,
        seed: u64,
        face: &ShelfFace,
        level: usize,
        cell: &mut Cell,
        emit: impl FnMut(FlatFolio),
    ) -> Option<FeaturedBook> {
        let featured = self
            .feature
            .and_then(|s| s.fit(seed, face.bay, level, cell));
        if let Some(chance) = self.folio_chance {
            folios::fit(seed, cell, face.bay, level, chance, emit);
        }
        featured
    }
}

impl Stack {
    pub fn sample(o: &IndoorObject) -> Self {
        Self::sample_at(o, super::super::super::layout::GENERATOR_VERSION)
    }

    pub fn sample_at(o: &IndoorObject, version: u32) -> Self {
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"LibFrame"),
        );
        let open_ends = r.random_bool(0.48);
        let mut stock = stream(o.seed, u64::from_le_bytes(*b"LibStock"));
        let mut stack = Self {
            bays: (o.size.x / r.random_range(0.66..0.96))
                .round()
                .clamp(1., 3.) as usize,
            levels: (o.size.y / r.random_range(0.31..0.42))
                .floor()
                .clamp(2., 6.) as usize,
            open_ends,
            frame: if open_ends {
                Surface::Metal
            } else {
                Surface::Wood
            },
            deck: if r.random_bool(if open_ends { 0.63 } else { 0.16 }) {
                Surface::Metal
            } else {
                Surface::Wood
            },
            board_m: r.random_range(0.018..0.032),
            base_m: r.random_range(0.06..0.14),
            fill: stock.random_range(0.48..0.91),
        };
        if version >= shelving::INTRODUCED {
            let mut finish = stream(
                o.finish_seed.unwrap_or(o.seed),
                u64::from_le_bytes(*b"RackSkin"),
            );
            if finish.random_bool(if open_ends { 0.28 } else { 0.35 }) {
                stack.frame = if open_ends {
                    Surface::Wood
                } else {
                    Surface::Metal
                };
            }
        }
        stack
    }

    /// Installed decks and the objects that claim shelf space before the spine-out runs.
    pub fn inventory(&self, o: &IndoorObject, version: u32) -> StackInventory {
        let shelf_faces = self.shelf_faces(o, version);
        let stocking = Stocking::for_stack(o, version);
        let mut featured_books = Vec::new();
        let mut flat_folios = Vec::new();
        for face in &shelf_faces {
            for j in 0..face.centers_m.len() - 1 {
                let mut cell = face.cell(self, o.size, j);
                if let Some(book) =
                    stocking.fit(o.seed, face, j, &mut cell, |f| flat_folios.push(f))
                {
                    featured_books.push(book);
                }
            }
        }
        StackInventory {
            shelf_faces,
            featured_books,
            flat_folios,
        }
    }

    /// Face-out titles and their stands in stack-local metres, reconstructed
    /// from an archived object and its room's generator version.
    pub fn featured_books(&self, o: &IndoorObject, version: u32) -> Vec<FeaturedBook> {
        if display::Selection::for_stack(o, version).is_none() {
            return Vec::new();
        }
        self.inventory(o, version).featured_books
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = Stack::sample_at(o, version);
    let faces = p.shelf_faces(o, version);
    let stocking = Stocking::for_stack(o, version);
    let mut displays = covers::Display::new();
    let s = o.size;
    let t = p.board_m;
    let l = o.kind.class_name();
    let mut cuts = TimberCuts::new(o.finish_seed.unwrap_or(o.seed), 0);
    let bay_width = (s.x - t) / p.bays as f32;
    let depth = (s.z - t) * 0.5;
    a.board(
        &mut cuts,
        (p.frame, l),
        Vec3::Y * (p.base_m * 0.5),
        Vec3::new(s.x - 2. * t, p.base_m, s.z * 0.76),
        0.002,
        GrainAxis::X,
    );
    for i in 0..=p.bays {
        let x = -s.x * 0.5 + t * 0.5 + i as f32 * bay_width;
        if p.open_ends {
            for sign in [-1., 1.] {
                let pos = Vec3::new(x, s.y * 0.5, sign * (s.z * 0.5 - t * 0.5));
                let size = Vec3::new(t, s.y, t);
                if p.frame.is_cut_timber() {
                    a.board(&mut cuts, (p.frame, l), pos, size, 0.002, GrainAxis::Y);
                } else {
                    a.box_part(p.frame, l, pos, size, 0.002);
                }
            }
        } else {
            a.board(
                &mut cuts,
                (p.frame, l),
                Vec3::new(x, s.y * 0.5, 0.),
                Vec3::new(t, s.y, s.z),
                0.002,
                GrainAxis::Y,
            );
        }
    }
    for i in 0..p.bays {
        let left = -s.x * 0.5 + t + i as f32 * bay_width;
        let width = bay_width - t;
        let x = left + width * 0.5;
        a.board(
            &mut cuts,
            (p.frame, l),
            Vec3::new(x, (s.y + p.base_m) * 0.5, 0.),
            Vec3::new(width, s.y - p.base_m, t),
            0.0015,
            GrainAxis::X,
        );
        for face in &faces[2 * i..2 * i + 2] {
            let z = f32::from(face.side) * (t + depth) * 0.5;
            let size = Vec3::new(width, t, depth);
            if version >= shelving::INTRODUCED {
                cuts.repeated_boards(
                    a.part(p.deck, l),
                    p.deck,
                    size,
                    0.0015,
                    GrainAxis::X,
                    face.centers_m.iter().map(|&y| Vec3::new(x, y, z)),
                );
            }
            for (j, &y) in face.centers_m.iter().enumerate() {
                if version < shelving::INTRODUCED {
                    a.board(
                        &mut cuts,
                        (p.deck, l),
                        Vec3::new(x, y, z),
                        size,
                        0.0015,
                        GrainAxis::X,
                    );
                }
                if j + 1 < face.centers_m.len() {
                    let mut cell = face.cell(&p, s, j);
                    if let Some(book) =
                        stocking.fit(o.seed, face, j, &mut cell, |f| f.build(a, version))
                    {
                        book.build(a, version, displays.for_title(&book, version));
                    }
                    cell.books(o.seed, cell.index(i, j), p.fill, version, |book| {
                        book.build(a, version)
                    });
                }
            }
        }
    }
}
