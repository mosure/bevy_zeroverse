//! Room-local storage for grid searches. Sixty-four cells span 17.92 m at
//! the routing pitch. This is a cache size, never a limit on room extent.
use super::{Band, Cell, STEPS};
use bevy::platform::collections::HashMap;

const SIDE: usize = 64;
const CELLS: usize = SIDE * SIDE;

#[derive(Clone, Copy)]
struct Tile {
    origin: Cell,
    edges: [Band; STEPS.len()],
}

impl Tile {
    fn empty(origin: Cell) -> Self {
        // Inverted bounds never match, including the first use of (0, 0).
        let unknown = Band {
            lo: f32::INFINITY,
            hi: f32::NEG_INFINITY,
            clear: false,
        };
        Self {
            origin,
            edges: [unknown; STEPS.len()],
        }
    }
}

/// Cache directed edges by origin. Cells separated by a multiple of SIDE
/// can evict each other, but both coordinates must match before reuse.
#[derive(Default)]
pub(super) struct Edges(Vec<Tile>);

impl Edges {
    pub(super) fn prepare(&mut self) {
        if self.0.is_empty() {
            self.0.resize(CELLS, Tile::empty((0, 0)));
        }
    }

    pub(super) fn at(&mut self, cell: Cell) -> &mut [Band; STEPS.len()] {
        let index = (cell.0 as usize % SIDE) * SIDE + (cell.1 as usize % SIDE);
        let tile = &mut self.0[index];
        if tile.origin != cell {
            *tile = Tile::empty(cell);
        }
        &mut tile.edges
    }
}

type Visit = (i32, Cell);

/// Costs and parents only live for one search. They must never be evicted
/// before path reconstruction, so keep overflow cells in a sparse map.
#[derive(Default)]
pub(super) struct Visits {
    near: Vec<Option<Visit>>,
    far: HashMap<Cell, Visit>,
    pub(super) len: usize,
}

impl Visits {
    pub(super) fn reset(&mut self) {
        self.near.clear();
        self.near.resize(CELLS, None);
        self.far.clear();
        self.len = 0;
    }

    fn index((x, z): Cell) -> Option<usize> {
        let x = x.wrapping_add((SIDE / 2) as i32) as usize;
        let z = z.wrapping_add((SIDE / 2) as i32) as usize;
        if x < SIDE && z < SIDE {
            Some(x * SIDE + z)
        } else {
            None
        }
    }

    pub(super) fn get(&self, cell: Cell) -> Option<Visit> {
        match Self::index(cell) {
            Some(i) => self.near[i],
            None => self.far.get(&cell).copied(),
        }
    }

    pub(super) fn insert(&mut self, cell: Cell, visit: Visit) {
        let old = match Self::index(cell) {
            Some(i) => self.near[i].replace(visit),
            None => self.far.insert(cell, visit),
        };
        self.len += usize::from(old.is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eviction_discards_every_direction_but_never_a_parent() {
        let mut edges = Edges::default();
        let mut visits = Visits::default();
        edges.prepare();
        visits.reset();
        assert_eq!(edges.0.len(), CELLS);
        assert!(std::mem::size_of::<Tile>() * CELLS <= 416 * 1024);
        let cells = [(0, 0), (64, 0), (0, -64), (0, 0), (-32, 31), (32, -33)];
        for (i, cell) in cells.into_iter().enumerate() {
            assert!(edges.at(cell).iter().all(|b| b.at(1.).is_none()));
            edges.at(cell).fill(Band::blocked());
            assert!(edges.at(cell).iter().all(|b| b.at(1.) == Some(false)));
            visits.insert(cell, (i as i32, cell));
        }
        assert_eq!(visits.len, 5);
        for (i, cell) in cells.into_iter().enumerate().skip(1) {
            assert_eq!(visits.get(cell), Some((i as i32, cell)));
        }
        visits.reset();
        assert!(cells.into_iter().all(|c| visits.get(c).is_none()));
        assert_eq!(visits.len, 0);
    }
}
