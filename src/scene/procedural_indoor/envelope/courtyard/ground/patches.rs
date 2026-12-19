//! An inserted path or a table apron can isolate a tiny piece of turf.
//! Decide the finish for a connected area, never for one tessellation strip.
//! All internal edges of the field partition run along X or Z. The sloped
//! sides are the outline itself and meet paving.
use super::*;
use crate::scene::procedural_indoor::envelope::polygon;

#[derive(Clone, Copy)]
struct Edge {
    axis: usize,
    line: f32,
    lo: f32,
    hi: f32,
    tile: usize,
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

/// Preserve partial joins at T junctions. A corner touch is not a join.
fn islands(tiles: &[[Vec2; 4]]) -> Vec<usize> {
    let mut parents: Vec<_> = (0..tiles.len()).collect();
    let mut edges = Vec::with_capacity(tiles.len() * 3);
    for (tile, points) in tiles.iter().enumerate() {
        for (a, b) in polygon::edges(points) {
            let axis = usize::from(a.x != b.x);
            if a[axis] == b[axis] && a != b {
                edges.push(Edge {
                    axis,
                    line: a[axis],
                    lo: a[1 - axis].min(b[1 - axis]),
                    hi: a[1 - axis].max(b[1 - axis]),
                    tile,
                });
            }
        }
    }
    edges.sort_unstable_by(|a, b| {
        a.axis
            .cmp(&b.axis)
            .then(a.line.total_cmp(&b.line))
            .then(a.lo.total_cmp(&b.lo))
    });
    let mut run: Option<Edge> = None;
    for edge in edges {
        if let Some(last) = run {
            if last.axis == edge.axis && last.line == edge.line && last.hi > edge.lo {
                let prev = root(&mut parents, last.tile);
                let next = root(&mut parents, edge.tile);
                parents[next] = prev;
                if last.hi >= edge.hi {
                    continue;
                }
            }
        }
        run = Some(edge);
    }
    for i in 0..parents.len() {
        parents[i] = root(&mut parents, i);
    }
    parents
}

pub(super) fn finish(tiles: Vec<[Vec2; 4]>, cover: Cover, mut emit: impl FnMut([Vec2; 4], bool)) {
    if tiles.is_empty() {
        return;
    }
    let ids = islands(&tiles);
    let mut area = vec![0.; tiles.len()];
    for (i, tile) in ids.iter().zip(&tiles) {
        area[*i] += polygon::area(tile).abs();
    }
    // Roughly a wheelbarrow-width patch of turf, less for stone insets.
    let min = if matches!(cover, Cover::Lawn | Cover::DryGrass) {
        0.78
    } else {
        0.50
    };
    for (i, tile) in ids.iter().zip(tiles) {
        emit(tile, area[*i] >= min);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn quad(x: f32, z: f32, w: f32, d: f32) -> [Vec2; 4] {
        outline::corners(Rect::from_corners(Vec2::new(x, z), Vec2::new(x + w, z + d)))
    }
    #[test]
    fn patio_paths_keep_linked_parts_and_pave_disconnected_slivers() {
        // First three meet at a T. Fourth only meets at a corner. The
        // last pair meets along a long side, separated by a narrow path.
        let tiles = vec![
            quad(0., 0., 0.46, 1.),
            quad(0.46, 0., 0.54, 0.5),
            quad(0.46, 0.5, 0.54, 0.5),
            quad(1., 1., 0.20, 0.21),
            quad(1.001, 0., 1., 0.35),
            quad(1.001, 0.35, 1., 0.35),
        ];
        let check = |cover| {
            let mut out = Vec::new();
            finish(tiles.clone(), cover, |tile, field| {
                assert_eq!(tile, tiles[out.len()]);
                out.push(field);
            });
            out
        };
        assert_eq!(check(Cover::Lawn), [true, true, true, false, false, false]);
        assert_eq!(check(Cover::Gravel), [true, true, true, false, true, true]);
    }
}
