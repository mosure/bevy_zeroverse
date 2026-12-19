//! Row and column layout is available before any texture is baked.
//! Keep these draws independent of the mark-making details and eye target.
use super::*;

pub(super) enum Prefix {
    Bullet,
    Box { size: i32, done: bool },
}
pub(super) enum Block {
    Title,
    Figure(Region),
    Writing {
        column: Region,
        start: i32,
        end: i32,
        baseline: i32,
        prefix: Option<Prefix>,
        emphasis: bool,
    },
}

pub(super) fn blocks(p: &PaperProgram, seed: u64, bounds: Region, mut emit: impl FnMut(Block)) {
    if p.writing == 0. {
        return;
    }
    let mut r = stream(seed, u64::from_le_bytes(*b"LeafWork"));
    let [left, top, w, h] = bounds;
    let pitch = p.spacing as i32;
    let rows = h / pitch;
    let skip = if rows >= 5 && r.random_bool(f64::from(0.2 + 0.54 * p.writing)) {
        emit(Block::Title);
        if pitch < 13 || r.random_bool(0.31) {
            2
        } else {
            1
        }
    } else {
        0
    };
    let cols = p.columns.min((w / 54).max(1) as usize) as i32;
    let dx = w / cols;
    let chance = match p.layout {
        5 => 1.,
        2 | 3 => 0.38,
        4 => 0.,
        _ => 0.12,
    };
    let figure = if r.random_bool(chance) {
        Some(r.random_range(0..cols))
    } else {
        None
    };
    for k in 0..cols {
        let x = left + k * dx;
        let width = if k + 1 < cols { dx - 6 } else { dx };
        let column = [x, top, width, h];
        let mut row = skip;
        let (block, span) = if Some(k) == figure {
            let span = r.random_range(3..=6).min(rows - skip - 1);
            (r.random_range(skip..=(rows - span)), span)
        } else {
            (rows, 0)
        };
        let mut continuing = false;
        while row < rows {
            if row == block {
                emit(Block::Figure([
                    x + 3,
                    top + row * pitch + 3,
                    width - 6,
                    span * pitch - 7,
                ]));
                continuing = false;
                row += span;
                continue;
            }
            let baseline = top + (row + 1) * pitch - 2;
            let after = if continuing { 0.32 } else { 0. };
            let chance = p.writing * (1. - after) + after;
            row += 1;
            if !r.random_bool(f64::from(chance)) {
                continuing = false;
                continue;
            }
            let mut start = x + r.random_range(1..=4);
            let prefix = if p.layout == 4 {
                let size = (pitch / 3).clamp(3, 6);
                start += size + 5;
                Some(Prefix::Box {
                    size,
                    done: r.random_bool(0.56),
                })
            } else if !continuing && r.random_bool(0.52) {
                start += r.random_range(5..=11);
                r.random_bool(0.47).then_some(Prefix::Bullet)
            } else {
                None
            };
            let short = r.random_bool(if continuing { 0.19 } else { 0.38 });
            let avail = x + width - start;
            let end = if short {
                start + r.random_range((avail / 3).max(10)..avail.max(11))
            } else {
                x + width - r.random_range(1..=(width / 7).max(1))
            };
            let emphasis = (!continuing && r.random_bool(0.20)) || r.random_bool(0.057);
            emit(Block::Writing {
                column,
                start,
                end,
                baseline,
                prefix,
                emphasis,
            });
            continuing = !short && p.layout != 4;
        }
    }
}
