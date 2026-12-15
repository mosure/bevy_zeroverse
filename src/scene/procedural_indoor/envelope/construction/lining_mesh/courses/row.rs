//! A horizontal repeat measured from the wall datum, including units clipped
//! by an opening. Material variation uses the unit's signed index in the row.
use super::*;
use crate::scene::procedural_indoor::envelope::lining::HeaderBond;

struct Row {
    joints: Joints,
    /// A second head joint after the stretcher in a Flemish repeat.
    stretcher: Option<f32>,
}

impl Row {
    fn new(lining: &WallLining, courses: WallCourses, phase: usize, bed: Joints) -> Self {
        let width = lining.module_width_m;
        let repeat = lining.horizontal_repeat_m();
        let (origin, pitch, stretcher) = match courses.header_bond {
            Some(HeaderBond::Flemish) => (
                (lining.phase + phase as f32 * 0.5) * repeat,
                repeat,
                Some(width),
            ),
            Some(HeaderBond::English) if phase == 1 => {
                ((lining.phase + 0.25) * width, width * 0.5, None)
            }
            _ => (
                (lining.phase + phase as f32 * courses.bond_offset) * width,
                width,
                None,
            ),
        };
        Self {
            joints: Joints {
                origin,
                pitch,
                ..bed
            },
            stretcher,
        }
    }

    fn span(&self, x: [f32; 2], second: Option<Joints>) -> Span {
        let j = self.joints;
        let mid = (x[0] + x[1]) * 0.5;
        let k = ((mid - j.origin) / j.pitch).floor() as i32;
        let start = j.origin + k as f32 * j.pitch;
        let end = start + j.pitch;
        let (column, bounds) = match self.stretcher {
            Some(long) if mid < start + long => (2 * k, [start, start + long]),
            Some(long) => (2 * k + 1, [start + long, end]),
            None => (k, [start, end]),
        };
        let inset = |v| {
            let first = j.inset(v);
            second.map_or(first, |s| first.max(s.inset(v)))
        };
        Span {
            x,
            column,
            bounds,
            grout: inset(mid) >= 0.999,
            inset: x.map(inset),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub x: [f32; 2],
    pub column: i32,
    pub bounds: [f32; 2],
    pub grout: bool,
    pub inset: [f32; 2],
}

impl Span {
    pub(super) fn mortar(x: [f32; 2]) -> Self {
        Self {
            x,
            column: 0,
            bounds: x,
            grout: true,
            inset: [1.; 2],
        }
    }
}

pub(super) struct RowGrid {
    all: Vec<Span>,
    edges: Vec<Span>,
    centers_and_edges: Vec<Span>,
}

impl RowGrid {
    pub(super) fn new(
        lining: &WallLining,
        c: WallCourses,
        phase: usize,
        bed: Joints,
        rect: Rect,
        ends: &[f32],
        field: Rect,
    ) -> Self {
        let row = Row::new(lining, c, phase, bed);
        let second = row.stretcher.map(|long| Joints {
            origin: row.joints.origin + long,
            ..row.joints
        });
        let cuts = row.joints.cuts(rect.min.x, rect.max.x, ends, second);
        let all: Vec<_> = cuts.array_windows().map(|&x| row.span(x, second)).collect();
        let mut edges = Vec::new();
        let mut centers_and_edges = Vec::new();
        if lining.stock.is_masonry() {
            // In a complete field course, a unit's center emits its entire
            // bevel and face. Only clipped units need the other grid slices.
            for s in &all {
                let b = if s.grout { s.x } else { s.bounds };
                if b[0] < field.min.x || b[1] > field.max.x {
                    edges.push(*s);
                    centers_and_edges.push(*s);
                } else if !s.grout {
                    let center = (b[0] + b[1]) * 0.5;
                    if s.x[0] <= center && center < s.x[1] {
                        centers_and_edges.push(*s);
                    }
                }
            }
        }
        Self {
            all,
            edges,
            centers_and_edges,
        }
    }

    pub(super) fn spans(&self, full_masonry_row: bool, center_band: bool) -> &[Span] {
        if !full_masonry_row {
            &self.all
        } else if center_band {
            &self.centers_and_edges
        } else {
            &self.edges
        }
    }
}
