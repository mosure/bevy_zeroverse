//! A continuous wrapped cover, exposed page block, and optionally printed spine.
//! The print replaces faces of the jacket so close views cannot reveal floating labels.
use super::*;
use crate::scene::procedural_indoor::materials::{letter_rows, paper::jacket, variants};

mod bound;
mod stamp;
pub(super) use stamp::index_card;
#[cfg(test)]
mod tests;

pub(super) enum Spine {
    Plain,
    Printed(usize),
    Turned(usize),
    Indexed(char),
}

impl Spine {
    /// Stack transforms lay the +X board face down. Prefer a stack
    /// of front covers up, with occasional reversals within the pile.
    pub(super) fn stacked(slot: Option<usize>, pile: u64, volume: u64, version: u32) -> Self {
        let Some(slot) = slot else {
            return Self::Plain;
        };
        let pile_up = pile >> 61 != 0;
        let flipped = volume >> 61 == 0;
        if version >= 501 && pile_up != flipped {
            Self::Turned(slot)
        } else {
            Self::Printed(slot)
        }
    }
}

impl From<Option<usize>> for Spine {
    fn from(slot: Option<usize>) -> Self {
        slot.map_or(Self::Plain, Self::Printed)
    }
}

struct Frame(Transform);
impl Frame {
    fn face(&self, g: &mut Geometry, p: [Vec3; 4], normal: Vec3) {
        g.metric_quad(
            p.map(|q| self.0.transform_point(q)),
            self.0.rotation * normal,
        );
    }
    fn spine_panel(&self, g: &mut Geometry, z: f32, x: [f32; 2], y: [f32; 2]) {
        self.face(
            g,
            [
                Vec3::new(x[0], y[0], z),
                Vec3::new(x[1], y[0], z),
                Vec3::new(x[1], y[1], z),
                Vec3::new(x[0], y[1], z),
            ],
            Vec3::Z,
        );
    }
}

fn point(v: Vec2, y: f32) -> Vec3 {
    Vec3::new(v.x, y, v.y)
}

/// Work in binding-local coordinates, with a shelf contact at y=0 and the spine at +z.
pub(super) fn volume(
    a: &mut Assembly,
    seed: u64,
    edition: Option<u64>,
    s: Vec3,
    tf: Transform,
    version: u32,
) {
    let print = jacket::slot(version, edition.unwrap_or(seed), false);
    with_jacket(a, seed, edition, s, tf, print.into(), version);
}

pub(super) fn with_jacket(
    a: &mut Assembly,
    seed: u64,
    edition: Option<u64>,
    s: Vec3,
    tf: Transform,
    decoration: Spine,
    version: u32,
) {
    let (print, index) = match decoration {
        Spine::Printed(slot) | Spine::Turned(slot) => (Some(slot), None),
        Spine::Indexed(c) => (None, Some(c)),
        Spine::Plain => (None, None),
    };
    let mut r = stream(edition.unwrap_or(seed), 0x424f_4f4b_4249_4e44);
    let paperback = r.random_bool(0.37);
    let cover = if paperback {
        [Surface::Paper, Surface::Plastic][r.random_range(0..2)]
    } else {
        [Surface::FabricAlt, Surface::Leather, Surface::Plastic][r.random_range(0..3)]
    };
    let label = format!("books#finish{}", r.random_range(0..variants::COUNT));
    let gauge = if paperback {
        r.random_range(0.00045..0.00095)
    } else {
        r.random_range(0.0014..0.0030)
    };
    let gauge = f32::min(gauge, s.x * 0.12);
    let half = s.x * 0.5;
    let fore = -s.z * 0.5;
    let spine = -fore;
    let crown = if paperback {
        r.random_range(0.012..0.055)
    } else {
        r.random_range(0.06..0.24)
    } * s.x;
    let flat = r.random_range(0.38..0.67);
    let overhang = if paperback {
        r.random_range(0.00025..0.0010)
    } else {
        r.random_range(0.0016..0.0038)
    };
    let mark = r.random_bool(0.67);
    let panel_h = f32::min(half * r.random_range(0.82..1.65), s.y * 0.18);
    let center_y = s.y * r.random_range(0.13..0.83);
    let ys = [center_y - panel_h * 0.5, center_y + panel_h * 0.5];
    let xs = [-half * flat, half * flat];
    let stamp = if let Some(c) = index {
        Some(stamp::index(s, c, &mut r))
    } else if print.is_none() && mark {
        let stock = if r.random_bool(0.52) {
            Surface::Paper
        } else {
            cover
        };
        let ink = if stock != Surface::Paper && r.random_bool(0.5) {
            Surface::Paper
        } else {
            Surface::Ink
        };
        Some(stamp::Stamp {
            stock,
            ink,
            ys,
            glyph: letter_rows(r.random_range(b'A'..=b'Z')).unwrap(),
        })
    } else {
        None
    };
    if version >= jacket::BINDING_VERSION {
        let trim = bound::Trim {
            turned: matches!(decoration, Spine::Turned(_)),
            paperback,
            gauge,
            flat,
            crown,
            overhang,
        };
        trim.build(a, (cover, &label), s, tf, print, stamp);
        return;
    }
    let frame = Frame(tf);
    // Two gently curved shoulders lead from the cover boards to the printable face.
    let track = |width: f32, z: f32| {
        [
            Vec2::new(-width, fore),
            Vec2::new(-width, z - crown),
            Vec2::new(-width * 0.83, z - crown * 0.28),
            Vec2::new(-width * flat, z),
            Vec2::new(width * flat, z),
            Vec2::new(width * 0.83, z - crown * 0.28),
            Vec2::new(width, z - crown),
            Vec2::new(width, fore),
        ]
    };
    let outer = track(half, spine);
    let inner = track(half - gauge, spine - gauge);
    // Each ring point is used by the jacket, the rim and an adjacent face.
    // Reuse the exact transformed corners across all three material charts.
    let ring = |section: [Vec2; 8], y| section.map(|p| tf.transform_point(point(p, y)));
    let outside = [ring(outer, 0.), ring(outer, s.y)];
    let inside = [ring(inner, 0.), ring(inner, s.y)];
    let wall = |r: &[[Vec3; 8]; 2], i: usize| [r[0][i], r[0][i + 1], r[1][i + 1], r[1][i]];
    if let Some(slot) = print {
        let g = a
            .parts
            .entry((
                Surface::PrintedPaper,
                format!("books#finish{slot}#uv_local"),
            ))
            .or_default();
        g.reserve_first_quads(7);
        let arc: f32 = outer[1..7].windows(2).map(|w| w[1].distance(w[0])).sum();
        let [left, right] = jacket::SPINE;
        let mut u = 0.;
        for (i, face) in outer.windows(2).enumerate() {
            let (v, w) = (face[0], face[1]);
            let edge = w - v;
            let next = match i {
                0 => left,
                5 => right,
                6 => 1.,
                _ => u + (right - left) * edge.length() / arc,
            };
            let corners = wall(&outside, i);
            let normal = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize();
            g.vertex_quad(
                corners,
                [normal; 4],
                [[u, 1.], [next, 1.], [next, 0.], [u, 0.]],
            );
            u = next;
        }
    }
    let g = a.part(cover, &label);
    // Seven inner faces, fourteen rims, two fore-edges and any unprinted boards.
    g.reserve_first_quads(if print.is_some() {
        23
    } else {
        30 + usize::from(mark)
    });
    for (i, edge) in outer.windows(2).enumerate() {
        let edge = edge[1] - edge[0];
        let normal = Vec3::new(-edge.y, 0., edge.x);
        if print.is_none() && i == 3 && mark {
            frame.spine_panel(g, spine, xs, [0., ys[0]]);
            frame.spine_panel(g, spine, xs, [ys[1], s.y]);
        } else if print.is_none() {
            g.metric_quad(wall(&outside, i), tf.rotation * normal);
        }
        g.metric_quad(wall(&inside, i), tf.rotation * (-normal));
        for (k, n) in [Vec3::NEG_Y, Vec3::Y].into_iter().enumerate() {
            g.metric_quad(
                [
                    outside[k][i],
                    outside[k][i + 1],
                    inside[k][i + 1],
                    inside[k][i],
                ],
                tf.rotation * n,
            );
        }
    }
    for i in [0, outer.len() - 1] {
        g.metric_quad(
            [outside[0][i], inside[0][i], inside[1][i], outside[1][i]],
            tf.rotation * Vec3::NEG_Z,
        );
    }

    // Inset fore-edge and head/tail reveal the cover gauge. The page block
    // stops at the inside shoulder, even on the deepest rounded case.
    let back = spine - gauge - crown;
    let front = fore + overhang;
    a.part(Surface::Paper, &label).cuboid(
        Vec3::new(s.x - 2. * gauge - 0.0002, s.y - 2. * overhang, back - front),
        0.,
        tf.with_translation(tf.transform_point(Vec3::new(0., s.y * 0.5, (back + front) * 0.5))),
    );
    if let Some(stamp::Stamp {
        stock, ink, glyph, ..
    }) = stamp
    {
        print_mark(&frame, a.part(stock, &label), spine, xs, ys, glyph, false);
        print_mark(&frame, a.part(ink, "books"), spine, xs, ys, glyph, true);
    }
}

/// Tile the jacket and its ink edge to edge. Merge consecutive cells in each
/// row, so a letter costs tens of triangles and never needs a sticker mesh.
fn print_mark(
    frame: &Frame,
    g: &mut Geometry,
    z: f32,
    xs: [f32; 2],
    ys: [f32; 2],
    glyph: [u8; 5],
    ink: bool,
) {
    let cell = ((xs[1] - xs[0]) / 5.).min((ys[1] - ys[0]) / 7.);
    let cx = (xs[0] + xs[1]) * 0.5;
    let cy = (ys[0] + ys[1]) * 0.5;
    let x = [
        xs[0],
        cx - 1.5 * cell,
        cx - 0.5 * cell,
        cx + 0.5 * cell,
        cx + 1.5 * cell,
        xs[1],
    ];
    let bottom = cy - 2.5 * cell;
    if !ink {
        frame.spine_panel(g, z, xs, [ys[0], bottom]);
        frame.spine_panel(g, z, xs, [bottom + 5. * cell, ys[1]]);
    }
    for (row, bits) in glyph.into_iter().rev().enumerate() {
        let y = [bottom + row as f32 * cell, bottom + (row + 1) as f32 * cell];
        let cells = [false, bits & 4 != 0, bits & 2 != 0, bits & 1 != 0, false];
        let mut start = 0;
        for end in 1..=cells.len() {
            if end == cells.len() || cells[end] != cells[start] {
                if cells[start] == ink {
                    frame.spine_panel(g, z, [x[start], x[end]], y);
                }
                start = end;
            }
        }
    }
}
