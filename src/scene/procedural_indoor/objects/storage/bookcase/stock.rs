//! Contents on an actual clear shelf. Stock is chosen at cabinet scale, while
//! use, wear and displacement vary by compartment and individual volume.
use super::{contents::Content, *};
use crate::scene::procedural_indoor::materials::paper::jacket::BookRun;
use crate::scene::procedural_indoor::placement::{rotated_half, SurfacePattern};
use rand_chacha::ChaCha8Rng;

pub(super) const INTRODUCED: u32 = 467;

pub(super) struct Mix {
    reading: f32,
    filing: f32,
    display: f32,
    sharing: f32,
    alignment: f32,
}

#[derive(Clone, Copy)]
struct Space {
    lo: Vec2,
    hi: Vec2,
    base: f32,
    height: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum Use {
    Row,
    Stack,
    Box,
    Vase,
}

impl Mix {
    pub(super) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CaseUse "));
        Self {
            reading: r.random_range(0.33..0.95),
            filing: r.random_range(0.0_f32..0.82).powi(2),
            display: r.random_range(0.05..0.84),
            sharing: r.random_range(0.12..0.72),
            alignment: r.random(),
        }
    }

    fn use_of(&self, r: &mut ChaCha8Rng, elevation: f32) -> Use {
        // Storage tends to be lower than display pieces. No level has a
        // prescribed function, even in a matched set of cases.
        if r.random::<f32>() < self.reading {
            if r.random_bool(0.76) {
                Use::Row
            } else {
                Use::Stack
            }
        } else if r.random::<f32>() < self.display * (0.54 + 0.62 * elevation) {
            Use::Vase
        } else {
            Use::Box
        }
    }

    pub(super) fn place(
        &self,
        o: &IndoorObject,
        p: &BookcaseProgram,
        bay: usize,
        level: usize,
        items: &mut Vec<Content>,
    ) {
        let index = (bay * 16 + level) as u64;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BayStock") + index);
        let b = &p.bays[bay];
        let (rear, front) = p.deck_limits(o.size.z);
        let base = b.levels[level] + p.panel_m * 0.5;
        let mut space = Space {
            lo: Vec2::new(b.left, rear),
            hi: Vec2::new(b.right, front),
            base,
            height: b.levels[level + 1] - p.panel_m * 0.5 - base - 0.006,
        };
        if r.random::<f32>() < (1. - p.fill) * 0.55 || space.height < 0.06 {
            return;
        }
        let elevation = base / o.size.y;
        let mut main = self.use_of(&mut r, elevation);
        let width = b.right - b.left;
        let mut other = None;
        if width > 0.365 && r.random::<f32>() < self.sharing {
            let mut side = self.use_of(&mut r, elevation);
            // Adjacent collections of upright books can share a continuous
            // run and a real end support, including in well-stocked cases.
            if main != Use::Row || side != Use::Row {
                if side == Use::Row {
                    std::mem::swap(&mut main, &mut side);
                }
                // One continuous clear interval for each group. No overlap
                // even at the extreme corners of a rotated box or book stack.
                let span = width * r.random_range(0.38..0.61);
                let mut rest = space;
                if r.random_bool(0.5) {
                    space.hi.x = b.left + span;
                    rest.lo.x = space.hi.x;
                } else {
                    space.lo.x = b.right - span;
                    rest.hi.x = space.lo.x;
                }
                other = Some((rest, side));
            }
        }
        if main == Use::Row && space.height >= 0.146 && front - rear >= 0.127 {
            space.row(&mut r, self, p.fill, items);
            // A free edge between groups cannot stop a leaning run.
            if items.first().is_some_and(|book| book.file.is_none()) {
                runs::arrange(o, p, bay, level, items, other.is_none());
                let mut prints = BookRun::new();
                let assign = |group: &mut [Content]| {
                    let slot = prints.take(group[0].edition.unwrap_or(group[0].seed));
                    for book in group {
                        book.jacket_slot = slot;
                    }
                };
                let reverse = items[0].seed >> 63 != 0;
                let groups =
                    items.chunk_by_mut(|a, b| a.edition.is_some() && a.edition == b.edition);
                // Either end can exhaust the stock in a very long row.
                if reverse {
                    groups.rev().for_each(assign);
                } else {
                    groups.for_each(assign);
                }
            }
        } else {
            space.single(&mut r, main, items);
        }
        if let Some((rest, side)) = other {
            rest.single(&mut r, side, items);
        }
    }
}

impl Space {
    fn row(self, r: &mut ChaCha8Rng, mix: &Mix, fill: f32, items: &mut Vec<Content>) {
        let span = self.hi - self.lo;
        let files = self.height >= 0.245 && span.y >= 0.205 && r.random::<f32>() < mix.filing;
        // A collection can use a mixture of trim formats. Sample the edition
        // from metric bounds first, conditional on actual available space.
        let trim = if files {
            let height = r.random_range(0.227..self.height.min(0.331));
            let depth = r.random_range(0.183..(height * 0.88).min(span.y - 0.016));
            Some((height, depth, r.random::<u64>()))
        } else {
            None
        };
        let target = (span.x * fill / if files { 0.072 } else { 0.049 })
            .round()
            .clamp(2., runs::MAX_VOLUMES as f32) as usize;
        let neat = (mix.alignment + r.random::<f32>()) * 0.5;
        let spread = 0.014 + (1. - neat) * if files { 0.056 } else { 0.14 };
        let setback = r.random_range(0.06..0.85);
        let gap = r.random_range(0.001..0.012);
        let mut width = 0.;
        items.reserve(target);
        for i in 0..target {
            let size = if let Some((height, depth, _)) = trim {
                Vec3::new(r.random_range(0.032..0.087), height, depth)
            } else {
                let height = r.random_range(0.139..self.height.min(0.35));
                let depth = r.random_range(0.59..0.86) * height;
                let depth = if depth > span.y - 0.016 {
                    r.random_range(0.092..span.y - 0.016)
                } else {
                    depth
                };
                Vec3::new(r.random_range(0.015..0.055), height, depth)
            };
            let yaw = r.random_range(-spread..spread);
            let half = rotated_half(size.xz(), yaw);
            let extra = if i == 0 {
                0.
            } else {
                gap * r.random_range(0.45..1.45)
            };
            if width + extra + 2. * half.x > span.x - 0.01 {
                break;
            }
            let slack = span.y - 2. * half.y - 0.012;
            if slack < 0. {
                continue;
            }
            // Related spines tend to be shelved on a line. Keep the full
            // depth available for pulled-out copies and untidy compartments.
            let t = r.random::<f32>();
            let offset = if r.random_bool(0.13) {
                t
            } else {
                t + (setback - t) * neat
            };
            let pos = Vec3::new(
                width + extra + half.x,
                self.base,
                self.hi.y - 0.006 - half.y - offset * slack,
            );
            let mut item = Content::upright_book(r.random(), size, pos, yaw);
            if let Some((_, _, lot)) = trim {
                item.file = Some(filing::Folder::sample(lot, item.seed, size));
            }
            items.push(item);
            width += extra + 2. * half.x;
        }
        let start = self.lo.x + r.random_range(0.004..span.x - width - 0.004);
        for item in items {
            item.position.x += start;
        }
    }

    fn single(self, r: &mut ChaCha8Rng, choice: Use, items: &mut Vec<Content>) {
        let span = self.hi - self.lo;
        let (kind, mut size) = match choice {
            Use::Stack | Use::Row => (
                ObjectKind::Books,
                Vec3::new(
                    r.random_range(0.15..0.29),
                    r.random_range(0.038..self.height.min(0.15)),
                    r.random_range(0.115..0.224),
                ),
            ),
            Use::Box => (
                ObjectKind::StorageBox,
                Vec3::new(
                    r.random_range(0.168..0.36),
                    r.random_range(0.055..self.height.min(0.274)),
                    r.random_range(0.14..0.325),
                ),
            ),
            Use::Vase => {
                let diameter = r.random_range(0.075..0.174);
                (
                    ObjectKind::Vase,
                    Vec3::new(
                        diameter,
                        r.random_range(0.058..self.height.min(0.29)),
                        diameter,
                    ),
                )
            }
        };
        // A scale is shared by both deck axes. Do not collapse the height
        // to fit the bay, or squeeze square cartons into arbitrary rectangles.
        let pattern = SurfacePattern::sample(r);
        let yaw = pattern.yaw(r);
        let available = span - Vec2::splat(0.020);
        let scale = (available / (2. * rotated_half(size.xz(), yaw))).min_element();
        if scale < 0.58 {
            return;
        }
        if scale < 1. {
            size *= scale * r.random_range(0.87..0.99);
        }
        if let Some(q) = pattern.propose((self.lo, self.hi), size.xz(), yaw, 0.008, r) {
            let mut child = Content::upright_book(
                r.random(),
                size,
                Vec3::new(q.center.x, self.base, q.center.y),
                yaw,
            );
            child.kind = kind;
            child.upright = false;
            items.push(child);
        }
    }
}
