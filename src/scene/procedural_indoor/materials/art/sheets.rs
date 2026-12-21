//! Assign images once per work, including a single master for split
//! canvases. A frame and the art inside it share no material RNG state.
use super::{editions, frame_parameters, variants, IndoorManifest, Surface};
use crate::scene::procedural_indoor::{
    layout::{stream, IndoorObject, ObjectKind},
    objects::{
        presentation::artwork::{relief, weaving},
        public::signage,
    },
};
use rand::Rng;
use variants::CONTENT_COUNT;

pub(crate) fn slot(o: &IndoorObject) -> usize {
    variants::object_slot(Surface::Art, o.seed, o.finish_seed)
}

#[derive(Default)]
pub(super) struct Slots(u128);

impl Slots {
    const MASK: u128 = {
        assert!(CONTENT_COUNT > 0 && CONTENT_COUNT <= u128::BITS as usize);
        u128::MAX >> (128 - CONTENT_COUNT)
    };

    fn has(&self, slot: usize) -> bool {
        self.0 & (1 << slot) != 0
    }

    pub(super) fn next(&mut self, start: usize) -> Option<usize> {
        if self.0 == Self::MASK {
            return None;
        }
        Some(self.reserve(start, editions::VERSION))
    }

    fn reserve(&mut self, original: usize, version: u32) -> usize {
        let mut index = original;
        if version >= editions::VERSION && self.has(index) && self.0 != Self::MASK {
            let free = !self.0 & Self::MASK;
            let after = free & (u128::MAX << original);
            index = if after == 0 { free } else { after }.trailing_zeros() as usize;
        }
        self.0 |= 1 << index;
        index
    }
}

/// A panel's variant stores the start of its run of prints. This leaves
/// its seed (which drives construction, margins, frame stock and pinup
/// rectangles) intact. A stand assembled outside a room still has its
/// own collection, independent of other scenes on the same worker.
const FIRST_RUN: u32 = 0x100;
pub(crate) struct PanelPrints {
    next: Option<usize>,
    singles: Slots,
    version: u32,
}

impl PanelPrints {
    pub(crate) fn new(panel: &IndoorObject, version: u32) -> Self {
        let next = panel
            .variant
            .checked_sub(FIRST_RUN)
            .filter(|&n| version >= editions::VERSION && (n as usize) < CONTENT_COUNT);
        Self {
            next: next.map(|n| n as usize),
            singles: Slots::default(),
            version,
        }
    }
    pub(crate) fn assign(&mut self, child: &IndoorObject) -> usize {
        if let Some(index) = self.next {
            self.next = Some((index + 1) % CONTENT_COUNT);
            index
        } else {
            self.singles.reserve(slot(child), self.version)
        }
    }
}

fn panels(s: &IndoorManifest, mut visit: impl FnMut(&IndoorObject, usize)) {
    for o in &s.objects {
        if o.kind == ObjectKind::ExhibitionPanel {
            signage::exhibition_prints(
                o,
                &signage::parameters(o),
                s.generator_version,
                |child, index, _| {
                    visit(child, index);
                },
            );
        }
    }
}

fn printed(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::WallArt && !relief::applies(o) && !weaving::applies(o)
}

pub(super) fn occupied(s: &IndoorManifest) -> Slots {
    let mut taken = Slots::default();
    for o in &s.objects {
        if printed(o) {
            taken.0 |= 1 << slot(o);
        }
    }
    panels(s, |_, index| taken.0 |= 1 << index);
    taken
}

/// Top-level artwork carries its content identity in its own seed. Resolve
/// accidental reuse here so mesh, catalog, archive and texture jobs agree.
/// This consumes no room draws and never changes an installed envelope.
pub(crate) fn choose_distinct_works(s: &mut IndoorManifest) {
    if s.generator_version < editions::VERSION {
        return;
    }
    let mut slots = Slots::default();
    // Each board can have a different number of prints on either side.
    // Advance only for actual rectangles. The material seed permutes the
    // images independently in every room, including on adjacent sheets.
    let mut next = None;
    for o in s
        .objects
        .iter_mut()
        .filter(|o| o.kind == ObjectKind::ExhibitionPanel)
    {
        let start = *next.get_or_insert_with(|| slot(o));
        o.variant = FIRST_RUN + start as u32;
        signage::exhibition_prints(
            o,
            &signage::parameters(o),
            s.generator_version,
            |_, index, _| {
                slots.0 |= 1 << index;
                next = Some((index + 1) % CONTENT_COUNT);
            },
        );
    }
    // Give a large focal work priority over a small companion print that
    // happens to use the same plate. Most rooms have only a handful.
    let mut works = s
        .objects
        .iter_mut()
        .filter(|o| printed(o))
        .collect::<Vec<_>>();
    works.sort_unstable_by(|a, b| {
        (b.size.x * b.size.y)
            .total_cmp(&(a.size.x * a.size.y))
            .then(a.id.cmp(&b.id))
    });
    for o in works {
        if slots.0 == Slots::MASK {
            break;
        }
        let mut index = slot(o);
        if slots.has(index) {
            let mut r = stream(o.seed, u64::from_le_bytes(*b"NewPrint"));
            for _ in 0..24 {
                let seed = r.random();
                let next = variants::object_slot(Surface::Art, seed, o.finish_seed);
                if !slots.has(next) {
                    o.seed = seed;
                    index = next;
                    break;
                }
            }
        }
        slots.0 |= 1 << index;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Format {
    Print(f32),
    Plaster(f32),
}

/// A shared slot has exactly one physical aspect. The largest aperture
/// wins in imported scenes or across separate exhibits reusing a plate.
pub(in crate::scene::procedural_indoor) fn formats(s: &IndoorManifest) -> [Format; CONTENT_COUNT] {
    let mut targets = [Format::Print(1.); CONTENT_COUNT];
    if s.generator_version >= editions::VERSION {
        let mut area = [0.; CONTENT_COUNT];
        let mut record = |o: &IndoorObject, index: usize| {
            let size = frame_parameters(o).print_size(o);
            let a = size.x * size.y;
            if a > area[index] {
                area[index] = a;
                targets[index] = Format::Print(size.x / size.y);
            }
        };
        for o in &s.objects {
            if printed(o) {
                record(o, slot(o));
            }
        }
        panels(s, record);
        for mural in super::mural::Mural::placements(s).into_iter().flatten() {
            targets[mural.slot] = Format::Plaster(mural.aspect());
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::IndoorLayout,
        materials::finish_slot,
        objects::{audit, build_object_at_version},
    };
    use std::collections::BTreeSet;

    #[test]
    fn exhibition_print_registration_visits_both_sides_and_replays_archives() {
        let mut repeats = 0;
        for seed in 0..96 {
            let o = audit::fixture(ObjectKind::ExhibitionPanel, seed);
            let p = signage::parameters(&o);
            for version in [editions::VERSION - 1, editions::VERSION] {
                let mut slots = BTreeSet::new();
                let mut n = 0;
                signage::exhibition_prints(&o, &p, version, |child, index, _| {
                    assert!(index < CONTENT_COUNT);
                    if version < editions::VERSION {
                        assert_eq!(index, slot(child));
                    }
                    n += 1;
                    slots.insert(index);
                });
                if version < editions::VERSION {
                    repeats += n - slots.len();
                } else {
                    assert_eq!(n, slots.len());
                }
                let mesh = build_object_at_version(&o, None, version);
                let used = mesh
                    .parts
                    .keys()
                    .filter(|(s, _)| *s == Surface::Art)
                    .map(|(s, label)| finish_slot(*s, label).unwrap())
                    .collect::<BTreeSet<_>>();
                assert_eq!(slots, used);
            }
        }
        assert!(repeats > 0);
    }

    #[test]
    fn adjacent_exhibits_share_capacity_without_reusing_art_or_moving_a_pinup() {
        let mut s =
            IndoorManifest::generate_with_humans(5, IndoorLayout::Mixed, 0.6, 0, 0.).unwrap();
        let mut panel = audit::fixture(ObjectKind::ExhibitionPanel, 22);
        panel.size = bevy::math::Vec3::new(1.67, 2.10, 0.49);
        // Even deliberately identical boards carry distinct collections.
        s.objects = vec![panel; 6];
        let sample = |room: &IndoorManifest| {
            let mut v = Vec::new();
            panels(room, |o, index| v.push((o.seed, o.size, index)));
            v
        };
        let original = sample(&s);
        assert!(!original.is_empty());
        choose_distinct_works(&mut s);
        let installed = sample(&s);
        assert_eq!(installed.len(), original.len());
        assert!(installed
            .iter()
            .zip(&original)
            .all(|(a, b)| a.0 == b.0 && a.1 == b.1));
        assert_eq!(
            installed.iter().map(|v| v.2).collect::<BTreeSet<_>>().len(),
            installed.len()
        );
        choose_distinct_works(&mut s);
        assert_eq!(sample(&s), installed);
    }

    #[test]
    fn shared_frame_finish_preserves_distinct_images_and_split_canvas_registration() {
        let mut scene = IndoorManifest::generate(821, IndoorLayout::Hallway, 0.65, 0).unwrap();
        let mut a = audit::fixture(ObjectKind::WallArt, 10);
        a.size = bevy::math::Vec3::new(3.2, 0.92, 0.05);
        a.variant = 6;
        let mut b = a.clone();
        b.size = bevy::math::Vec3::new(0.46, 1.2, 0.048);
        b.variant = 2;
        let mut stone = a.clone();
        stone.variant = relief::VARIANT;
        scene.objects = vec![b.clone(), stone.clone(), a.clone()];
        scene.generator_version = editions::VERSION - 1;
        choose_distinct_works(&mut scene);
        assert_eq!(scene.objects[0].seed, b.seed);
        assert_eq!(formats(&scene), [Format::Print(1.); CONTENT_COUNT]);
        scene.generator_version = editions::VERSION;
        choose_distinct_works(&mut scene);
        let print = &scene.objects[0];
        assert_ne!(slot(print), slot(&a));
        assert_eq!(print.finish_seed, a.finish_seed);
        assert_eq!(print.size, b.size);
        assert_eq!(scene.objects[1].seed, stone.seed);
        assert_eq!(scene.objects[2].seed, a.seed);
        let targets = formats(&scene);
        assert_eq!(targets[slot(&a)], Format::Print(a.size.x / a.size.y));
        assert!(matches!(targets[slot(print)],Format::Print(r) if r < 0.45));
        assert_eq!(
            targets
                .iter()
                .filter(|&&v| matches!(v, Format::Print(r) if r != 1.))
                .count(),
            2
        );
        choose_distinct_works(&mut scene);
        assert_eq!(targets, formats(&scene));
    }
}
