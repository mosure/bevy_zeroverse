use super::*;
use crate::scene::procedural_indoor::{
    layout::stream,
    materials::Surface,
    objects::{audit, build_object_at_version, part_label, storage::bookcase::shelf_set},
};

fn group(seed: u64, id: usize, holder: bool) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::Books, seed);
    o.id = id;
    o.support = Some(0);
    if holder {
        (o.variant, o.size) = shelf_set::dimensions(false, 0.31, &mut stream(seed, 500)).unwrap();
    } else {
        o.variant = 0;
    }
    o
}

fn mesh(o: &IndoorObject, version: u32) -> Vec<[[u32; 3]; 3]> {
    let a = build_object_at_version(o, None, version);
    let mut mask = 0;
    let mut geometry = Vec::new();
    for ((surface, label), mesh) in a.parts {
        assert_eq!(part_label(&label), "books");
        if surface == Surface::PrintedPaper {
            let slot = label
                .split("#finish")
                .nth(1)
                .unwrap()
                .split('#')
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap();
            assert!((FIRST..FIRST + BOOK_EDITIONS).contains(&slot));
            mask |= 1 << (slot - FIRST);
        }
        for indices in mesh.indices.as_chunks::<3>().0 {
            geometry.push(indices.map(|i| mesh.positions[i as usize].map(f32::to_bits)));
        }
    }
    assert_eq!(mask, covers(o, version));
    geometry.sort_unstable();
    geometry
}

#[test]
fn a_blocked_lower_stack_cannot_change_the_edition_on_another_stack() {
    let mut checked = 0;
    for seed in 0..128 {
        let mut top = [group(seed + 50, 1, false), group(seed + 150, 2, false)];
        arrange(&mut top, FIXED_TITLES);
        let present = covers(&top[0], FIXED_TITLES) | covers(&top[1], FIXED_TITLES);
        let fill = |blocked: bool| {
            let mut titles = LowerShelf::default();
            let mut books = top.to_vec();
            let mut first = group(seed + 250, 3, false);
            let mut next = group(seed + 350, 4, false);
            titles.reserve(&books, &mut first, FIXED_TITLES, true);
            if !blocked {
                books.push(first.clone());
            }
            titles.reserve(&books, &mut next, FIXED_TITLES, false);
            assert_eq!(&books[..2], &top);
            (first, next)
        };
        let (first, next) = fill(false);
        assert_eq!(fill(true), (first.clone(), next.clone()));
        let (a, b) = (covers(&first, FIXED_TITLES), covers(&next, FIXED_TITLES));
        let n = present.count_ones() + a.count_ones() + b.count_ones();
        assert_eq!((present | a | b).count_ones(), n.min(u8::BITS));
        checked += usize::from(present != 0 && a != 0 && b != 0);
    }
    assert!(checked > 64);
}

#[test]
fn groups_share_the_catalogue_only_on_the_same_surface_and_only_change_ink() {
    let mut redirected = 0;
    let mut overflow = 0;
    for seed in 0..160 {
        let mut books = [
            group(seed, 1, true),
            group(1131 + seed, 2, false),
            group(3331 + seed, 3, true),
            group(5011 + seed, 4, true),
        ];
        books[3].support = Some(5);
        let original = books.clone();
        arrange(&mut books, VERSION - 1);
        assert_eq!(books, original);
        arrange(&mut books, VERSION);
        assert_eq!(books[3], original[3]);
        let mut union = 0u8;
        let mut draws = 0;
        for (before, after) in original[..3].iter().zip(&books) {
            let printed = covers(after, VERSION);
            let old = covers(before, VERSION);
            assert_eq!(old.count_ones(), printed.count_ones());
            redirected += usize::from(printed != old);
            union |= printed;
            draws += printed.count_ones();
            let mut clean = after.clone();
            clean.variant &= !(0xff << OFFSET);
            assert_eq!(&clean, before);
            if seed < 12 {
                assert_eq!(mesh(before, VERSION - 1), mesh(after, VERSION));
                let json = serde_json::to_string(after).unwrap();
                let restored = serde_json::from_str::<IndoorObject>(&json).unwrap();
                assert_eq!(covers(&restored, VERSION), printed);
            }
        }
        assert_eq!(union.count_ones(), draws.min(u8::BITS));
        overflow += usize::from(draws > u8::BITS);
        let expected = books.clone();
        books.reverse();
        arrange(&mut books, VERSION);
        books.reverse();
        assert_eq!(books, expected);
        for b in &mut books {
            b.support = None;
        }
        arrange(&mut books, VERSION);
        assert!(books
            .iter()
            .zip(original)
            .all(|(a, b)| a.variant == b.variant));
    }
    assert!(redirected > 100 && overflow > 20);
}
