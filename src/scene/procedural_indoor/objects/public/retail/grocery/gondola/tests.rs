use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::BTreeMap;

fn rack(o: &IndoorObject) -> Gondola {
    let Installation::Gondola {
        levels,
        facings,
        stock,
        ..
    } = parameters(o)
    else {
        panic!("dry gondola fixture")
    };
    Gondola::sample(o, levels, facings, stock, GROCERY_FRONTS_VERSION)
}

#[test]
fn dry_stock_fits_the_real_decks_including_both_faces_and_rear_copies() {
    for seed in 0..160 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.variant &= !REFRIGERATED;
        for size in [Vec3::new(1.0, 1.15, 0.64), Vec3::new(2.68, 1.94, 0.93)] {
            o.size = size;
            for front_only in [false, true] {
                o.variant = if front_only { SINGLE_BROWSING_FACE } else { 0 };
                let rack = rack(&o);
                let report = gondola_stock(&o, GROCERY_FRONTS_VERSION).unwrap();
                assert_eq!(
                    report.rows.len(),
                    rack.decks.len() * if front_only { 1 } else { 2 }
                );
                assert_eq!(front_only, rack.front_only);
                let mut counts = vec![0; report.rows.len()];
                let mut boxes: Vec<(usize, Vec2, Vec2)> = Vec::new();
                let mut seen = [false; 4];
                rack.place(|p| {
                    let size = rack.products[p.sku].1;
                    let level = if front_only { p.row } else { p.row / 2 };
                    let positive = front_only || p.row % 2 == 1;
                    let deck = rack.decks[level];
                    let row = &report.rows[p.row];
                    assert_eq!((row.level, row.positive_z), (level, positive));
                    assert_eq!(row.slots[p.slot], Some(p.sku));
                    counts[p.row] += 1;
                    let (sn, cs) = p.yaw.sin_cos();
                    let half = 0.5 * (size.xz() * cs.abs() + Vec2::new(size.z, size.x) * sn.abs());
                    let lo = p.base.xz() - half;
                    let hi = p.base.xz() + half;
                    assert!(lo.x >= -rack.width * 0.5 && hi.x <= rack.width * 0.5);
                    let z = if positive { p.base.z } else { -p.base.z };
                    assert_eq!(cs > 0., positive);
                    assert!(z - half.y > rack.root_z);
                    assert!(z + half.y < rack.root_z + deck.projection);
                    assert!(lo.y > -o.size.z * 0.5 && hi.y < o.size.z * 0.5);
                    assert_eq!(p.base.y, deck.top);
                    assert!(size.y < deck.clearance && p.base.y + size.y <= o.size.y);
                    assert!(
                        boxes.iter().all(|&(other, l, h)| other != level
                            || !lo.cmplt(h).all()
                            || !hi.cmpgt(l).all()),
                        "two packs intersect at seed {seed}, row {}",
                        p.row
                    );
                    seen[p.sku] = true;
                    boxes.push((level, lo, hi));
                });
                assert!(seen.into_iter().all(|v| v));
                assert!(boxes.len() <= 2 * report.rows.len() * rack.facings);
                for (count, row) in counts.into_iter().zip(&report.rows) {
                    assert_eq!(
                        count,
                        row.slots.iter().flatten().count()
                            + row.rear_copies
                            + row.side_by_side_copies
                    );
                }
            }
        }
    }
}

#[test]
fn edge_slots_can_sell_out_and_do_not_predict_the_product_lot() {
    let mut occupied = [0u32; 3];
    let mut totals = [0u32; 3];
    let mut first_lots = [0usize; 4];
    let mut seen_forms = std::collections::BTreeSet::new();
    let mut has_rear = false;
    let mut has_paired = false;
    let mut has_recess = false;
    for seed in 0..224 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.variant &= !REFRIGERATED;
        o.size.y = o.size.y.max(1.3);
        assert!(gondola_stock(&o, VERSION - 1).is_none());
        let spec = gondola_stock(&o, VERSION).unwrap();
        let fixture = rack(&o);
        fixture.place(|p| {
            let front = fixture.root_z + fixture.decks[p.row / 2].projection;
            has_recess |= p.facing == stock::Facing::Front
                && front - p.base.z.abs() - fixture.products[p.sku].1.z * 0.5 > 0.10;
        });
        seen_forms.extend(spec.package_forms);
        for row in &spec.rows {
            for (i, slot) in row.slots.iter().enumerate() {
                let region = if i == 0 {
                    0
                } else if i + 1 == row.slots.len() {
                    2
                } else {
                    1
                };
                totals[region] += 1;
                occupied[region] += u32::from(slot.is_some());
            }
            has_rear |= row.rear_copies > 0;
            has_paired |= row.side_by_side_copies > 0;
            assert!(
                row.rear_copies + row.side_by_side_copies <= row.slots.iter().flatten().count()
            );
        }
        if let Some(sku) = spec.rows[0].slots[0] {
            first_lots[sku] += 1;
        }
        o.position = Vec3::new(2., 3., 4.);
        o.yaw = 0.7;
        assert_eq!(spec, gondola_stock(&o, VERSION).unwrap());
        o.variant |= REFRIGERATED;
        assert!(gondola_stock(&o, VERSION).is_none());
    }
    let fill: [f32; 3] = std::array::from_fn(|i| occupied[i] as f32 / totals[i] as f32);
    assert!(fill.iter().all(|v| (0.50..0.93).contains(v)));
    assert!(
        (fill[0] - fill[1]).abs() < 0.07 && (fill[2] - fill[1]).abs() < 0.07,
        "{fill:?}"
    );
    assert!(first_lots.into_iter().all(|n| n >= 12));
    assert!(has_rear && has_paired && has_recess);
    assert_eq!(seen_forms.len(), 4);
}

#[test]
fn archived_dry_shelves_replay_and_other_grocery_fixtures_keep_their_meshes() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    let mut controls = [false; 2];
    for seed in 0..12 {
        let o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        let old = build_object_at_version(&o, None, VERSION - 1);
        if let Installation::Gondola { .. } = parameters(&o) {
            if seed == 0 {
                // Triangle and batch counts measured on the original generator.
                let stats = audit::check(&o, &old).unwrap();
                assert_eq!((stats.triangles, stats.batches), (12_336, 7));
            }
            continue;
        }
        controls[usize::from(is_refrigerated(&o))] = true;
        let current = build_object_at_version(&o, None, VERSION);
        assert_eq!(old.parts.len(), current.parts.len());
        for (key, g) in &old.parts {
            let other = &current.parts[key];
            assert_eq!(g.positions, other.positions);
            assert_eq!(g.normals, other.normals);
            assert_eq!(g.uvs, other.uvs);
            assert_eq!(g.indices, other.indices);
        }
    }
    assert!(controls.into_iter().all(|v| v));
}

#[test]
fn printed_gusset_bag_is_one_closed_surface_with_consistent_triangle_winding() {
    let mut a = Assembly::default();
    let size = Vec3::new(0.139, 0.218, 0.078);
    Pack::PaperBag.build(&mut a, Vec3::ZERO, size, 0., "food#finish1#uv_local");
    let mut edges = BTreeMap::new();
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    for ((surface, _), g) in &a.parts {
        assert_eq!(*surface, Surface::Paper);
        assert!(g.uvs.iter().flatten().all(|v| v.is_finite()));
        for tri in g.indices.as_chunks::<3>().0 {
            let v: [Vec3; 3] =
                std::array::from_fn(|i| Vec3::from_array(g.positions[tri[i] as usize]));
            let normal = (v[1] - v[0]).cross(v[2] - v[0]);
            for (i, p) in v.into_iter().enumerate() {
                assert!(normal.dot(Vec3::from_array(g.normals[tri[i] as usize])) > 0.);
                low = low.min(p);
                high = high.max(p);
                let key = |p: Vec3| p.to_array().map(|x| (x * 1e6).round() as i32);
                let (a, b) = (key(p), key(v[(i + 1) % 3]));
                let dir = if a < b { 1 } else { -1 };
                let (count, balance) = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
                *count += 1;
                *balance += dir;
            }
        }
    }
    assert!(edges.values().all(|&v| v == (2, 0)));
    assert_eq!(low.y, 0.);
    assert!((high - low - size).abs().max_element() < 1e-6);
}

// The body, cap and print all have drink-container finish slots. Only
// the print carries the package-local UV chart.
fn drink_wrap(label: &str) -> bool {
    label.starts_with("drink_container#finish") && label.ends_with("#uv_local")
}

#[test]
fn a_blocked_back_reduces_work_and_preserves_original_islands_on_replay() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    let mut compared = 0;
    let mut triangles = [0; 2];
    for seed in 0..72 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.size.y = o.size.y.max(1.27);
        o.variant = 0;
        let old = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION - 1);
        let current = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION);
        let original = gondola_stock(&o, GROCERY_FRONTS_VERSION).unwrap();
        o.variant = SINGLE_BROWSING_FACE;
        let archived = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION - 1);
        assert_eq!(
            gondola_stock(&o, GROCERY_FRONTS_VERSION - 1).unwrap(),
            original
        );
        for (other, original_wrap) in [(&archived, true), (&current, false)] {
            assert_eq!(old.parts.len(), other.parts.len());
            for (key, mesh) in &old.parts {
                let new = &other.parts[key];
                assert_eq!(mesh.positions, new.positions);
                assert_eq!(mesh.indices, new.indices);
                assert_eq!(mesh.normals, new.normals);
                if original_wrap || !drink_wrap(&key.1) {
                    assert_eq!(mesh.uvs, new.uvs);
                }
            }
        }
        let stocked = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION);
        let before = audit::check(&o, &old).unwrap();
        let after = audit::check(&o, &stocked).unwrap();
        assert!(after.batches <= before.batches);
        triangles[0] += before.triangles;
        triangles[1] += after.triangles;
        let report = gondola_stock(&o, GROCERY_FRONTS_VERSION).unwrap();
        assert_eq!(report.package_forms, original.package_forms);
        assert_eq!(report.deck_heights_m, original.deck_heights_m);
        assert!(report
            .deck_depths_m
            .iter()
            .zip(&original.deck_depths_m)
            .all(|(a, b)| a > b));
        compared += 1;
    }
    assert_eq!(compared, 72);
    assert!(triangles[1] * 3 < triangles[0] * 2, "{triangles:?}");
}

#[test]
fn ambient_drink_wordmarks_face_customers_on_both_sides() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    let mut copies = [0; 2];
    let mut phases = std::collections::BTreeSet::new();
    for seed in 0..24 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.size.y = o.size.y.max(1.27);
        o.variant = 0;
        let old = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION - 1);
        let current = build_object_at_version(&o, None, GROCERY_FRONTS_VERSION);
        for (key, mesh) in &current.parts {
            if !drink_wrap(&key.1) {
                continue;
            }
            // A cylindrical print consists of two rings, each with a duplicate
            // vertex for its UV seam. Turned copies still face their own aisle.
            assert!(mesh.uvs.len().is_multiple_of(26));
            for i in (0..mesh.uvs.len()).step_by(26) {
                let z = mesh.normals[i + 3][2];
                assert!(z.abs() > 0.98);
                copies[usize::from(z > 0.)] += 1;
                assert_eq!(old.parts[key].uvs[i + 3][0], 0.75);
                let u = mesh.uvs[i + 3][0];
                phases.insert((u * 100.).round() as usize);
                assert!((0.28..0.47).contains(&u));
                assert!((0.78..0.97).contains(&mesh.uvs[i + 9][0].rem_euclid(1.)));
                assert!((mesh.uvs[i][0] - mesh.uvs[i + 12][0] - 1.).abs() < 1e-6);
                assert_eq!(mesh.uvs[i + 3][1], 1.);
                assert_eq!(mesh.uvs[i + 16][1], 0.);
            }
        }
    }
    assert!(
        copies.into_iter().all(|n| n > 50) && phases.len() >= 7,
        "{copies:?} {phases:?}"
    );
}

#[test]
fn shelf_cards_follow_real_stock_on_the_correct_side_and_leave_the_packages_unchanged() {
    use crate::scene::procedural_indoor::{
        materials::package_print::tickets, objects::build_object_at_version,
    };
    let (mut plain, mut marked, mut cards, mut fronts) = (0, 0, 0, 0);
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.size.y = o.size.y.max(1.27);
        o.finish_seed = Some(seed / 2);
        o.variant = if seed % 2 == 0 {
            0
        } else {
            SINGLE_BROWSING_FACE
        };
        let old = build_object_at_version(&o, None, tickets::VERSION - 1);
        let current = build_object_at_version(&o, None, tickets::VERSION);
        audit::check(&o, &current).unwrap();
        let tagged = tickets::used(&o, tickets::VERSION);
        assert_eq!(current.parts.len(), old.parts.len() + usize::from(tagged));
        for (key, mesh) in &old.parts {
            let new = &current.parts[key];
            if tagged && crate::scene::procedural_indoor::objects::part_label(&key.1) == FIXTURE {
                // A finish suffix still belongs to the frame. Only shorten
                // its depth, without moving its bearings or the product mesh.
                assert_eq!(mesh.indices, new.indices);
                assert_eq!(mesh.positions.len(), new.positions.len());
                for (p, q) in mesh.positions.iter().zip(&new.positions) {
                    assert_eq!(&p[..2], &q[..2]);
                    assert!((p[2] - q[2]).abs() <= rail::HOLDER + 1e-6);
                }
            } else {
                assert_eq!(mesh.positions, new.positions);
                assert_eq!(mesh.normals, new.normals);
                assert_eq!(mesh.indices, new.indices);
                assert_eq!(mesh.uvs, new.uvs);
            }
        }
        if !tagged {
            plain += 1;
            continue;
        }
        marked += 1;
        let mesh = &current.parts[&(Surface::Paper, tickets::LABEL.to_string())];
        let rack = rack(&o);
        let mut stock: Vec<_> = (0..rack.row_count()).map(|_| Vec::new()).collect();
        rack.place(|p| {
            if p.facing == stock::Facing::Front {
                stock[p.row].push(p);
            }
        });
        let mut i = 0;
        for (row, items) in stock.iter().enumerate() {
            fronts += items.len();
            let (level, positive) = rack.face(row);
            let sign = if positive { 1. } else { -1. };
            let deck = rack.decks[level];
            let mut previous = None;
            let mut spans: Vec<(f32, f32)> = Vec::new();
            for item in items {
                let sku = rack.products[item.sku].0;
                let chart = tickets::chart(sku.pack.face().0, sku.lot);
                let next = Some((item.slot, chart));
                if previous.is_some_and(|(slot, uv)| item.slot.abs_diff(slot) == 1 && chart == uv) {
                    previous = next;
                    continue;
                }
                previous = next;
                let [a, b, c, d] = std::array::from_fn(|j| Vec3::from(mesh.positions[i + j]));
                assert_eq!(mesh.uvs[i..i + 4], chart);
                assert!((b - a).cross(c - a).z * sign > 0.);
                assert!(mesh.normals[i..i + 4].iter().all(|n| n[2] == sign));
                assert!(d.y > a.y && (b.x - a.x) * sign > 0.);
                assert!(a.y > deck.top - rack.thickness - rack.lip && c.y < deck.top);
                assert_eq!(a.z, sign * (rack.root_z + deck.projection));
                let (lo, hi) = (a.x.min(b.x), a.x.max(b.x));
                assert!(spans.iter().all(|&(l, h)| h < lo || l > hi));
                spans.push((lo, hi));
                i += 4;
            }
        }
        cards += i / 4;
        assert!(i > 0);
        assert_eq!(i, mesh.positions.len());
    }
    assert!(plain > 0 && marked >= 40);
    assert!(cards >= 300 && cards < fronts);
    eprintln!("{marked} marked, {plain} plain, {cards} price cards for {fronts} occupied slots");
}
