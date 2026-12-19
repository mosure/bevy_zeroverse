use super::*;
use crate::scene::procedural_indoor::placement::{rotated_half, Footprint};

mod holders;

#[test]
fn upright_book_runs_use_both_ends_and_the_middle_of_shelves() {
    let mut bins = [0; 4];
    for seed in 0..128 {
        let o = audit::fixture(ObjectKind::Bookcase, seed);
        let p = parameters(&o);
        for (index, bay) in p.bays.iter().enumerate() {
            for level in 0..bay.levels.len() - 1 {
                let v = contents::placements(&o, &p, index, level);
                if v.is_empty() || !v.iter().all(|v| v.upright && v.lean == 0.) {
                    continue;
                }
                let left = v
                    .iter()
                    .map(|v| v.position.x - rotated_half(v.size.xz(), v.yaw).x)
                    .fold(f32::INFINITY, f32::min);
                let right = v
                    .iter()
                    .map(|v| v.position.x + rotated_half(v.size.xz(), v.yaw).x)
                    .fold(f32::NEG_INFINITY, f32::max);
                let slack = bay.right - bay.left - (right - left) - 0.008;
                if slack < 0.06 {
                    continue;
                }
                let u = (left - bay.left - 0.004) / slack;
                assert!((-1e-4..=1.0001).contains(&u));
                bins[((u * 4.) as usize).min(3)] += 1;
            }
        }
    }
    assert!(
        bins.iter().all(|&v| v > 20),
        "shelf row alignment collapsed: {bins:?}"
    );
}

#[test]
fn bookcase_contents_fit_real_shelf_compartments_and_replay() {
    for seed in 0..96 {
        for size in [Vec3::new(0.7, 1.35, 0.28), Vec3::new(1.6, 2.1, 0.52)] {
            let mut o = audit::fixture(ObjectKind::Bookcase, seed);
            o.size = size;
            let p = parameters(&o);
            let whole = build_object(&o);
            audit::check(&o, &whole).unwrap();
            for (index, b) in p.bays.iter().enumerate() {
                for level in 0..b.levels.len() - 1 {
                    let base = b.levels[level] + p.panel_m * 0.5;
                    let ceiling = b.levels[level + 1] - p.panel_m * 0.5;
                    let (rear, front) = p.deck_limits(size.z);
                    let children = contents::placements(&o, &p, index, level);
                    check_separation(&children, b, base, ceiling, rear, front, p.open_frame);
                    for child in children {
                        let mut mesh = Assembly::default();
                        contents::build(
                            &mut mesh,
                            &o,
                            &child,
                            crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
                        );
                        let (lo, hi) = mesh.bounds();
                        assert!(
                            lo.y >= base - 1e-5 && hi.y <= ceiling,
                            "{seed}: child clips shelf"
                        );
                        assert!(
                            lo.x >= b.left && hi.x <= b.right && lo.z >= rear && hi.z <= front,
                            "{seed}: child escapes bay: {lo:?}/{hi:?}"
                        );
                        assert!((lo.y - base).abs() < 0.001, "{seed}: floating child");
                    }
                }
            }
            let replay = build_object(&o);
            for (key, mesh) in whole.parts {
                assert_eq!(mesh.positions, replay.parts[&key].positions);
                assert_eq!(mesh.indices, replay.parts[&key].indices);
            }
        }
    }
}

#[test]
fn open_rack_rails_bear_every_deck_and_braces_meet_the_rear_uprights() {
    let mut patterns = [0; 3];
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::Bookcase, seed);
        o.size = if seed % 2 == 0 {
            Vec3::new(0.64, 1.84, 0.26)
        } else {
            Vec3::new(1.76, 1.32, 0.5)
        };
        let p = parameters(&o);
        let archived = parameters_at(&o, 256);
        assert!(archived.rack.is_none());
        assert_eq!(p.open_frame, archived.open_frame);
        let Some(rack) = &p.rack else {
            assert_eq!(
                serde_json::to_value(&p).unwrap(),
                serde_json::to_value(&archived).unwrap()
            );
            continue;
        };
        patterns[rack.bracing as usize] += 1;
        let (rear, front) = p.deck_limits(o.size.z);
        let mut supports = Assembly::default();
        rack.build_supports(&mut supports, &o, &p);
        assert_eq!(supports.parts.len(), 1);
        let g = supports.parts.values().next().unwrap();
        let mut members = g.positions.as_chunks::<24>().0.iter().map(|vertices| {
            vertices.iter().map(|&v| Vec3::from(v)).fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo, hi), v| (lo.min(v), hi.max(v)),
            )
        });
        let deck_count: usize = p.bays.iter().map(|b| b.levels.len()).sum();
        for b in &p.bays {
            for &level in &b.levels {
                for (x0, x1) in [
                    (b.left - rack.bearing_m, b.left),
                    (b.right, b.right + rack.bearing_m),
                ] {
                    let (lo, hi) = members.next().unwrap();
                    // Rail top meets the underside, underneath its projecting end.
                    assert!((hi.y - (level - p.panel_m * 0.5)).abs() < 1e-5 && lo.y > 0.);
                    assert!((lo.x - x0).abs() < 1e-5 && (hi.x - x1).abs() < 1e-5);
                    assert!(lo.z < rear && hi.z > front);
                    assert!(
                        (lo.z - (-o.size.z * 0.5 + rack.brace_depth_m + rack.post_depth_m)).abs()
                            < 1e-5
                    );
                    assert!((hi.z - (o.size.z * 0.5 - rack.post_depth_m)).abs() < 1e-5);
                }
            }
        }
        let mut braces = 0;
        let rear_post = -o.size.z * 0.5 + rack.brace_depth_m;
        for (lo, hi) in members {
            assert!((hi.z - rear_post).abs() < 1e-5 && (lo.z + o.size.z * 0.5).abs() < 1e-5);
            assert!(lo.y > 0. && hi.y < o.size.y && hi.z < rear);
            // Each end overlaps the width of a post with a real bearing area.
            for x in [lo.x, hi.x] {
                assert!(std::iter::once(-o.size.x * 0.5)
                    .chain(p.bays.iter().map(|b| b.right))
                    .any(|left| x >= left - 1e-5 && x <= left + rack.post_width_m + 1e-5));
            }
            braces += 1;
        }
        assert_eq!(
            braces,
            match rack.bracing {
                RackBracing::Diagonal => 1,
                RackBracing::Alternating => p.bays.len(),
                RackBracing::Stretchers => 2,
            }
        );
        assert_eq!(g.indices.len() / 3, 12 * (deck_count * 2 + braces));
    }
    assert!(patterns.iter().all(|&n| n > 8), "{patterns:?}");
}

/// Independent separating-axis oracle for the thickness/height section. A
/// neighbour can share an overhead footprint while touching only at its edge.
fn section(c: &contents::Content) -> [Vec2; 4] {
    let half = c.size.x * 0.5;
    let rotation = Mat2::from_angle(c.lean);
    [
        Vec2::new(-half, 0.),
        Vec2::new(half, 0.),
        Vec2::new(half, c.size.y),
        Vec2::new(-half, c.size.y),
    ]
    .map(|p| c.position.xy() + rotation * p)
}

fn signed_gap(a: [Vec2; 4], b: [Vec2; 4]) -> f32 {
    let extent = |v: [Vec2; 4], axis: Vec2| {
        let dots = v.map(|p| p.dot(axis));
        (
            dots.into_iter().fold(f32::INFINITY, f32::min),
            dots.into_iter().fold(f32::NEG_INFINITY, f32::max),
        )
    };
    let mut largest = f32::NEG_INFINITY;
    for points in [a, b] {
        for i in 0..4 {
            let axis = (points[(i + 1) % 4] - points[i]).perp().normalize();
            let (al, ah) = extent(a, axis);
            let (bl, bh) = extent(b, axis);
            largest = largest.max((bl - ah).max(al - bh));
        }
    }
    largest
}

pub(in super::super) fn check_separation(
    children: &[contents::Content],
    bay: &ShelfBay,
    base: f32,
    top: f32,
    rear: f32,
    front: f32,
    open: bool,
) {
    let mut occupied = Vec::new();
    for (i, c) in children.iter().enumerate() {
        if c.lean == 0. {
            let q = Footprint {
                center: c.position.xz(),
                half: rotated_half(c.size.xz(), c.yaw),
                yaw: c.yaw,
            };
            assert!(q.inside(Vec2::new(bay.left, rear), Vec2::new(bay.right, front), 0.));
            assert!(!occupied.iter().any(|a| q.overlaps(*a, 0.)));
            occupied.push(q);
            continue;
        }
        assert!(children
            .iter()
            .all(|b| b.lean.signum() == c.lean.signum() && b.yaw == 0.));
        let corners = section(c);
        let bearing = if corners[0].y < corners[1].y {
            corners[0]
        } else {
            corners[1]
        };
        let center = (corners[0] + corners[2]) * 0.5;
        assert!(
            (center.x - bearing.x) * c.lean.signum() < 0.,
            "book would tip away from its support"
        );
        for v in corners {
            assert!(v.x >= bay.left && v.x <= bay.right && v.y >= base - 1e-6 && v.y < top);
        }
        assert!(
            (corners
                .into_iter()
                .map(|p| p.y)
                .fold(f32::INFINITY, f32::min)
                - base)
                .abs()
                < 2e-6
        );
        for (j, other) in children[..i].iter().enumerate() {
            let gap = signed_gap(corners, section(other));
            assert!(gap >= -2e-6, "penetration {gap}");
            if i == j + 1 {
                assert!(gap < 0.0003, "unsupported gap {gap}");
                let z_overlap = ((c.position.z + c.size.z * 0.5)
                    .min(other.position.z + other.size.z * 0.5)
                    - (c.position.z - c.size.z * 0.5).max(other.position.z - other.size.z * 0.5))
                    / c.size.z.min(other.size.z);
                assert!(z_overlap > 0.8);
            }
        }
        if i == 0 {
            if let Some(stop) = &c.bookend {
                let object = audit::fixture(ObjectKind::Bookcase, c.seed);
                let mut mesh = Assembly::default();
                stop.build(&mut mesh, &object, c);
                let (lo, hi) = mesh.bounds();
                assert!((lo.y - base).abs() < 1e-5 && lo.z >= rear && hi.z <= front);
                let gap = signed_gap(
                    corners,
                    [
                        lo.xy(),
                        Vec2::new(hi.x, lo.y),
                        hi.xy(),
                        Vec2::new(lo.x, hi.y),
                    ],
                );
                assert!(
                    (-2e-6..0.001).contains(&gap),
                    "missing bookend contact: {gap}"
                );
            } else {
                assert!(!open);
                let gap = if c.lean > 0. {
                    corners
                        .iter()
                        .map(|p| p.x - bay.left)
                        .fold(f32::INFINITY, f32::min)
                } else {
                    corners
                        .iter()
                        .map(|p| bay.right - p.x)
                        .fold(f32::INFINITY, f32::min)
                };
                assert!(
                    (0.0..0.0004).contains(&gap),
                    "missing divider contact: {gap}"
                );
            }
        } else {
            assert!(c.bookend.is_none());
        }
    }
}

#[test]
fn leaning_runs_and_shared_editions_are_distinct_repeatable_choices() {
    let (mut rows, mut left, mut right, mut ends, mut dividers, mut series, mut plain_series) =
        (0, 0, 0, 0, 0, 0, 0);
    let mut max_lean: f32 = 0.;
    for seed in 0..192 {
        let o = audit::fixture(ObjectKind::Bookcase, seed);
        let p = parameters(&o);
        for (bay, b) in p.bays.iter().enumerate() {
            for level in 0..b.levels.len() - 1 {
                let row = contents::placements(&o, &p, bay, level);
                if row.len() < 2 || !row[0].upright {
                    continue;
                }
                rows += 1;
                let first = &row[0];
                if first.lean != 0. {
                    left += usize::from(first.lean > 0.);
                    right += usize::from(first.lean < 0.);
                    ends += usize::from(first.bookend.is_some());
                    dividers += usize::from(first.bookend.is_none());
                    max_lean = max_lean.max(row.last().unwrap().lean.abs());
                }
                let matched = row
                    .iter()
                    .filter(|c| c.edition.is_some())
                    .collect::<Vec<_>>();
                if let Some(sample) = matched.first() {
                    series += 1;
                    plain_series += usize::from(first.lean == 0.);
                    assert!(
                        matched.len() >= 2
                            && matched.iter().all(|b| b.edition == sample.edition
                                && b.size.y == sample.size.y
                                && b.size.z == sample.size.z)
                    );
                }
            }
        }
    }
    println!("bookcase run audit: rows={rows}, lean_left={left}, lean_right={right}, bookends={ends}, dividers={dividers}, editions={series}, upright_editions={plain_series}, max_lean_degrees={}",max_lean.to_degrees());
    assert!(left * 10 > rows && right * 10 > rows && (left + right) * 10 < rows * 7);
    assert!(ends * 14 > rows && dividers * 14 > rows);
    assert!(series * 4 > rows && plain_series * 10 > rows && max_lean.to_degrees() > 22.);
}

#[test]
fn binding_fits_both_orientations_with_metric_uvs_and_a_bounded_mesh() {
    let mut min = usize::MAX;
    let mut max = 0;
    let mut finishes = std::collections::BTreeSet::new();
    for seed in 0..96 {
        let mut o = audit::fixture(ObjectKind::Books, seed);
        o.size = Vec3::new(0.022 + seed as f32 * 0.00023, 0.235, 0.183);
        let mut a = Assembly::default();
        binding::volume(
            &mut a,
            seed,
            None,
            o.size,
            Transform::IDENTITY,
            crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
        );
        let n = audit::check(&o, &a).unwrap().triangles;
        min = min.min(n);
        max = max.max(n);
        let (lo, hi) = a.bounds();
        assert!(((hi - lo) - o.size).abs().max_element() < 1e-6);
        assert!(a.parts.keys().all(|(_, k)| part_label(k) == "books"));
        finishes.extend(a.parts.keys().map(|(s, _)| *s));
        let size = o.size;
        o.size = Vec3::new(size.y, size.x, size.z);
        let tf = Transform::from_xyz(-size.y * 0.5, size.x * 0.5, 0.)
            .with_rotation(Quat::from_rotation_z(-FRAC_PI_2));
        let mut flat = Assembly::default();
        binding::volume(
            &mut flat,
            seed,
            None,
            size,
            tf,
            crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
        );
        assert_eq!(audit::check(&o, &flat).unwrap().triangles, n);
        assert!(flat.bounds().0.y.abs() < 1e-6);
    }
    println!(
        "binding audit across 96 seeds: {min}..{max} triangles, {} surfaces",
        finishes.len()
    );
    assert!(min >= 24 && max <= 180 && finishes.len() >= 5);
}

#[test]
fn shelf_jacket_is_one_outward_chart_across_both_boards_and_rounded_spine() {
    use crate::scene::procedural_indoor::materials::paper::jacket;
    let version = jacket::INTRODUCED;
    let (edition, slot) = (0..100)
        .find_map(|seed| jacket::slot(version, seed, false).map(|s| (seed, s)))
        .unwrap();
    let label = format!("books#finish{slot}#uv_local");
    for seed in [3, 15] {
        let size = Vec3::new(0.032, 0.26, 0.18);
        let mut shelf = Assembly::default();
        binding::volume(
            &mut shelf,
            seed,
            Some(edition),
            size,
            Transform::IDENTITY,
            version,
        );
        let g = &shelf.parts[&(Surface::PrintedPaper, label.clone())];
        assert_eq!(g.indices.len(), 7 * 6);
        assert!(g.normals[0][0] < -0.99 && g.normals[24][0] > 0.99);
        let mut u = 0.;
        for (i, uv) in g.uvs.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(uv[0], [u, 1.]);
            assert_eq!(uv[3], [u, 0.]);
            u = uv[1][0];
            assert!(u > uv[0][0]);
            assert_eq!(uv[2], [u, 0.]);
            match i {
                0 => assert_eq!(u, jacket::SPINE[0]),
                5 => assert_eq!(u, jacket::SPINE[1]),
                6 => assert_eq!(u, 1.),
                _ => {}
            }
        }
        let mut archive = Assembly::default();
        binding::volume(
            &mut archive,
            seed,
            Some(edition),
            size,
            Transform::IDENTITY,
            version - 1,
        );
        assert!(!archive
            .parts
            .keys()
            .any(|(surface, _)| *surface == Surface::PrintedPaper));
        assert_eq!(shelf.bounds(), archive.bounds());
    }
}

#[test]
fn embedded_storage_boxes_follow_the_room_version_like_standalone_boxes() {
    use crate::scene::procedural_indoor::objects::utilities::boxes::{
        construction, StorageConstruction,
    };

    let case = audit::fixture(ObjectKind::Bookcase, 91);
    let cartons = crate::scene::procedural_indoor::materials::paper::packing::VERSION;
    let box_object = (0..64)
        .map(|seed| IndoorObject {
            kind: ObjectKind::StorageBox,
            finish_seed: None,
            size: Vec3::new(0.38, 0.24, 0.28),
            seed,
            ..case.clone()
        })
        .find(|o| matches!(construction(o, cartons), StorageConstruction::Carton(_)))
        .unwrap();
    let child = contents::Content {
        kind: box_object.kind,
        upright: false,
        seed: box_object.seed,
        size: box_object.size,
        position: Vec3::ZERO,
        yaw: 0.,
        lean: 0.,
        edition: None,
        jacket_slot: None,
        series_mark: None,
        bookend: None,
        file: None,
    };
    for version in [cartons - 1, cartons, 439, 440] {
        let mut nested = Assembly::default();
        contents::build(&mut nested, &case, &child, version);
        let direct = build_object_at_version(&box_object, None, version);
        assert!(nested.parts.keys().eq(direct.parts.keys()));
        for (key, actual) in nested.parts {
            let expected = &direct.parts[&key];
            assert_eq!(actual.positions, expected.positions);
            assert_eq!(actual.indices, expected.indices);
            assert_eq!(actual.uvs, expected.uvs);
        }
    }
}

#[test]
fn sharing_and_trim_sizes_vary_without_emptying_the_case_or_coupling_to_the_finish() {
    #[derive(Default, Debug)]
    struct Count {
        bays: usize,
        occupied: usize,
        pieces: usize,
        mixed: usize,
        left: usize,
        right: usize,
        files: usize,
        books: usize,
        low: usize,
        tall: usize,
        on_limit: usize,
        leaning: usize,
    }
    let census = |version| {
        let mut n = Count::default();
        for seed in 0..512 {
            let o = audit::fixture(ObjectKind::Bookcase, seed);
            let p = parameters_at(&o, version);
            let mut stock = contents::Inventory::new(&o, &p, version);
            for (index, b) in p.bays.iter().enumerate() {
                for level in 0..b.levels.len() - 1 {
                    let base = b.levels[level] + p.panel_m * 0.5;
                    let top = b.levels[level + 1] - p.panel_m * 0.5;
                    let (rear, front) = p.deck_limits(o.size.z);
                    let children = stock.shelf(index, level);
                    check_separation(children, b, base, top, rear, front, p.open_frame);
                    n.bays += 1;
                    n.occupied += usize::from(!children.is_empty());
                    n.pieces += children.len();
                    let mut uses = 0u32;
                    for item in children {
                        if item.file.is_some() {
                            n.files += 1;
                            uses |= 1;
                        } else if item.upright {
                            n.books += 1;
                            n.low += usize::from(item.size.y < 0.55 * (top - base - 0.006));
                            n.tall += usize::from(item.size.y > 0.95 * (top - base - 0.006));
                            n.on_limit += usize::from(item.size.y == 0.37 || item.size.z == 0.31);
                            n.leaning += usize::from(item.lean != 0.);
                            uses |= 2;
                        } else {
                            uses |= match item.kind {
                                ObjectKind::Books => 4,
                                ObjectKind::Vase => 8,
                                ObjectKind::StorageBox => 16,
                                _ => unreachable!(),
                            };
                        }
                    }
                    n.mixed += usize::from(uses.count_ones() > 1);
                    if uses & 3 != 0 && uses & !3 != 0 {
                        if children[0].position.x < children.last().unwrap().position.x {
                            n.left += 1;
                        } else {
                            n.right += 1;
                        }
                    }
                }
            }
        }
        n
    };
    let a = census(stock::INTRODUCED - 1);
    let b = census(stock::INTRODUCED);
    eprintln!("512 shelf units before {a:?}, after {b:?}");
    assert_eq!(a.mixed, 0);
    assert_eq!(a.bays, b.bays);
    assert!(b.mixed * 8 > b.occupied && b.left * 3 > b.right && b.right * 3 > b.left);
    assert!(b.occupied * 100 >= a.occupied * 95 && b.pieces * 10 >= a.pieces * 8);
    assert!(b.files > 250 && b.books > 3000 && b.leaning * 10 > b.books);
    assert!(b.low * 10 > b.books && b.tall * 50 > b.books && b.on_limit == 0);
    for seed in 0..16 {
        let mut o = audit::fixture(ObjectKind::Bookcase, seed);
        let contents = audit::program(&o)["contents"].clone();
        assert!(!contents.as_array().unwrap().is_empty());
        o.finish_seed = Some(82 + seed);
        assert_eq!(contents, audit::program(&o)["contents"]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;

#[test]
fn independent_books_do_not_repeat_a_print_within_a_row() {
    use crate::scene::procedural_indoor::materials::paper::jacket;
    let (mut titles, mut printed, mut sets, mut repeated) = (0, 0, 0, 0);
    for seed in 0..512 {
        let o = audit::fixture(ObjectKind::Bookcase, seed);
        let p = parameters(&o);
        let mut stock = contents::Inventory::new(&o, &p, stock::INTRODUCED);
        for (i, bay) in p.bays.iter().enumerate() {
            for level in 0..bay.levels.len() - 1 {
                let row = stock.shelf(i, level);
                let mut before = std::collections::BTreeSet::new();
                let mut now = std::collections::BTreeSet::new();
                for series in row.chunk_by(|a, b| a.edition.is_some() && a.edition == b.edition) {
                    let first = &series[0];
                    if !first.upright || first.file.is_some() {
                        assert!(first.jacket_slot.is_none());
                        continue;
                    }
                    titles += 1;
                    if let Some(slot) = jacket::slot(
                        stock::INTRODUCED,
                        first.edition.unwrap_or(first.seed),
                        false,
                    ) {
                        repeated += usize::from(!before.insert(slot));
                    }
                    assert!(series
                        .iter()
                        .all(|book| book.jacket_slot == first.jacket_slot));
                    if let Some(slot) = first.jacket_slot {
                        assert!(
                            now.insert(slot),
                            "{seed} bay {i} shelf {level} reused {slot}"
                        );
                        printed += 1;
                        sets += usize::from(series.len() > 1);
                    }
                }
            }
        }
    }
    eprintln!("upright titles={titles} printed={printed} printed sets={sets} uncoordinated duplicate slots={repeated}");
    assert!(repeated > 100 && sets > 100 && printed * 10 > titles * 7 && printed * 10 < titles * 8);
}
