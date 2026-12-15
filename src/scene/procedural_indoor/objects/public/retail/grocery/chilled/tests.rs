use super::*;
use crate::scene::procedural_indoor::objects::audit;
#[test]
fn archived_cold_stock_stays_on_its_shelf_clear_of_neighbors_and_the_air_return() {
    let mut levels = std::collections::BTreeSet::new();
    let mut shapes = [false; 3];
    for seed in 0..128 {
        let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
        o.variant |= REFRIGERATED;
        for (width, height, depth) in [(1., 1.15, 0.64), (2.68, 1.94, 0.93)] {
            o.size = Vec3::new(width, height, depth);
            let case = refrigerated_case(&o).unwrap();
            levels.insert(case.levels);
            let products = products(&o, case);
            let mut bounds: Vec<(usize, Vec2, Vec2)> = Vec::new();
            let mut seen = [false; 4];
            legacy::place(&o, case, products.map(|(_, s)| s), |sku, level, p| {
                let size = products[sku].1;
                let (sn, cs) = p.yaw.sin_cos();
                let half = (size.xz() * cs.abs() + Vec2::new(size.z, size.x) * sn.abs()) * 0.5;
                let lo = p.base.xz() - half;
                let hi = p.base.xz() + half;
                let s = case.shelf(o.size, level);
                assert!(lo.x >= -s.half_width && hi.x <= s.half_width);
                assert!(lo.y > s.back && hi.y < s.front);
                assert_eq!(p.base.y, s.top);
                assert!(size.y < s.clearance);
                for &(other_level, l, h) in &bounds {
                    assert!(
                        other_level != level || !lo.cmplt(h).all() || !hi.cmpgt(l).all(),
                        "stock overlaps at {seed}/{sku}"
                    );
                }
                bounds.push((level, lo, hi));
                seen[sku] = true;
                shapes[match products[sku].0.pack {
                    Pack::Gable => 0,
                    Pack::Tub => 1,
                    Pack::Bottle => 2,
                    _ => unreachable!(),
                }] = true;
            });
            assert!(seen.into_iter().all(|v| v) && bounds.len() <= case.facings * case.levels * 3);
        }
    }
    assert!(levels.len() >= 3 && shapes.into_iter().all(|v| v));
}

fn fixture(seed: u64, size: Vec3) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::GroceryDisplay, seed);
    o.variant |= REFRIGERATED;
    o.size = size;
    o
}

#[test]
fn cold_packages_fit_the_real_shelf_and_only_lidded_tubs_can_be_stacked() {
    use std::collections::BTreeSet;
    let mut stacks = [0usize; 3];
    let mut fills = [0usize; 2];
    let mut rotations = [0usize; 2];
    let mut shelf_diversity = [0usize; 5];
    let mut pair_repeats = [0usize; 2];
    let mut archived_pairs = [0usize; 2];
    for seed in 0..192 {
        for size in [Vec3::new(1., 1.15, 0.64), Vec3::new(2.68, 1.94, 0.93)] {
            let mut o = fixture(seed, size);
            let case = refrigerated_case(&o).unwrap();
            let stock = refrigerated_stock(&o, VERSION).unwrap();
            let mut old_rows = vec![BTreeSet::new(); case.levels];
            legacy::place(&o, case, stock.package_sizes_m, |sku, level, _| {
                old_rows[level].insert(sku);
            });
            for triplet in old_rows.windows(3) {
                archived_pairs[usize::from(triplet[0] == triplet[2])] += 1;
            }
            assert!(old_rows.iter().all(|row| row.len() <= 2));
            let mut rows = vec![BTreeSet::new(); case.levels];
            let mut boxes = Vec::new();
            let mut occupied = BTreeSet::new();
            for p in &stock.packages {
                let dims = stock.package_sizes_m[p.product];
                let round = stock.package_forms[p.product] != "gable carton";
                let (sin, cos) = p.yaw_radians.sin_cos();
                let half = if round {
                    Vec2::splat(dims.x * 0.5)
                } else {
                    assert!(p.yaw_radians.abs() <= 0.19);
                    0.5 * (dims.xz() * cos.abs() + Vec2::new(dims.z, dims.x) * sin.abs())
                };
                let shelf = case.shelf(size, p.shelf);
                let lo = p.base_m - Vec3::new(half.x, 0., half.y);
                let hi = p.base_m + Vec3::new(half.x, dims.y, half.y);
                assert!(lo.x > -shelf.half_width && hi.x < shelf.half_width);
                assert!(lo.z > shelf.back && hi.z < shelf.front);
                assert!(hi.y < shelf.top + shelf.clearance);
                assert!((lo.y - (shelf.top + dims.y * p.tier as f32)).abs() < 1e-6);
                for &(l, h) in &boxes {
                    assert!(
                        !lo.cmplt(h - Vec3::splat(0.00001)).all()
                            || !hi.cmpgt(l + Vec3::splat(0.00001)).all()
                    );
                }
                boxes.push((lo, hi));
                if p.tier > 0 {
                    assert_eq!(stock.package_forms[p.product], "tub");
                    assert!(stock.packages.iter().any(|q| q.product == p.product
                        && q.shelf == p.shelf
                        && q.lane == p.lane
                        && q.tier + 1 == p.tier
                        && q.base_m.xz() == p.base_m.xz()
                        && (q.base_m.y + dims.y - p.base_m.y).abs() < 1e-6));
                }
                stacks[p.tier] += 1;
                rotations[usize::from(round && p.yaw_radians.abs() > 0.8)] += 1;
                occupied.insert((p.shelf, p.lane));
                rows[p.shelf].insert(p.product);
            }
            assert!(stock.packages.len() <= case.facings * case.levels * 3);
            assert_eq!(rows.iter().flatten().collect::<BTreeSet<_>>().len(), 4);
            fills[0] += occupied.len();
            fills[1] += case.facings * case.levels;
            for row in &rows {
                shelf_diversity[row.len()] += 1;
            }
            for triplet in rows.windows(3) {
                pair_repeats[usize::from(triplet[0] == triplet[2])] += 1;
            }
            o.yaw = 1.2;
            o.position = Vec3::new(2., 0.3, -0.4);
            assert_eq!(stock, refrigerated_stock(&o, VERSION).unwrap());
            assert!(refrigerated_stock(&o, VERSION - 1).is_none());
            o.variant &= !REFRIGERATED;
            assert!(refrigerated_stock(&o, VERSION).is_none());
        }
    }
    eprintln!("384 cases: occupied/available={fills:?}, packages by tier={stacks:?}, shelves by unique products={shelf_diversity:?}, archived different/equal={archived_pairs:?}, different/equal at two-shelf distance={pair_repeats:?}, ordinary/widely turned packs={rotations:?}");
    assert!(shelf_diversity[1..=4].iter().all(|&n| n > 10));
    assert_eq!(
        archived_pairs.iter().sum::<usize>(),
        pair_repeats.iter().sum::<usize>()
    );
    assert!(archived_pairs[1] > 15 * archived_pairs[0]);
    assert!(pair_repeats[0] > 3 * pair_repeats[1]);
    assert!(stacks[2] > 25 && rotations[1] > 150);
    assert!((0.62..0.90).contains(&(fills[0] as f32 / fills[1] as f32)));
}

#[test]
fn cold_package_tooling_varies_silhouettes_with_the_same_prints_and_mesh_budget() {
    for pack in [Pack::Tub, Pack::Bottle, Pack::Gable] {
        let dims = pack.size(0.20, 0.33, &mut stream(11, 17));
        let label = package_print::retail_label(pack.face().1, 1);
        let mesh = |body, closure| {
            let mut a = Assembly::default();
            pack.build_shaped(
                &mut a,
                Vec3::ZERO,
                dims,
                0.,
                &label,
                package::PackageShape {
                    body,
                    closure,
                    chilled: true,
                    front_u: Some(0.375),
                },
            );
            a
        };
        let original = mesh(0., 0.);
        if pack != Pack::Gable {
            // Front of the template sees the wordmark interval of the wrap.
            let side = &original.parts[&(pack.face().0, label.clone())];
            let (u, opposite) = (side.uvs[3][0], side.uvs[9][0].rem_euclid(1.));
            assert!((0.28..0.47).contains(&u) && (0.72..0.96).contains(&opposite));
        }
        for (body, closure) in [(-1., -1.), (1., -1.), (-1., 1.), (1., 1.)] {
            let varied = mesh(body, closure);
            assert_eq!(varied.parts.len(), original.parts.len());
            let mut low = Vec3::splat(f32::INFINITY);
            let mut high = Vec3::splat(f32::NEG_INFINITY);
            assert_ne!(
                varied.parts[&(pack.face().0, label.clone())].positions,
                original.parts[&(pack.face().0, label.clone())].positions
            );
            for (key, g) in &varied.parts {
                assert_eq!(g.indices, original.parts[key].indices);
                if key.1 == label {
                    assert_eq!(g.uvs, original.parts[key].uvs);
                }
                for p in g.positions.iter().copied().map(Vec3::from_array) {
                    low = low.min(p);
                    high = high.max(p);
                }
                for t in g.indices.as_chunks::<3>().0 {
                    let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                    let cross = (b - a).cross(c - a);
                    if cross.length_squared() > 1e-15 {
                        for i in t {
                            assert!(cross.dot(Vec3::from_array(g.normals[*i as usize])) > 0.);
                        }
                    }
                }
            }
            assert!(low.y.abs() < 1e-6 && (high - low - dims).abs().max_element() < 1e-6);
        }
    }
}

#[test]
#[ignore = "paired CPU measurement of completed stocked case meshes"]
fn measure_refrigerated_stock_generation() {
    use crate::scene::procedural_indoor::objects::build_object_at_version;
    use std::{hint::black_box, time::Instant};
    let objects: Vec<_> = (0..48)
        .map(|s| {
            fixture(
                s,
                Vec3::new(
                    1.50 + (s % 12) as f32 * 0.09,
                    1.38 + (s % 5) as f32 * 0.1,
                    0.72 + (s % 4) as f32 * 0.05,
                ),
            )
        })
        .collect();
    let mut samples = [Vec::new(), Vec::new()];
    let mut totals = [(0, 0); 2];
    for trial in 0..9 {
        for i in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            let mut geometry = (0, 0);
            for o in &objects {
                let a = build_object_at_version(black_box(o), None, VERSION - 1 + i as u32);
                geometry.0 += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                geometry.1 += a.parts.len();
                black_box(a);
            }
            if trial > 0 {
                samples[i].push(start.elapsed().as_secs_f64() * 1000.);
            }
            totals[i] = geometry;
        }
    }
    for i in 0..2 {
        samples[i].sort_by(f64::total_cmp);
        eprintln!(
            "case_mesh version={} cases={} triangles={} batches={} wall_ms={:?}",
            VERSION - 1 + i as u32,
            objects.len(),
            totals[i].0,
            totals[i].1,
            samples[i]
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
