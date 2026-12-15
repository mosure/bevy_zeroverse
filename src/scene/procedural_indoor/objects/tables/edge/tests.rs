use super::*;
use crate::scene::procedural_indoor::objects::audit;
use std::collections::{BTreeMap, HashMap};

fn desk(seed: u64, size: Vec3) -> IndoorObject {
    let mut o = audit::fixture(ObjectKind::Desk, seed);
    o.size = size;
    o.variant = 2;
    o.finish_seed = Some(seed);
    o
}

// Count edges by exact position, across material and UV chart boundaries.
// A T-junction, a hole or a duplicate internal surface must fail this check.
fn check_stock(o: &IndoorObject) -> WorktopProfile {
    let p = parameters(o);
    let poly = outline(o);
    let fit = worktop_profile(o, &p).unwrap();
    let mut a = Assembly::default();
    TopStock::sample(o, &p, INTRODUCED).single_piece(&mut a, o, &p, &poly);
    audit::check(o, &a).unwrap();
    let mut edges = HashMap::new();
    let mut flat = Vec::new();
    let mut area = 0.;
    for g in a.parts.values() {
        for tri in g.indices.as_chunks::<3>().0 {
            let pts = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
            let [x, y, z] = pts;
            let normal = (y - x).cross(z - x);
            let smooth: Vec3 = tri
                .iter()
                .map(|&i| Vec3::from_array(g.normals[i as usize]))
                .sum();
            assert!(normal.dot(smooth) > 0., "inverted {pts:?} on {}", o.seed);
            let [s, t, u] = tri.map(|i| Vec2::from_array(g.uvs[i as usize]));
            assert!(
                (t - s).perp_dot(u - s).abs() > 1e-12,
                "collapsed chart on {} {pts:?}",
                o.seed
            );
            assert!(!pts.iter().all(|q| q.y == o.size.y - p.top_thickness));
            if pts.iter().all(|q| q.y == o.size.y) {
                area += 0.5 * normal.y;
                flat.push(y.xz());
                flat.push(z.xz());
            }
            let keys = pts.map(|q| q.to_array().map(|f| if f == 0. { 0 } else { f.to_bits() }));
            for (a, b) in keys.iter().zip(keys.iter().cycle().skip(1)) {
                let (count, balance) = edges.entry((*a.min(b), *a.max(b))).or_insert((0, 0));
                *count += 1;
                *balance += if a < b { 1 } else { -1 };
            }
        }
    }
    assert!(
        edges.values().all(|&v| v == (2, 0)),
        "open stock on {}",
        o.seed
    );
    for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        let n = -(b - a).normalize().perp();
        let loss = flat
            .iter()
            .map(|v| n.dot(a - *v))
            .fold(f32::INFINITY, f32::min);
        assert!(
            (loss - fit.run_m).abs() < 0.000005 && loss <= 0.012001,
            "loss {loss} for {} {fit:?}",
            o.seed
        );
    }
    let face = Perimeter::new(&poly).face(fit.run_m);
    let exact = crate::scene::procedural_indoor::envelope::polygon::area(&face);
    assert!(
        (area - exact).abs() < 1e-5,
        "area {area} vs {exact} on {}",
        o.seed
    );
    assert!(fit.run_m > 0. && fit.lower_run_m > 0. && fit.backing_bevel_m > 0.);
    fit
}

#[test]
fn fitted_edges_keep_the_placement_allowance_even_at_the_long_ends() {
    let o = desk(
        3_575_511_109_414_566_235,
        Vec3::new(1.6844614, 0.7636689, 0.5645772),
    );
    let p = parameters(&o);
    let poly = outline(&o);
    let (_, old_scale) = top::slab_profile(&o, &p, &poly);
    assert!(poly
        .iter()
        .zip(poly.iter().cycle().skip(1))
        .any(|(&a, &b)| {
            let n = -(b - a).normalize().perp();
            let point = (a + b) * 0.5 - n * 0.0121;
            (1. - old_scale) * n.dot(a) > 0.024 && supports_outline(&poly, point, point, 0.)
        }));
    check_stock(&o);
}

#[test]
fn almost_symmetric_veneer_cuts_stay_watertight_on_both_sides() {
    // 467088, desk 15. A cut snapped on one side used to split a rim
    // triangle only a few ulps away from the vertex on the opposite side.
    let o = desk(
        11_922_613_688_393_316_845,
        Vec3::new(1.4283432, 0.732143, 0.5695138),
    );
    assert_eq!(parameters(&o).top_surface, Surface::Wood);
    check_stock(&o);
}

#[test]
fn sampled_stocks_are_closed_across_finishes_axes_and_aspects() {
    // Cover an unselected cohort first. Then explicitly exercise the
    // rarer stock and cutter pairs without changing their probabilities.
    let mut first = BTreeMap::new();
    let sizes = [
        Vec3::new(2.7, 0.74, 0.48),
        Vec3::new(0.65, 0.81, 1.83),
        Vec3::new(0.35, 0.48, 0.34),
    ];
    for seed in 0..2048 {
        let o = desk(seed, sizes[0]);
        let p = parameters(&o);
        let shape = worktop_profile(&o, &p).unwrap().shape;
        let witness = *first.entry((p.top_surface, shape as u8)).or_insert(seed);
        if seed < 192 || witness == seed {
            for size in sizes {
                assert_eq!(check_stock(&desk(seed, size)).shape, shape);
            }
        }
        if seed >= 191 && first.len() == 12 {
            break;
        }
    }
    eprintln!("first sampled stock/shape seeds {first:?}");
    assert_eq!(first.len(), 12);
}

#[test]
#[ignore = "installed worktop survey across 264 furnished rooms"]
fn installed_worktops_have_closed_edges_and_varied_profiles() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let mut finishes = BTreeMap::new();
    let mut widths = Vec::new();
    for i in 0..264usize {
        let layout = if i < 132 {
            IndoorLayout::Mixed
        } else {
            IndoorLayout::PROFILES[(i - 132) % IndoorLayout::PROFILES.len()]
        };
        let room = IndoorManifest::generate_with_humans(
            467000 + i as u64,
            layout,
            [0.32, 0.65, 0.90][(i + i / 33) % 3],
            0,
            [0., 0.25, 0.60, 0.85][i % 4],
        )
        .unwrap();
        for o in &room.objects {
            if !matches!(
                o.kind,
                ObjectKind::Desk
                    | ObjectKind::Table
                    | ObjectKind::CoffeeTable
                    | ObjectKind::SideTable
            ) {
                continue;
            }
            let p = parameters(o);
            if single(o, &p) {
                let profile = check_stock(o);
                widths.push(profile.run_m * 1000.);
                finishes.entry(p.top_surface).or_insert([0usize; 3])[profile.shape as usize] += 1;
            }
        }
    }
    widths.sort_unstable_by(f32::total_cmp);
    assert!(widths.len() > 500);
    assert_eq!(finishes.len(), 4);
    let counts = finishes.values().fold([0usize; 3], |acc, row| {
        std::array::from_fn(|i| acc[i] + row[i])
    });
    assert!(counts.into_iter().all(|n| n > widths.len() / 10));
    eprintln!("installed chamfer, roundover, undercut {finishes:?}, total {counts:?}, widths in mm p05/p50/p95 {:?}", [5,50,95].map(|q|widths[widths.len()*q/100]));
}
