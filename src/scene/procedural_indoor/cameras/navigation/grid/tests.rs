use super::*;
use crate::scene::procedural_indoor::layout::{stream, IndoorLayout};
use rand::Rng;

fn scalar(scene: &IndoorManifest, a: Vec3, b: Vec3, obstacles: &[(Vec3, Vec3)]) -> bool {
    !obstacles
        .iter()
        .any(|&(lo, hi)| segment_hits_box(a, b, lo, hi))
        && scene
            .envelope
            .as_ref()
            .is_none_or(|e| e.segment_clear(scene.room_size, a, b, CAMERA_CLEARANCE))
}

#[test]
fn vertical_bands_include_contact_and_exclude_adjacent_open_heights() {
    let mut scene = IndoorManifest::generate(17, IndoorLayout::Mixed, 0.65, 0).unwrap();
    scene.envelope = None;
    let obstacles = [
        (Vec3::new(-1., 0.5, 0.), Vec3::new(0., 1., 1.)),
        (Vec3::new(0., 2., 0.), Vec3::new(1., 2.5, 1.)),
        // Same height, but outside the horizontal segment.
        (Vec3::new(1., 1., 1.), Vec3::new(2., 2., 2.)),
    ];
    let heights = [0.5, 1., 1f32.next_up(), 1.5, 2f32.next_down(), 2., 2.5];
    for y in heights {
        let a = Vec3::new(-0.28, y, 0.);
        let b = Vec3::new(0., y, 0.);
        for (a, b) in [(a, b), (b, a)] {
            let band = Band::level(&scene, a, b, obstacles.iter().copied());
            assert_eq!(band.at(y), Some(y > 1. && y < 2.));
            for h in heights {
                if let Some(result) = band.at(h) {
                    assert_eq!(result, scalar(&scene, a.with_y(h), b.with_y(h), &obstacles));
                }
            }
        }
    }
}

#[test]
fn cached_search_matches_full_sweeps_across_rooms_and_repeated_height_changes() {
    use crate::scene::procedural_indoor::cameras::clearance::Clearance;
    let mut found = 0;
    let mut missed = 0;
    let mut reused = 0;
    for seed in [17, 235, 762, 4769, 5905, 7302] {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.95, 0, 0.85).unwrap();
        let clearance = Clearance::default();
        let pad = Vec3::splat(CAMERA_CLEARANCE);
        let obstacles = clearance
            .bounds(&scene)
            .iter()
            .map(|&(lo, hi)| (lo - pad, hi + pad))
            .collect::<Vec<_>>();
        let mut cached = Search::default();
        let mut rng = stream(seed, 6);
        for _ in 0..32 {
            let cell = |p: Vec2| ((p.x / 0.28).round() as i32, (p.y / 0.28).round() as i32);
            let mut next = || {
                cell(
                    scene.room_size.xz()
                        * Vec2::new(rng.random_range(-0.39..0.39), rng.random_range(-0.39..0.39)),
                )
            };
            let a = next();
            let b = next();
            for y in [1.4, 1.5, 0.9, 1.4] {
                let point = |(x, z): Cell| Vec3::new(x as f32 * 0.28, y, z as f32 * 0.28);
                let inside = |p: Vec3| {
                    p.x.abs() < scene.room_size.x * 0.5 - 0.5
                        && p.z.abs() < scene.room_size.z * 0.5 - 0.5
                };
                let expected = Search::default().path(a, b, y, |p, q| {
                    let (p, q) = (point(p), point(q));
                    reused += 1;
                    Band {
                        lo: y,
                        hi: y,
                        clear: inside(p) && inside(q) && scalar(&scene, p, q, &obstacles),
                    }
                });
                let actual = cached.path(a, b, y, |p, q| {
                    let (p, q) = (point(p), point(q));
                    reused -= 1;
                    if !inside(p) || !inside(q) {
                        return Band::blocked();
                    }
                    Band::level(
                        &scene,
                        p,
                        q,
                        clearance
                            .near(&scene, p, q, CAMERA_CLEARANCE)
                            .iter()
                            .map(|&(lo, hi)| (lo - pad, hi + pad)),
                    )
                });
                assert_eq!(actual, expected, "seed {seed} {a:?} → {b:?}, y={y}");
                if actual.is_some() {
                    found += 1;
                } else {
                    missed += 1;
                }
            }
        }
    }
    assert!(
        found > 0 && missed > 0 && reused > 0,
        "{found} found, {missed} missed, {reused} reused"
    );
}

#[test]
fn sloped_and_stepped_shell_reuses_clear_heights_but_keeps_exact_contacts() {
    use crate::scene::procedural_indoor::envelope::FloorPatch;
    let mut scene =
        IndoorManifest::generate_with_humans(202, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.room_size = Vec3::new(6., 4., 6.);
    let shell = scene.envelope.as_mut().unwrap();
    shell.footprint = vec![
        Vec2::new(-3., -3.),
        Vec2::new(3., -3.),
        Vec2::new(3., 3.),
        Vec2::new(-3., 3.),
    ];
    shell.ceiling_drop = Vec2::new(0.85, -0.45);
    let patch = |x, height| FloorPatch {
        min: Vec2::new(x, -1.),
        max: Vec2::new(x + 0.04, 1.),
        height,
    };
    shell.floor_patches = vec![patch(-0.11, 0.81), patch(0.02, -0.2)];
    shell.soffits = vec![patch(0.09, 2.2)];
    let mut heights = vec![0., 0.5, 1.2, 1.4, 1.8, 2.3, 3., 3.9];
    for y in [0.81 + CAMERA_CLEARANCE, 2.2 - CAMERA_CLEARANCE] {
        heights.extend([y.next_down(), y, y.next_up()]);
    }
    // First edge crosses the interiors of three narrow patches. The
    // second misses all three and the last crosses the wall clearance.
    for z in [0., 1.5, 2.48] {
        let a = Vec3::new(-0.14, 1.4, z);
        let b = a + Vec3::splat(0.28).with_y(0.);
        for (a, b) in [(a, b), (b, a)] {
            let band = Band::level(&scene, a, b, std::iter::empty());
            for h in [1.2, 1.8] {
                assert_eq!(band.at(h), Some(z < 2.));
            }
            for &y in &heights {
                let band = Band::level(&scene, a.with_y(y), b.with_y(y), std::iter::empty());
                assert!(band.at(y).is_some());
                for &h in &heights {
                    if let Some(clear) = band.at(h) {
                        assert_eq!(
                            clear,
                            scalar(&scene, a.with_y(h), b.with_y(h), &[]),
                            "edge {a} to {b} cached at {y}, reused at {h}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn long_corridor_keeps_parents_through_evictions_and_honors_search_limit() {
    let mut search = Search::default();
    let corridor = |_: Cell, (_, z): Cell| Band {
        clear: z == 0,
        ..Band::blocked()
    };
    let mut expected: Vec<_> = (-100..=100).map(|x| (x, 0)).collect();
    for _ in 0..2 {
        assert_eq!(
            search
                .path(expected[0], *expected.last().unwrap(), 1.2, corridor)
                .unwrap(),
            expected
        );
        expected.reverse();
    }
    assert!(search.path((0, 0), (5000, 0), 1.2, corridor).is_none());
    assert!(search.visits.len > 4096);
}
