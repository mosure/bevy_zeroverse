use super::*;
use crate::scene::procedural_indoor::gi::{tests::daylight_floor, BakeSettings, LocalLight};

#[test]
fn tied_surfaces_keep_the_median_material_and_clip_at_the_exact_limit() {
    let mut scene = daylight_floor();
    // Overlapping surfaces with distinguishable source indices in
    // different leaves. Probe classification still uses the median tree.
    let floor = scene.triangles.clone();
    for _ in 0..16 {
        scene.triangles.extend(&floor);
    }
    drop(scene.build_bvh());
    let tree = Index::build(&scene.triangles, false).unwrap();
    for x in [-1.0, -0.0, 0.0, 1.0] {
        let direction = Vec3::new(x, -1., 0.02).normalize();
        let hit = scene.hit(Vec3::ZERO, direction, 30., false).unwrap();
        for limit in [hit.1.next_down(), hit.1, hit.1.next_up(), 30.] {
            let closest = scene.hit(Vec3::ZERO, direction, limit, false);
            assert_eq!(
                tree.trace::<false>(&scene, Vec3::ZERO, direction, limit),
                closest
            );
            assert_eq!(
                tree.trace::<true>(&scene, Vec3::ZERO, direction, limit)
                    .is_some(),
                closest.is_some()
            );
        }
    }
}

#[test]
fn crowded_bake_preserves_the_full_volume_and_releases_invalid_indices() {
    let mut scene = daylight_floor();
    for i in 0..8 {
        scene.lights.push(LocalLight {
            position: Vec3::new(0.5, 0.5, (i as f32 - 4.) * 0.2),
            direction: Vec3::NEG_Y,
            color: Vec3::ONE,
            candela: 1.,
            range: 3.,
            spot: false,
            inner_cos: 0.8,
            outer_cos: 0.4,
        });
    }
    let mut settings = BakeSettings {
        spacing: 0.25,
        rays_per_probe: 64,
        workers: 1,
        ..Default::default()
    };
    let expected = scene.bake(settings, 232);
    // Add a dense patch beyond the reach of every primary and shadow
    // ray. It changes the chosen acceleration path but cannot light the room.
    let reference = scene.triangles[0];
    for i in 0..65536 {
        scene.triangles.push(Triangle {
            a: Vec3::new((i % 256) as f32, 2000., (i / 256) as f32),
            ab: Vec3::X,
            ac: Vec3::Z,
            ..reference
        });
    }
    drop(scene.build_bvh());
    assert!(Index::grouped(&scene.triangles, GROUP, 1, false).is_none());
    settings.workers = 8;
    let actual = scene.bake(settings, 232);
    assert_eq!(actual.values, expected.values);
    assert_eq!(
        actual.statistics.traced_primary_rays,
        expected.statistics.traced_primary_rays
    );
    assert!(scene.transport_tree.get().is_none());
    let index = scene.cpu_index.get().unwrap().as_ref().unwrap();
    assert!(index.resident_bytes() <= MAX_BYTES);
    assert!(matches!(index.leaves, leaves::Leaves::Packed(_)));
    let mut sources = index.leaves.sources();
    sources.sort_unstable();
    assert!(sources.iter().copied().eq(0..scene.triangles.len() as u32));
    drop(scene.build_bvh());
    assert!(scene.cpu_index.get().is_none());
}

#[test]
fn long_thin_edges_keep_the_reference_visibility_at_room_scale() {
    // Two diffuse paths from gym 268. On the long edge of a tray and the
    // slender edge of a rail, f32 barycentric acceptance can disagree with
    // clipping against the triangle's own box. Whether the other geometry
    // broadens the original leaf matters for both paths.
    for (origin, direction, a, ab, ac) in [
        (
            Vec3::new(12.568726, -0.0020001144, -12.440767),
            Vec3::new(0.35180023, 0.41826597, 0.8374307),
            Vec3::new(-6.2508764, 1.0735149, -10.106611),
            Vec3::new(19.800148, 0.13630629, 0.),
            Vec3::new(19.800148, 0., 0.),
        ),
        (
            Vec3::new(0.8272276, 5.223414, -5.2502346),
            Vec3::new(-0.14104913, -0.41796875, -0.89744484),
            Vec3::new(-2.5993032, 3.170551, -9.655588),
            Vec3::new(2.7328753, -0.0025906563, -0.008371353),
            Vec3::new(2.7328753, 0., 0.),
        ),
    ] {
        for expanded in [false, true] {
            let mut scene = daylight_floor();
            let target = Triangle {
                a,
                ab,
                ac,
                ..scene.triangles[0]
            };
            scene.triangles.clear();
            scene.triangles.push(target);
            let small = Triangle {
                ab: ab * 0.25,
                ac: ac * 0.25,
                ..target
            };
            scene.triangles.extend([small; 6]);
            scene.triangles.push(if expanded {
                Triangle {
                    a: a + ac + Vec3::splat(0.3),
                    ..small
                }
            } else {
                small
            });
            for n in 0..24 {
                scene.triangles.push(Triangle {
                    a: a + Vec3::X * (50. + n as f32),
                    ..target
                });
            }
            drop(scene.build_bvh());
            let tree = Index::build(&scene.triangles, false).unwrap();
            let expected = scene.hit(origin, direction, 20., false);
            assert_eq!(expected.is_some(), expanded);
            assert_eq!(
                tree.trace::<true>(&scene, origin, direction, 20.).is_some(),
                expanded
            );
            assert_eq!(
                tree.trace::<false>(&scene, origin, direction, 20.),
                expected
            );
        }
    }
}

#[test]
fn grouped_roots_keep_global_indices_and_respect_the_memory_limit() {
    let mut scene = daylight_floor();
    let floor = scene.triangles.clone();
    for n in 1..=16 {
        scene.triangles.extend(floor.iter().copied().map(|mut t| {
            t.a.y -= n as f32 * 2.0;
            t
        }));
    }
    drop(scene.build_bvh());
    let triangles = &scene.triangles;
    for chunks in [2, 4] {
        let group = triangles.len().div_ceil(chunks);
        let index = Index::grouped(triangles, group, MAX_BYTES, false).unwrap();
        assert_eq!(index.branches[0].active.count_ones(), chunks as u32);
        let bytes = index.resident_bytes();
        assert!(Index::grouped(triangles, group, bytes - 1, false).is_none());
        assert!(Index::grouped(triangles, group, bytes, false).is_some());
        for n in 0..=16 {
            let origin = -Vec3::Y * (n as f32 * 2.);
            let d = Vec3::new(0.1, -1., 0.02).normalize();
            let expected = scene.hit(origin, d, 10., false).unwrap();
            assert_eq!(index.trace::<false>(&scene, origin, d, 10.), Some(expected));
            assert!(index.trace::<true>(&scene, origin, d, expected.1).is_none());
            assert!(index
                .trace::<true>(&scene, origin, d, expected.1.next_up())
                .is_some());
        }
    }
}

#[test]
fn cold_small_and_low_ray_volumes_skip_the_index() {
    let settings = BakeSettings::default();
    assert!(!Index::worthwhile(65535, 1000, settings));
    assert!(!Index::worthwhile(1_800_000, 0, settings));
    assert!(!Index::worthwhile(
        1_800_000,
        512,
        BakeSettings {
            rays_per_probe: 8,
            ..settings
        }
    ));
    assert!(Index::worthwhile(1_800_000, 3000, settings));
    assert!(!Index::worthwhile(4 * GROUP + 1, usize::MAX, settings));
}
