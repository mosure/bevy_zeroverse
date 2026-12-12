use super::*;
use crate::scene::procedural_indoor::{
    envelope::mezzanine::{self, stair_hall::Section},
    layout::stream,
    objects::Assembly,
};
use rand::Rng;

fn rendered(m: &mezzanine::Mezzanine) -> Vec<Collider> {
    let mut a = Assembly::default();
    mezzanine::build(&mut a, m);
    let mut v = Vec::new();
    for ((_, label), g) in a.parts {
        append_geometry(
            &g,
            if label == "floor" {
                "floor"
            } else {
                "other_structure"
            },
            &mut v,
        );
    }
    v
}

#[test]
fn finished_and_visibility_stairs_agree_on_first_hits_through_and_under_the_whole_flight() {
    // Compare the actual tread migration as well as current construction.
    // Since v449 a different baluster can legitimately intercept a ray that
    // used to pass through the railing. Keep that geometry fixed in each pair.
    for version in [367, bevy_zeroverse_capture::GENERATOR_VERSION] {
        check_flights(version);
    }
}

fn check_flights(version: u32) {
    let mut totals = [[0_usize; 2]; 3];
    let mut hit_count = 0;
    let mut miss_count = 0;
    for seed in 0..48 {
        let m = Section::sample(seed).flight(seed, version);
        let mut old = Section::sample(seed).flight(seed, 366);
        if version == 367 {
            assert_eq!(
                old.construction.as_ref().unwrap().guard,
                m.construction.as_ref().unwrap().guard
            );
        } else {
            old.construction.as_mut().unwrap().guard =
                m.construction.as_ref().unwrap().guard.clone();
        }
        let mut coverage = Vec::new();
        append_stair(&m, &mut coverage);
        let banks = [rendered(&old), rendered(&m), coverage];
        let indices = banks.each_ref().map(|v| index::Index::new(v));
        for (v, sums) in banks.iter().zip(&mut totals) {
            sums[0] += v.iter().filter(|c| c.label == "floor").count();
            sums[1] += v.len();
        }
        let cast = |id: usize, origin, dir| {
            indices[id]
                .closest(&banks[id], origin, dir, 50., false)
                .map(|(j, t)| (banks[id][j].label, t))
        };
        let mut compare = |origin, dir| {
            let hit = cast(1, origin, dir);
            for backup in [0, 2] {
                let other = cast(backup, origin, dir);
                assert_eq!(
                    hit.map(|v| v.0),
                    other.map(|v| v.0),
                    "v{version} seed {seed}, bank {backup}, {origin:?}, {dir:?}: {hit:?}/{other:?}"
                );
                if let (Some((_, p)), Some((_, q))) = (hit, other) {
                    assert!(
                        (p - q).abs() < 0.0005,
                        "v{version} seed {seed}, bank {backup}, {origin:?}, {dir:?}: {hit:?}/{other:?}"
                    );
                }
            }
            if hit.is_some() {
                hit_count += 1;
            } else {
                miss_count += 1;
            }
        };
        let axis = 2 * m.stair_axis;
        let up = Vec3::AXES[axis] * if m.ascending_positive() { 1. } else { -1. };
        let across = Vec3::AXES[2 - axis];
        let mut r = stream(seed, u64::from_le_bytes(*b"StairRay"));
        for (lo, hi) in m.treads() {
            let mut center = lo.with_y(hi.y);
            if !m.ascending_positive() {
                center[axis] = hi[axis];
            }
            center += across * (m.stair_width() * 0.427);
            for run in [0.0017, 0.0157, 0.0321, 0.0534, 0.17] {
                compare(center + up * run + Vec3::Y * 0.1, Vec3::NEG_Y);
            }
            compare(center - Vec3::Y * 0.012 - up * 0.044, up);
            // From outside the stairs, across each side and through the open risers.
            for f in [0.16, 0.77, 0.97] {
                let target = center + up * (m.tread_depth() * 0.56);
                compare(
                    target.with_y(hi.y * f) - across * (m.stair_width() + 0.10),
                    across,
                );
            }
        }
        let mid = (m.stair_min + m.stair_max) * 0.5;
        let mid = Vec3::new(mid.x, m.deck.height * 0.5, mid.y);
        for _ in 0..96 {
            let angle: f32 = r.random_range(0.0..std::f32::consts::TAU);
            let origin = mid
                + up * (angle.cos() * 9.)
                + across * (angle.sin() * 9.)
                + Vec3::Y * r.random_range(-1.2..3.2);
            let target = mid
                + up * r.random_range(-5.0..5.)
                + across * r.random_range(-2.0..2.)
                + Vec3::Y * r.random_range(-1.8..3.);
            compare(origin, (target - origin).normalize());
        }
    }
    eprintln!("48 complete flights; [floor triangles, all stair triangles] prior/finished/visibility {totals:?}; matched rays {hit_count} hits and {miss_count} misses");
    assert!(totals[1][0] < totals[0][0] && totals[2][0] < totals[1][0]);
    assert!(hit_count > 5000 && miss_count > 500);
}
