use super::*;
use crate::scene::procedural_indoor::humans::{
    body, morphology::BodyProgram, sample_person, HumanPoseKind, HumanSurface,
};

#[test]
fn adults_keep_both_smooth_and_lined_skin_across_the_shape_range() {
    let mut stats = [[0usize; 4]; 4];
    let mut kinds = std::collections::BTreeSet::new();
    let mut pixels = 0;
    let mut signatures = std::collections::BTreeSet::new();
    for seed in 0..2048 {
        let age = BodyProgram::sample(seed).age;
        let q = (((age - 0.67) * 4. / 0.33) as usize).min(3);
        let bin = &mut stats[q];
        bin[0] += 1;
        let Some(lines) = Lines::sample(seed, age) else {
            continue;
        };
        let replay = Lines::sample(seed, age).unwrap();
        assert_eq!(lines.folds, replay.folds);
        bin[1] += 1;
        bin[2] += lines.folds.len();
        bin[3] += usize::from(lines.folds.iter().any(|f| f.weight > 0.82));
        kinds.insert(lines.folds.len());
        let mut signature = 0u64;
        lines.raster(|i, weight, tilt| {
            assert!(tilt.is_finite() && tilt.length() < 0.4);
            assert!(weight.is_finite() && (0.0..1.5).contains(&weight));
            assert!((1..SIDE - 2).contains(&(i % SIDE)) && (2..ROWS - 1).contains(&(i / SIDE)));
            if weight > 0.05 {
                pixels += 1;
                signature = signature.rotate_left(7) ^ (i as u64 * 257 + (weight * 255.) as u64);
            }
        });
        signatures.insert(signature);
    }
    println!("FACE_LINES [people, varied, folds, pronounced] {stats:?}, counts {kinds:?} unique {} samples {pixels}",signatures.len());
    for row in stats {
        assert!(row[1] > row[0] / 4 && row[1] < row[0]);
    }
    assert!(stats[0][2] * 2 < stats[3][2] && stats[1][3] < stats[3][3]);
    assert!(signatures.len() > 1300 && kinds.len() >= 10);
}

#[test]
fn lines_require_a_fitted_face_and_leave_other_skin_charts_alone() {
    let mut human = (0..128)
        .map(|seed| {
            sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::StandingRelaxed,
                None,
                false,
            )
        })
        .find(Lines::exemplar)
        .unwrap();
    let lines = Lines::for_wearer(&human).unwrap();
    let mut pixels = vec![[168, 119, 90, 255]; SIDE * SIDE];
    lines.tint(&mut pixels);
    let mut changed = 0;
    for (i, p) in pixels.iter().enumerate() {
        if *p != [168, 119, 90, 255] {
            assert_eq!(p[3], 255);
            assert!((8..SIDE - 8).contains(&(i % SIDE)) && (5..ROWS).contains(&(i / SIDE)));
            changed += 1;
        }
    }
    assert!((36..1800).contains(&changed));
    for animated in [false, true] {
        let mut b = if animated {
            body::build_expressive(&human)
        } else {
            body::build(&human)
        };
        let mut skin = b.parts.remove(&HumanSurface::Skin).unwrap();
        let n = skin.normals.clone();
        let mut rotated = 0;
        let mut worst = 0_f32;
        // A second pass on the real mesh tests the slope bound even on
        // triangles already carrying their first coat of detail.
        lines.shade(&mut skin, b.local_head_rotation);
        for ((a, &c), &[u, v]) in n.into_iter().zip(&skin.normals).zip(&skin.uvs) {
            if a == c {
                continue;
            }
            assert!((0.09..0.91).contains(&u) && (0.06..0.69).contains(&v));
            let normal = Vec3::from(c);
            assert!(normal.is_normalized());
            worst = worst.max(Vec3::from(a).distance(normal));
            rotated += 1;
        }
        println!("FACE_NORMAL motion={animated}, pigment {changed}, normals {rotated}, max chord {worst}");
        assert!(rotated > 50 && worst > 0.004 && worst < 0.125);
    }
    let portrait = human.appearance.as_mut().unwrap().face.portrait.take();
    assert!(Lines::for_wearer(&human).is_none());
    let face = &mut human.appearance.as_mut().unwrap().face;
    face.portrait = portrait;
    face.complexion = None;
    assert!(Lines::for_wearer(&human).is_none());
}
