use super::*;
use crate::scene::procedural_indoor::humans::{hair::HairProgram, sample_person, HumanPoseKind};

#[test]
fn worn_cuts_cover_frontal_vertex_and_combined_patterns_without_changing_identity() {
    let mut counts = [0usize; 5];
    let mut joined = 0;
    for seed in 0..4096 {
        let actor = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let style = HairStyle::from_id(actor.hairstyle).unwrap();
        let Some(c) = actor.worn_scalp_coverage() else {
            counts[usize::from(style == HairStyle::Bald)] += 1;
            continue;
        };
        assert!(c.valid());
        assert_eq!(Some(c), ScalpCoverage::sample(seed, style));
        assert_eq!(
            serde_json::from_value::<ScalpCoverage>(serde_json::to_value(c).unwrap()).unwrap(),
            c
        );
        let front = c.front_depth > 0.;
        let crown = c.crown_radius > 0.;
        counts[1 + usize::from(front) + 2 * usize::from(crown)] += 1;
        let center = Vec2::from_array(c.crown_center);
        if crown {
            assert_eq!(c.density(c.distance(center)), 0.);
        }
        // The hair around the ears and across the lower occiput survives even
        // when the forehead and vertex have merged into a single exposed area.
        for p in [Vec2::X, Vec2::NEG_X, Vec2::new(0., 1.25)] {
            assert_eq!(c.density(c.distance(p)), 1.);
        }
        if front && crown {
            joined += usize::from((0..=48).all(|i| {
                let p = center.lerp(Vec2::new(0., -0.94), i as f32 / 48.);
                c.distance(p) < -c.feather
            }));
        }
        if seed % 19 == 0 {
            let seated = sample_person(
                seed,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::SeatedListening,
                None,
                false,
            );
            assert_eq!(actor.worn_scalp_coverage(), seated.worn_scalp_coverage());
        }
    }
    println!("4096 sampled adults, full/bare/frontal/vertex/both {counts:?}, joined bare front-to-vertex paths {joined}");
    assert!(counts.iter().all(|&n| n > 40));
    assert!(joined > 12 && joined + 10 < counts[4]);
    let old: HairProgram = serde_json::from_str("{}").unwrap();
    assert!(old.coverage.is_none());
    let mut invalid = ScalpCoverage::sample(0, HairStyle::Buzz).unwrap_or_else(|| {
        (1..20)
            .find_map(|s| ScalpCoverage::sample(s, HairStyle::Buzz))
            .unwrap()
    });
    invalid.feather = f32::NAN;
    assert!(!invalid.valid());
}

#[test]
fn coverage_chart_is_continuous_at_the_vertex_and_rear_seam() {
    use std::f32::consts::{PI, TAU};
    for j in 0..48 {
        let phi = j as f32 / 48. * TAU;
        let axis = Vec3::new(phi.cos(), 0., phi.sin());
        for k in 0..90 {
            let angle = k as f32 / 90. * 0.74 * PI;
            let point = axis * angle.sin() + Vec3::Y * angle.cos();
            let chart = ScalpCoverage::project(point);
            let uv = ScalpCoverage::uv(chart);
            assert!(uv.cmpgt(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all());
            assert!(ScalpCoverage::point(uv).distance(chart) < 3e-7);
            let radial = axis * angle.cos() - Vec3::Y * angle.sin();
            let tangent = |d: Vec3| {
                (ScalpCoverage::project(point + 0.001 * d)
                    - ScalpCoverage::project(point - 0.001 * d))
                    / 0.002
            };
            let area = tangent(radial).perp_dot(tangent(point.cross(radial))).abs();
            assert!((area - 0.5).abs() < 0.001);
        }
    }
}

#[test]
fn gradual_thinning_changes_the_crown_contour_and_both_temple_profiles() {
    use std::f32::consts::TAU;
    let mut crowns = 0;
    let mut uneven = 0;
    let mut profiles = [0; 2];
    let mut bands = [0; 2];
    let mut sides = [0; 2];
    for seed in 0..1024 {
        let Some(c) = ScalpCoverage::sample(seed, HairStyle::Buzz) else {
            continue;
        };
        let legacy = ScalpCoverage {
            thinning: None,
            ..c
        };
        let record = serde_json::to_value(legacy).unwrap();
        assert!(record.get("thinning").is_none());
        assert_eq!(
            serde_json::from_value::<ScalpCoverage>(record).unwrap(),
            legacy
        );
        if c.front_depth > 0. {
            // Same normalized distance either side of the frontal opening,
            // clear of the forelock. Measure recession relative to the old cut.
            let mut a = c;
            a.crown_radius = 0.;
            let [l, r] = [-0.8, 0.8].map(|x| {
                let p = Vec2::new(
                    x * c.temple_width + c.crown_center[0] * 0.45,
                    -0.98 + 0.6 * c.front_depth,
                );
                a.density(a.distance(p))
            });
            if (l - r).abs() > 0.07 {
                sides[usize::from(l > r)] += 1;
            }
        }
        if c.crown_radius == 0. || c.front_depth > 0. {
            continue;
        }
        crowns += 1;
        let mut low = 1.;
        let mut high = 0.;
        for i in 0..16 {
            // Undo the original ellipse and shear. Every direction in the
            // legacy cut reaches half pigment at exactly the same radius.
            let v = Vec2::from_angle(TAU * i as f32 / 16.);
            let dy = v.y * c.crown_aspect;
            let axis = Vec2::new(v.x - c.crown_center[0] * dy * 2.4, dy);
            let center = Vec2::from_array(c.crown_center);
            let mid = center + axis * c.crown_radius;
            assert!((legacy.density(legacy.distance(mid)) - 0.5).abs() < 2e-6);
            let density = c.density(c.distance(mid));
            low = f32::min(low, density);
            high = f32::max(high, density);
            for (index, cut) in [legacy, c].into_iter().enumerate() {
                let mut previous = 0.;
                for step in 0..=96 {
                    let p = center + axis * (step as f32 * 0.01);
                    let value = cut.density(cut.distance(p));
                    assert!(
                        value >= previous - 1e-5 && (value - previous) < 0.125,
                        "{seed}: {p} {value} after {previous}"
                    );
                    if (0.1..0.9).contains(&value) {
                        bands[index] += 1;
                    }
                    previous = value;
                }
                profiles[index] += 1;
            }
        }
        uneven += usize::from(high - low > 0.12);
    }
    println!("Thinning, {uneven}/{crowns} varied crown boundaries, transition bins {bands:?} over {profiles:?} profiles, deeper temples by side {sides:?}");
    assert!(crowns > 80 && uneven * 10 >= crowns * 8);
    assert!(bands[1] > bands[0] * 13 / 10);
    assert!(sides.into_iter().all(|n| n > 90));
}

#[test]
fn invalid_thinning_parameters_fail_before_fitting() {
    let mut cut = (0..20)
        .find_map(|seed| ScalpCoverage::sample(seed, HairStyle::Buzz))
        .unwrap();
    let t = cut.thinning.unwrap();
    for bad in [
        ScalpThinning {
            sweep: [0., 0.],
            ..t
        },
        ScalpThinning {
            spread: f32::INFINITY,
            ..t
        },
        ScalpThinning {
            temple_shift: f32::NAN,
            ..t
        },
    ] {
        cut.thinning = Some(bad);
        assert!(!cut.valid());
    }
}
