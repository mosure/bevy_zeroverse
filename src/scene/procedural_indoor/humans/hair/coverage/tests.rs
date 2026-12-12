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
