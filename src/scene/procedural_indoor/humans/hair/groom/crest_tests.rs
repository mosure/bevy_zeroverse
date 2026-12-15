use super::*;
use crate::scene::procedural_indoor::humans::{sample_person, HumanPoseKind};

/// Sample the rise of the cut along arcs over a reference head. Exclude
/// parts and deliberately exposed scalp, which have their own edge tests.
#[test]
fn height_controls_run_at_the_hairline_without_erasing_crown_volume() {
    let radii = Vec3::new(0.077, 0.110, 0.095);
    let mut steep = [Vec::new(), Vec::new()];
    let mut old_max = Vec::<f32>::new();
    let mut pole = Vec::<f32>::new();
    let mut crests = Vec::<f32>::new();
    for id in 0..96 {
        let mut actor = sample_person(
            63421 + id,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        actor.set_hairstyle(
            [HairStyle::Swept, HairStyle::Pixie, HairStyle::SidePart][id as usize % 3],
        );
        let program = &mut actor.appearance.as_mut().unwrap().hair_program;
        program.coverage = None;
        program.clipper = None;
        let mut cut = Groom::new(&actor, -radii, radii);
        assert!(cut.crest.is_some());
        cut.parting = None;
        actor.appearance.as_mut().unwrap().hair_program.root_fade_m = None;
        let mut original = Groom::new(&actor, -radii, radii);
        original.parting = None;
        assert!(original.crest.is_none());
        // No mass lost at the top; retain the sampled spread of lengths.
        let peak = Vec3::Y * radii;
        let a = original.sample(peak).0;
        let b = cut.sample(peak).0;
        pole.push(b);
        let mut high = [a, b];
        assert!((a - b).abs() < 1e-6);

        for longitude in [-0.56_f32, -0.17, 0.17, 0.56] {
            let (s, c) = longitude.sin_cos();
            let mut last = None;
            let mut worst = [0_f32; 2];
            for step in 0..=88 {
                let (y, r) = (step as f32 * 0.015).sin_cos();
                let p = radii * Vec3::new(s * r, y, -c * r);
                let (before, field, uv) = original.sample(p);
                let (after, d, t) = cut.sample(p);
                assert_eq!((d, t), (field, uv));
                if field < 0. {
                    continue;
                }
                // Compare a crest across the top, not just the midline:
                // the line of a central part can itself be very shallow.
                if y > 0.70 {
                    high[0] = high[0].max(before);
                    high[1] = high[1].max(after);
                }
                if field > 0.076 {
                    continue;
                }
                let height = [
                    before,
                    after * super::super::cut::smooth(field / cut.root_contact().unwrap()),
                ];
                if let Some((prev, v)) = last {
                    let dv = Vec2::from_array(height) - Vec2::from_array(v);
                    for i in 0..2 {
                        worst[i] = worst[i].max(dv[i].abs() / p.distance(prev));
                    }
                }
                last = Some((p, height));
            }
            for i in 0..2 {
                steep[i].push(worst[i]);
            }
        }
        old_max.push(high[0]);
        crests.push(high[1]);
    }
    for slopes in &mut steep {
        slopes.sort_by(f32::total_cmp);
    }
    crests.sort_by(f32::total_cmp);
    let p95 = steep.map(|d| d[95 * d.len() / 100]);
    eprintln!(
        "384 forehead profiles, P95 peak rise over run {p95:.3?}; crown range {:.1}..{:.1} mm",
        1000. * crests[0],
        1000. * crests[95]
    );
    assert!(p95[1] < 0.70 * p95[0]);
    old_max.sort_by(f32::total_cmp);
    pole.sort_by(f32::total_cmp);
    let spread = |v: &[f32]| [v[12], v[48], v[84]].map(|h| 1000. * h);
    let tall = |v: &[f32]| v.iter().filter(|&&v| v > 0.015).count();
    eprintln!("midline {:.1?} mm, {} tall. crest before {:.1?} mm, {} tall. crest after {:.1?} mm, {} tall", spread(&pole), tall(&pole), spread(&old_max), tall(&old_max), spread(&crests), tall(&crests));
    assert!((11..86).contains(&tall(&crests)) && crests[84] - crests[12] > 0.01);
    assert!(crests[84] - crests[12] >= 0.85 * (old_max[84] - old_max[12]));
}

/// A combed cut can have small variations in loft, but it should not
/// cut a second deep furrow next to the gap exposing the scalp.
#[test]
fn combed_crowns_have_only_one_part() {
    let radii = Vec3::new(0.077, 0.110, 0.095);
    let mut people = 0;
    let mut furrows = 0;
    let mut worst = 0.0f32;
    let mut sections = 0;
    for seed in 73100..73292 {
        let mut actor = sample_person(
            seed,
            0,
            Vec3::ZERO,
            0.,
            HumanPoseKind::StandingRelaxed,
            None,
            false,
        );
        let style = if seed % 2 == 0 {
            HairStyle::Swept
        } else {
            HairStyle::SidePart
        };
        actor.set_hairstyle(style);
        let program = &mut actor.appearance.as_mut().unwrap().hair_program;
        program.clipper = None;
        program.coverage = None;
        let cut = Groom::new(&actor, -radii, radii);
        let Some(part) = cut.parting else { continue };
        people += 1;
        let mut maximum = 0.0f32;
        for z in [-0.55_f32, -0.40, -0.25, -0.10, 0.05, 0.20, 0.35] {
            let point = |x: f32| Vec3::new(x, (1. - x * x - z * z).sqrt(), z);
            let (bank, active) = cut.bank(part, point(0.));
            if active < 0.8 {
                continue;
            }
            sections += 1;
            let heights: [f32; 97] = std::array::from_fn(|i| {
                cut.sample(point((i as f32 - 48.) * 0.001 / radii.x) * radii)
                    .0
            });
            for i in 6..heights.len() - 6 {
                // Both shoulders must be on the same side of the part.
                if (bank.x + (i as f32 - 48.) * 0.001).abs() < bank.y + 0.006 {
                    continue;
                }
                let dip = heights[i - 6].min(heights[i + 6]) - heights[i];
                maximum = maximum.max(dip);
            }
        }
        worst = worst.max(maximum);
        furrows += usize::from(maximum > 0.003);
    }
    eprintln!(
        "COMBED_CROWNS heads={people} sections={sections} duplicate={furrows} max_mm={:.3}",
        worst * 1000.
    );
    assert!(people >= 125 && sections > 500);
    assert_eq!(furrows, 0);
}
