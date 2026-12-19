use super::*;
use crate::scene::procedural_indoor::objects::{audit, build_object_at_version};
use std::collections::BTreeSet;

#[test]
fn flask_wall_shapes_persist_across_cap_styles_without_growing_out_of_the_reserve() {
    let mut sections = [0; 6];
    let mut caps: [BTreeSet<_>; 6] = std::array::from_fn(|_| BTreeSet::new());
    let mut before = 0;
    let mut after = 0;
    let mut waists = [0; 2];
    for seed in 0..1408 {
        let mut o = audit::fixture(ObjectKind::WaterBottle, seed);
        let mut p = parameters(&o);
        // Exercise all three reusable recipes even if the ordinary seed
        // would pick a sealed returnable bottle.
        p.style = 3 + p.style % 3;
        let (w, h) =
            [(0.052, 0.135), (0.10, 0.174), (0.069, 0.325), (0.08, 0.256)][seed as usize % 4];
        o.size = Vec3::new(w, h, w);
        let lid = Closure::sample(&o, &p);
        let die = Mould::sample_at(&o, &p, &lid, VERSION);
        let past = Mould::sample_at(&o, &p, &lid, VERSION - 1);
        let profile = |d: &Mould| d.profile(&p, h * p.heel_fraction);
        let points = profile(&die);
        let old = profile(&past);
        assert_eq!(die.top, past.top);
        assert_eq!(die.cap_m, past.cap_m);
        assert_eq!(die.throat_m, past.throat_m);
        assert_eq!(points, profile(&Mould::sample_at(&o, &p, &lid, VERSION)));
        assert_eq!(points[0].1, 0.);
        assert!(points[0].0 > die.body_m * 0.64);
        assert!(points.windows(2).all(|p| p[0].1 < p[1].1));
        assert!(points.iter().all(|&(r, _)| r > 0. && r <= w * 0.49));
        assert_eq!(points.last().copied(), Some((die.neck_m, die.skirt_m)));
        before += old.len();
        after += points.len();
        let section = match die.wall {
            None => {
                assert_eq!(points, old);
                0
            }
            Some(wall) => match wall.section {
                Section::Drawn if wall.upper == wall.lower => {
                    assert_eq!(
                        radius_at(&points, die.shoulder_m * 0.35),
                        radius_at(&points, die.shoulder_m * 0.9)
                    );
                    1
                }
                Section::Drawn => 2,
                Section::CupHolder { .. } => {
                    assert!(wall.upper > wall.lower + 0.05);
                    3
                }
                Section::Barrel { .. } => 4,
                Section::Flared { land, collar } => {
                    assert!(wall.lower + 0.05 < wall.upper);
                    assert!(collar - land > 0.20);
                    5
                }
            },
        };
        sections[section] += 1;
        caps[section].insert(die.top as u8);
        // Measure the contour itself, independently of the classification.
        for (arm, station) in [(&old, past.shoulder_m), (&points, die.shoulder_m)]
            .into_iter()
            .enumerate()
        {
            let (line, y) = station;
            let low = h * p.heel_fraction;
            let radial = |t| radius_at(line, low + (y - low) * t);
            let edge = radial(0.1).min(radial(0.95));
            waists[arm] += usize::from((2..9).any(|i| radial(i as f32 * 0.1) < edge * 0.95));
        }
    }
    assert!(sections.iter().all(|&n| n > 95), "{sections:?}");
    assert!(caps.iter().all(|t| t.len() == 5));
    assert!(waists[1] > 50 && waists[0] > 3 * waists[1], "{waists:?}");
    assert!(after <= before, "{before} {after}");
}

#[test]
fn body_dies_preserve_printed_shells_caps_and_grips() {
    let mut changed = 0;
    for seed in 0..160 {
        let o = audit::fixture(ObjectKind::WaterBottle, seed);
        let p = parameters(&o);
        let original = build_object_at_version(&o, None, VERSION - 1);
        let actual = build_object_at_version(&o, None, VERSION);
        assert_eq!(original.parts.len(), actual.parts.len());
        for (key, g) in original.parts {
            let current = if key.0 == Surface::Plastic && key.1.ends_with("#uv_local") {
                assert!(p.style < 2);
                &actual.parts[&(
                    Surface::Plastic,
                    package_print::Print::for_object(&o)
                        .at_version(VERSION)
                        .label(),
                )]
            } else {
                &actual.parts[&key]
            };
            if p.style >= 3 && matches!(key.0, Surface::Chrome | Surface::Metal) {
                changed += usize::from(current.positions != g.positions);
                continue;
            }
            assert_eq!(current.positions, g.positions);
            assert_eq!(current.indices, g.indices);
            assert_eq!(current.normals, g.normals);
            assert_eq!(current.uvs, g.uvs);
        }
    }
    assert!(changed > 30);
}
