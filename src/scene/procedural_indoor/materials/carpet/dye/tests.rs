use super::*;
use crate::scene::procedural_indoor::materials::{program, Surface};

fn yarn() -> (MaterialRecipe, CarpetDesign, CarpetDye) {
    let mut r = program::sample_with_floor(9917, 1)
        .unwrap()
        .remove(Surface::Floor as usize);
    let mut c = r.carpet.take().unwrap();
    let mut d = c.dye.take().unwrap();
    // Isolate the line work. A yarn block can intentionally change dye at an edge.
    c.repeats = [7, 9];
    c.line_width = 0.13;
    d.weights = [0., 0., 1., 0., 0., 0.];
    d.brokenness = 1.;
    d.shear = -1;
    d.warp = 0.51;
    (r, c, d)
}

#[test]
fn offset_changes_on_the_cross_yarn_without_truncating_visible_lines() {
    let (r, c, mut d) = yarn();
    let jumps = |d: &CarpetDye| {
        let mut broken = 0;
        for i in 0..256 {
            for row in 0..2 * c.repeats[1] {
                let u = i as f32 / 256.;
                let v = row as f32 / (2 * c.repeats[1]) as f32;
                let lo = d.mask(&c, &r, [u, (v - 1e-6).rem_euclid(1.)]);
                let hi = d.mask(&c, &r, [u, v + 1e-6]);
                broken += usize::from((lo - hi).abs() > 0.01);
            }
        }
        broken
    };
    d.weave = None;
    assert!(jumps(&d) > 100, "old seam probe lost sensitivity");
    d.weave = Some(Weave::RunningBond);
    assert_eq!(jumps(&d), 0);
}

#[test]
fn line_fields_tile_and_are_independent_of_colour_pile_and_repeat() {
    let (r, c, mut d) = yarn();
    let mut signatures = std::collections::BTreeSet::new();
    for weave in [
        Weave::RunningBond,
        Weave::Trellis,
        Weave::Chevron,
        Weave::PairedStriae,
    ] {
        d.weave = Some(weave);
        let mask = |u, v| d.mask(&c, &r, [u, v]);
        let mut bytes = Vec::new();
        for i in 0..1024 {
            let u = (i * 37 % 1024) as f32 / 1024.;
            let v = (i * 71 % 1024) as f32 / 1024.;
            for (lo, hi) in [
                (mask(u, 0.), mask(u, 1. - 1e-6)),
                (mask(0., v), mask(1. - 1e-6, v)),
            ] {
                assert!((lo - hi).abs() < 0.01, "{weave:?} {u} {v} {lo} {hi}");
            }
            bytes.push((mask(u, v) * 255.) as u8);
        }
        assert!(bytes.iter().any(|&v| v >= 80));
        assert!(signatures.insert(bytes));
    }
}

#[test]
fn archived_dye_retains_its_original_registration_and_sampling_stream() {
    let mut counts = [0; 4];
    for seed in 0..512 {
        let mut d = CarpetDye::sample(seed);
        let old = CarpetDye::sample_at_version(seed, 559);
        let weave = d.weave.take().unwrap();
        counts[weave as usize - 2] += 1;
        assert_eq!(d, old);
        let object = serde_json::to_value(old).unwrap();
        assert!(object.get("weave").is_none());
        assert_eq!(serde_json::from_value::<CarpetDye>(object).unwrap(), d);
    }
    assert!(counts.iter().all(|&n| n >= 60), "{counts:?}");
}
