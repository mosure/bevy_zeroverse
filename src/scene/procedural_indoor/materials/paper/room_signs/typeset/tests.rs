use super::*;
use crate::scene::procedural_indoor::materials::mipmaps::srgb8_table;
use std::collections::BTreeSet;

#[test]
fn print_families_have_readable_polarities_and_share_one_setting_per_hall() {
    let mut layouts = BTreeSet::new();
    let mut colors = BTreeSet::new();
    let mut alignments = BTreeSet::new();
    let linear = srgb8_table();
    let luminance = |s: Color| {
        let [r, g, b] = s.map(|c| linear[c as usize]);
        0.2126 * r + 0.7152 * g + 0.0722 * b
    };
    for seed in 0..512 {
        let d = Design::sample(seed);
        assert_eq!(d, Design::sample(seed));
        let (a, b) = (luminance(d.stock), luminance(d.ink));
        assert!((a.max(b) + 0.05) / (a.min(b) + 0.05) > 5.);
        colors.insert((d.ink, d.stock));
        layouts.insert((d.layout, a > b));
        alignments.insert((d.alignment * 2.) as u8);
    }
    assert_eq!(layouts.len(), 12);
    assert_eq!(alignments.len(), 3);
    assert!(colors.len() > 450);
}

#[test]
fn numbers_clear_the_bevel_at_both_aspect_extremes() {
    let mut c = Canvas::new([0; 3]);
    let mut bounds = BTreeSet::new();
    for seed in 0..128 {
        let d = Design::sample(seed);
        for (number, aspect) in [("88", 2.26), ("888", 1.48)] {
            let rect = [16, 16, 116, 52];
            // No clipping or neighboring tiles in this probe. Test the actual
            // last stroke, including its round antialiasing fringe.
            c.rect(0, 0, 162, 90, d.stock);
            d.plaque(&mut c, rect, aspect * 52. / 116., "LOUNGE", number);
            let mut lo = IVec2::splat(256);
            let mut hi = IVec2::ZERO;
            for y in 0..90 {
                for x in 0..162 {
                    let k = 4 * (256 * y + x);
                    if c.0[k..k + 3] == d.stock {
                        continue;
                    }
                    let p = IVec2::new(x as i32, y as i32);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
            assert!(lo.cmpge(IVec2::splat(16)).all() && hi.cmplt(IVec2::new(132, 68)).all());
            assert!(hi.x - lo.x > 18 && hi.y - lo.y > 20);
            bounds.insert((lo.x, lo.y, hi.x, hi.y));
        }
    }
    assert!(bounds.len() > 40);
}

#[test]
fn tabular_figures_are_distinct_after_filtering() {
    // Pack the digits in equal cells and compare only their printed interiors.
    // The numeral is the only thing that varies within a row.
    let mut rounded = 0;
    let mut narrowest = u32::MAX;
    for seed in 0..64 {
        let d = Design::sample(seed);
        let Some(face) = d.figures else { continue };
        let mut c = Canvas::new(d.stock);
        rounded += 1;
        for k in 0..10 {
            let left = 48. * (k % 5) as f32 + 10.;
            let middle = 64. * (k / 5) as f32 + 32.;
            face.draw(&mut c, &d, &k.to_string(), [left, middle, 28.], 1.);
        }
        let raw = texture(c.0, 256, MapType::Color).data.unwrap();
        let quarter = &raw[(256 * 256 + 128 * 128) * 4..];
        let at = |n: usize, i: usize| {
            let k = (12 * (n % 5) + i % 12 + 64 * (16 * (n / 5) + i / 12)) * 4;
            i32::from(quarter[k]).abs_diff(i32::from(d.stock[0]))
        };
        for n in 0..10 {
            assert!((0..192).any(|i| at(n, i) > 80));
            for other in 0..n {
                let distance = (0..192).map(|i| at(n, i).abs_diff(at(other, i))).sum();
                narrowest = narrowest.min(distance);
            }
        }
    }
    assert!((36..62).contains(&rounded));
    assert!(
        narrowest > 160,
        "closest pair has only {narrowest} levels of summed difference"
    );
}
