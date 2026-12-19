//! Small print runs on dyed stock. These share the same unfolded jacket
//! chart, spot varnish mask and filtering as the neutral paper editions.
use super::*;

const INTRODUCED: u32 = 500;

fn luminance([r, g, b]: Ink) -> f32 {
    let rgb = Color::srgb_u8(r, g, b).to_linear();
    rgb.red * 0.2126 + rgb.green * 0.7152 + rgb.blue * 0.0722
}

pub(super) fn inks(seed: u64, version: u32, neutral: [Ink; 3]) -> [Ink; 3] {
    if version < INTRODUCED {
        return neutral;
    }
    let mut r = stream(seed, u64::from_le_bytes(*b"DyedWrap"));
    if r.random_bool(0.34) {
        return neutral;
    }

    // Interpolate between neighbouring pigments, then vary the amount of
    // white stock that shows through. This keeps a family of warm papers,
    // washed pastels and deeper cloth colors rather than a few fixed swatches.
    let wheel = [
        [133, 44, 57],
        [197, 79, 47],
        [220, 148, 54],
        [213, 182, 80],
        [129, 145, 51],
        [28, 114, 74],
        [19, 116, 125],
        [39, 106, 165],
        [33, 58, 136],
        [104, 63, 153],
        [164, 66, 112],
    ];
    let i = r.random_range(0..wheel.len());
    let pigment = tint(wheel[i], wheel[(i + 1) % wheel.len()], r.random());
    let dark = [23, 26, 31];
    let paper = [247, 243, 230];
    let ground = match r.random_range(0..5) {
        0 => tint(pigment, dark, r.random_range(0.13..0.39)),
        1 => tint(pigment, paper, r.random_range(0.40..0.75)),
        _ => tint(pigment, neutral[0], r.random_range(0.01..0.27)),
    };
    // Choose the more legible of a knockout and a dark overprint using
    // linear reflectance. Preserve this pair if the spine is reversed.
    let ink = if luminance(ground) < 0.19 {
        paper
    } else {
        dark
    };
    let spot = wheel[(i + r.random_range(3..=8)) % wheel.len()];
    let accent = tint(spot, ink, r.random_range(0.06..0.49));
    [ground, ink, accent]
}

pub(super) fn title(
    seed: u64,
    version: u32,
    notebook: bool,
    original: [&'static str; 2],
) -> [&'static str; 2] {
    if version < INTRODUCED {
        return original;
    }
    let mut r = stream(seed, u64::from_le_bytes(*b"BookList"));
    if r.random_bool(0.40) {
        return original;
    }
    // Keep the two lines semantically related and short enough to set on
    // the narrow spine. Subject is independent of pigment and print layout.
    let list = if notebook {
        &[
            (["WORK", "SITE", "DAILY"], ["JOURNAL", "DIARY", "NOTES"]),
            (
                ["RESEARCH", "DESIGN", "PLANNING"],
                ["LOG", "BOOK", "RECORD"],
            ),
        ][..]
    } else {
        &[
            (
                ["MARINE", "FOREST", "ISLAND"],
                ["LIFE", "ECOLOGY", "SPECIES"],
            ),
            (
                ["DIGITAL", "ANALOG", "APPLIED"],
                ["SIGNALS", "FILTERS", "CIRCUITS"],
            ),
            (
                ["COLOR", "LIGHT", "SOUND"],
                ["IN ART", "THEORY", "AND SPACE"],
            ),
            (["WORLD", "FOLK", "CHAMBER"], ["MUSIC", "SONGS", "DANCES"]),
            (
                ["MODERN", "EARLY", "CLASSIC"],
                ["POETRY", "DRAMA", "FICTION"],
            ),
            (
                ["NORTHERN", "PACIFIC", "ALPINE"],
                ["JOURNEYS", "TRAILS", "ROUTES"],
            ),
            (
                ["TEAM", "BUSINESS", "PRODUCT"],
                ["STRATEGY", "PLANNING", "RESEARCH"],
            ),
            (
                ["SEASONAL", "REGIONAL", "HOME"],
                ["COOKING", "RECIPES", "BAKING"],
            ),
            (
                ["OCEAN", "WEATHER", "CLIMATE"],
                ["DATA", "SCIENCE", "MODELS"],
            ),
            (
                ["GALLERY", "EXHIBIT", "MUSEUM"],
                ["GUIDE", "CATALOG", "NOTES"],
            ),
        ][..]
    };
    let (a, b) = list[r.random_range(0..list.len())];
    [a[r.random_range(0..3)], b[r.random_range(0..3)]]
}

/// A limited-ink landscape or city plate, clipped to the illustration box.
pub(super) fn illustrate(
    c: &mut Canvas,
    seed: u64,
    version: u32,
    [x, y, w, h]: [i32; 4],
    [ground, ink, accent]: [Ink; 3],
) -> bool {
    if version < INTRODUCED {
        return false;
    }
    let mut r = stream(seed, u64::from_le_bytes(*b"BookView"));
    if !r.random_bool(0.32) {
        return false;
    }
    let city = r.random_bool(0.44);
    let sky = tint(ink, ground, r.random_range(0.51..0.87));
    c.rect(x, y, w, h, sky);
    let sun = [
        (x + r.random_range(w / 5..4 * w / 5)) as f32,
        (y + r.random_range(h / 8..h / 2)) as f32,
    ];
    let radius = w as f32 * r.random_range(0.09..0.28);
    c.ellipse(sun, [radius; 2], accent);
    for (index, color) in [tint(ink, sky, 0.60), accent, ink].into_iter().enumerate() {
        let horizon = y + h * (4 + 2 * index as i32) / 10;
        if city {
            let mut left = x;
            while left < x + w {
                let width = r.random_range(4..w / 4);
                let top = horizon + r.random_range(-h / 5..h / 6);
                c.rect(left, top, width, y + h - top, color);
                left += width;
            }
        } else {
            let mut path = [[0.; 2]; 11];
            for (k, point) in path[..9].iter_mut().enumerate() {
                let ridge = horizon + r.random_range(-h / 7..h / 7);
                *point = [(x + w * k as i32 / 8) as f32, ridge as f32];
            }
            path[9] = [(x + w) as f32, (y + h) as f32];
            path[10] = [x as f32, (y + h) as f32];
            c.polygon(&path, color);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn ink_stays_legible_on_both_paper_and_dyed_stock() {
        let mut colored = [0; 2];
        let mut light = 0;
        let mut unchanged = 0;
        let mut subjects = [BTreeSet::new(), BTreeSet::new()];
        let mut minimum = f32::INFINITY;
        for seed in 0..2048 {
            let [ground, ink, spot, ..] =
                neutral(&mut stream(seed, u64::from_le_bytes(*b"BookInks")));
            let base = [ground, ink, spot];
            assert_eq!(inks(seed, INTRODUCED - 1, base), base);
            let revised = inks(seed, INTRODUCED, base);
            assert_eq!(revised, inks(seed, INTRODUCED, base));
            unchanged += usize::from(revised == base);
            for (i, rgb) in [ground, revised[0]].into_iter().enumerate() {
                let peak = rgb.into_iter().max().unwrap();
                let trough = rgb.into_iter().min().unwrap();
                colored[i] += usize::from(peak - trough >= 60);
            }
            let [a, b, c] = revised.map(luminance);
            light += usize::from(a > b);
            minimum = minimum.min((a.max(b) + 0.05) / (a.min(b) + 0.05));
            assert!(c.is_finite() && revised[2] != revised[0] && revised[2] != revised[1]);
            for notebook in [false, true] {
                let original = ["URBAN", "ATLAS"];
                assert_eq!(title(seed, INTRODUCED - 1, notebook, original), original);
                subjects[usize::from(notebook)].insert(title(seed, INTRODUCED, notebook, original));
            }
        }
        eprintln!("dyed covers by RGB spread {colored:?}, retained {unchanged}, light {light}, minimum contrast {minimum:.2}");
        assert!(minimum > 3.8);
        assert!(colored[1] > colored[0] + 800);
        assert!((510..850).contains(&unchanged));
        assert!((640..1380).contains(&light));
        assert!(subjects[0].len() >= 80 && subjects[1].len() >= 16);
    }

    #[test]
    fn illustrated_wraps_replay_without_painting_over_the_fold() {
        let stock = [[240, 230, 220], [35, 40, 45], [118, 60, 72]];
        let bounds = [147, 18, 94, 170];
        let mut count = 0;
        for seed in 0..96 {
            let mut c = Canvas::new(stock[0]);
            assert!(!illustrate(&mut c, seed, INTRODUCED - 1, bounds, stock));
            c.clipped(bounds, |c| {
                if illustrate(c, seed, INTRODUCED, bounds, stock) {
                    count += 1;
                }
            });
            for y in 0..256 {
                let start = y * 256 * 4;
                assert!(c.0[start..start + FRONT_START as usize * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| p[..3] == stock[0]));
            }
            if seed < 8 {
                let a = print(seed, false, INTRODUCED);
                assert_eq!(a, print(seed, false, INTRODUCED));
            }
        }
        assert!((16..52).contains(&count));
    }
}
