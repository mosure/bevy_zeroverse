use super::*;
use crate::render::glass::AnnotationGlass;
use std::collections::BTreeSet;

#[test]
fn light_stops_at_the_frame_and_never_bleeds_between_treatments() {
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    let mut room =
        IndoorManifest::generate_with_humans(7652819, IndoorLayout::LectureHall, 0.65, 0, 0.)
            .unwrap();
    room.generator_version =
        crate::scene::procedural_indoor::architecture::outdoors::ELEVATION_VERSION;
    let mut images = Assets::default();
    let material = material(&room, &mut images);
    assert_eq!(images.len(), 2);
    // Every gutter has to equal the nearest texel inside its own chart.
    // The bottom sash is brighter than the rest of the frame.
    for handle in [&material.base_color_texture, &material.emissive_texture] {
        let sheet = images.get(handle.as_ref().unwrap()).unwrap();
        let pixels = sheet.data.as_deref().unwrap().as_chunks::<4>().0;
        for family in 0..4 {
            for pane in PANES {
                let (lo, hi) = pane.bounds();
                for j in 0..TILE {
                    let y = family * TILE + j;
                    let row = family * TILE + j.clamp(PAD, TILE - PAD - 1);
                    for x in lo..hi {
                        let col = x.clamp(lo + PAD, hi - PAD - 1);
                        assert_eq!(pixels[y * SIDE + x], pixels[row * SIDE + col], "({x},{y})");
                    }
                }
            }
        }
    }
    let mask = images
        .get(material.emissive_texture.as_ref().unwrap())
        .unwrap();
    let bytes = mask.data.as_deref().unwrap();
    let mut start = 0;
    for mip in 0..4 {
        let size = SIDE >> mip;
        let tile = TILE >> mip;
        let mut lit = [[0; PANES.len()]; 4];
        for y in 0..size {
            for x in 0..size {
                let px = start + 4 * (y * size + x);
                assert_eq!(bytes[px + 3], 255);
                if bytes[px..px + 3].iter().any(|v| *v != 0) {
                    let col = EDGES.partition_point(|e| e >> mip <= x) - 1;
                    let (lo, hi) = PANES[col].bounds();
                    assert!(matches!(PANES[col], Ceiling | Lamp));
                    assert!(x > lo >> mip && x + 1 < hi >> mip);
                    assert!(y % tile > 0 && y % tile < tile - 1);
                    lit[y / tile][col] += 1;
                }
            }
        }
        for counts in lit {
            assert!(counts[Ceiling as usize] > 8 && counts[Lamp as usize] > 8);
        }
        start += size * size * 4;
    }
    assert_eq!(start, bytes.len());
}

#[test]
fn sealed_bays_and_solar_cells_are_filtered_opaque_and_demand_loaded() {
    let mut images = Assets::<Image>::default();
    let mut materials = Assets::<StandardMaterial>::default();
    let mut room = IndoorManifest::generate_with_humans(
        7652317,
        crate::scene::procedural_indoor::layout::IndoorLayout::OpenOffice,
        0.65,
        0,
        0.,
    )
    .unwrap();
    let selected = BTreeSet::from([KEY, solar::KEY]);
    let version = crate::scene::procedural_indoor::architecture::outdoors::ELEVATION_VERSION;
    room.generator_version = version - 1;
    assert!(
        super::super::build(&room, &[], &mut images, &mut materials, Some(&selected)).is_empty()
    );
    room.generator_version = version;
    assert!(super::super::build(
        &room,
        &[],
        &mut images,
        &mut materials,
        Some(&BTreeSet::new())
    )
    .is_empty());
    assert!(images.is_empty());
    let finish = super::super::build(&room, &[], &mut images, &mut materials, Some(&selected));
    assert_eq!(finish.len(), 2);
    assert_eq!(images.len(), 2);
    for (key, label, levels, size) in [(KEY, WINDOW, 4, SIDE), (solar::KEY, solar::LABEL, 7, 64)] {
        assert!(registered_finish(key.0, key.1));
        assert_eq!(
            finish_slot(key.0, &format!("{label}#exterior")),
            Some(key.1)
        );
        let m = materials.get(&finish[&key]).unwrap();
        assert!(AnnotationGlass::Through.includes(Some(m)));
        assert!(AnnotationGlass::Surface.includes(Some(m)));
        let image = images.get(m.base_color_texture.as_ref().unwrap()).unwrap();
        assert_eq!(image.texture_descriptor.mip_level_count, levels);
        let data = image.data.as_deref().unwrap();
        let pixels: usize = (0..levels).map(|i| (size >> i).pow(2)).sum();
        assert_eq!(data.len(), 4 * pixels);
        let (pixels, rest) = data.as_chunks::<4>();
        assert!(rest.is_empty());
        assert!(pixels.iter().all(|rgba| rgba[3] == 255));
    }
    let mut tiles = BTreeSet::new();
    for i in 0..4 {
        for pane in PANES {
            let [lo, hi] = pane.chart(i);
            assert!(lo.min_element() > 0. && hi.max_element() < 1.);
            let cells = (hi - lo) * SIDE as f32;
            assert_eq!(cells.y, WIDTH as f32);
            assert!(cells.x >= 32.);
            assert!(tiles.insert((lo * SIDE as f32).as_uvec2().to_array()));
        }
    }
}

#[test]
fn lit_bays_vary_independently_of_the_installation() {
    // The same address always selects the same light and its handedness.
    // Different bays using one window stock need not be carbon copies.
    let mut bins = [[0; 2]; 2];
    let mut mixed = 0;
    for seed in 0..128 {
        let family = seed as usize % (SIDE / TILE);
        let mut seen = [false; 2];
        for floor in 0..3 {
            for bay in 0..4 {
                let uv = chart(family, Covering::Drapes, seed, floor, bay);
                assert_eq!(uv, chart(family, Covering::Drapes, seed, floor, bay));
                let reversed = usize::from(uv[0].x > uv[1].x);
                let upright = [uv[0].min(uv[1]), uv[0].max(uv[1])];
                let fixture = if upright == Lamp.chart(family) {
                    1
                } else {
                    assert_eq!(upright, Ceiling.chart(family));
                    0
                };
                bins[fixture][reversed] += 1;
                seen[fixture] = true;
            }
        }
        mixed += usize::from(seen == [true; 2]);
    }
    assert!(
        mixed > 110 && bins.iter().flatten().all(|&n| n > 240),
        "{mixed} {bins:?}"
    );
}

#[test]
fn dim_folds_fade_through_the_toe_of_the_srgb_curve() {
    let light = Wash {
        source: Vec3::splat(0.25),
        centre: Vec2::ZERO,
        ambient: 0.01,
        falloff: Vec2::splat(8.),
    };
    // The first five percent of a backlit fold includes values below
    // one linear 8-bit step. Even these need several visible tones.
    let values: [u8; 128] = std::array::from_fn(|i| light.at(0, 0, i as f32 / 4096.)[0]);
    assert_eq!(values[0], 0);
    assert!(values[4] > 0 && values[127] > 20);
    assert!(values.windows(2).all(|w| w[0] <= w[1] && w[1] <= w[0] + 1));
}

#[test]
fn evening_light_has_a_peak_and_falls_off_on_the_correct_side() {
    // Measure the emitted data, including the sRGB encoding and the curtain
    // occlusion, so a uniform pane or an upside-down lamp fails this test.
    let mut r = stream(148, u64::from_le_bytes(*b"WashTest"));
    let mut hits = [0; 2];
    for seed in 0..48 {
        let stack = Stack::sample(Vec3::splat(0.2), seed % 3 == 0, &mut r);
        for pane in [Ceiling, Lamp] {
            let wash = Wash::sample(pane, &mut r).unwrap();
            let mut halves = [0f32; 2];
            let mut maximum = 0f32;
            for x in 0..WIDTH {
                for y in 0..WIDTH {
                    let (_, through) = stack.texel(pane, x, y);
                    let [r, g, b] = wash.at(x, y, through);
                    if through == 0. {
                        assert_eq!([r, g, b], [0; 3]);
                    }
                    let c = Color::srgb_u8(r, g, b).to_linear();
                    let value = PEAK * (0.2126 * c.red + 0.7152 * c.green + 0.0722 * c.blue);
                    maximum = maximum.max(value);
                    halves[usize::from(y >= WIDTH / 2)] += value;
                }
            }
            let mean = (halves[0] + halves[1]) / (WIDTH * WIDTH) as f32;
            assert!((0.9..8.4).contains(&maximum) && maximum > mean * 2.);
            let region = usize::from(pane == Lamp);
            if halves[region] > 1.08 * halves[1 - region] {
                hits[region] += 1;
            }
        }
    }
    assert!(
        hits[0] >= 45 && hits[1] >= 39,
        "correct half in 48 samples of each light {hits:?}"
    );
}
