use super::*;
use crate::scene::procedural_indoor::domain::SceneDomain;

#[test]
fn the_pre_layered_cumulus_map_replays_its_archived_texels() {
    let mut scene =
        IndoorManifest::generate_with_humans(1, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    scene.generator_version = 416;
    scene.sun_elevation = 24_f32.to_radians();
    scene.sun_azimuth = -0.8;
    let photometry = &mut scene
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .photometry;
    photometry.sky_distribution = Some(SkyDistribution::sample(1, 0.9545951));
    photometry.sky_radiance = Vec3::new(2083.17, 2444.1543, 3155.4521);
    // From the archived generator-328 seed-1 cumulus map, still used through 416.
    let map = bake(&scene).unwrap();
    assert_eq!(map.field.size, 64);
    assert!(map
        .emission
        .abs_diff_eq(Vec3::new(7588.502, 7436.8896, 7068.554), 0.05));
    let bytes = map.texture.data.unwrap();
    for (x, y, rgb) in [
        (0, 0, [213, 212, 208]),
        (13, 9, [136, 149, 175]),
        (31, 31, [232, 235, 234]),
        (48, 25, [100, 121, 158]),
        (61, 51, [175, 182, 195]),
        (63, 63, [189, 195, 202]),
    ] {
        let i = 4 * (64 * y + x);
        assert_eq!(bytes[i..i + 3], rgb);
    }
}

fn projected_directions(count: usize) -> impl Iterator<Item = Vec3> {
    (0..count).map(move |i| {
        let r = ((i as f32 + 0.5) / count as f32).sqrt();
        let az = Vec2::from_angle(i as f32 * 2.3999631);
        Vec3::new(r * az.x, (1. - r * r).sqrt(), r * az.y)
    })
}

#[test]
fn detailed_weather_resolves_the_continuous_radiance_between_texels() {
    let sun = Vec3::new(0.72, 0.46, -0.52).normalize();
    let mut comparisons = 0;
    let mut layered = 0;
    let mut squared = [0_f64; 2];
    for seed in 0..96 {
        let distribution = SceneDomain::sample(seed)
            .photometry
            .sky_distribution
            .unwrap();
        let weather = clouds::Weather::sample(distribution, clouds::LAYERED_VERSION);
        if weather.size == BASE_SIZE {
            continue;
        }
        layered += usize::from(weather.upper.is_some());
        let noise = OpenSimplex::new(distribution.cloud_seed);
        let sky = clouds::Daylight::new(distribution, weather, sun, &noise);
        let sample = |d| sky.relative(d, &noise);
        let fields = [BASE_SIZE, sky.size].map(|n| bake_field(n, Vec3::ONE, sample).field);
        let samples: Vec<_> = projected_directions(4096).map(|d| (d, sample(d))).collect();
        let mean = samples.iter().map(|s| s.1).sum::<Vec3>() / samples.len() as f32;
        for (d, reference) in samples {
            for (sum, field) in squared.iter_mut().zip(&fields) {
                *sum += (field.radiance(d, Vec3::ONE) - reference / mean).length_squared() as f64;
            }
        }
        comparisons += 1;
        if comparisons == 20 {
            break;
        }
    }
    assert!(comparisons == 20 && layered >= 2);
    let rms = squared.map(|s| (s / (3 * comparisons * 4096) as f64).sqrt());
    eprintln!("{comparisons} skies, {layered} with high ice, same-weather linear RGB RMS at 64 and {DETAILED_SIZE}: {rms:?}");
    assert!(rms[1] < 0.65 * rms[0], "{rms:?}");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "paired timing of the once-per-room CPU sky bake across native weather seeds"]
fn measure_adaptive_sky_bake() {
    use std::{hint::black_box, time::Instant};
    let mut scene =
        IndoorManifest::generate_with_humans(1, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let mut rows = Vec::new();
    for seed in 0..96 {
        let p = SceneDomain::sample(seed).photometry;
        let distribution = p.sky_distribution.unwrap();
        scene
            .program
            .as_mut()
            .unwrap()
            .domain
            .as_mut()
            .unwrap()
            .photometry = p;
        let weather = clouds::Weather::sample(distribution, clouds::LAYERED_VERSION);
        let mut time = |v| {
            scene.generator_version = v;
            let start = Instant::now();
            let map = black_box(bake(black_box(&scene)).unwrap());
            let elapsed = start.elapsed().as_secs_f64() * 1e3;
            (elapsed, map)
        };
        if seed == 0 {
            time(416);
            time(417);
        }
        let (before, after) = if seed % 2 == 0 {
            (time(416), time(417))
        } else {
            let b = time(417);
            (time(416), b)
        };
        assert_eq!(before.1.field.size, 64);
        assert_eq!(after.1.field.size, weather.size);
        if weather.size == BASE_SIZE {
            assert_eq!(before.1.texture.data, after.1.texture.data);
            assert_eq!(before.1.emission, after.1.emission);
        }
        let mean = scene.sky_radiance();
        let error = (projected_mean(&after.1.field, mean) / mean - 1.)
            .abs()
            .max_element();
        assert!(error < 0.004, "seed {seed} error {error}");
        rows.push(
            serde_json::json!({"seed":seed,"lower":format!("{:?}", weather.lower.form),
            "high_cirrus":weather.upper.is_some(),"size":weather.size,"before_ms":before.0,
            "after_ms":after.0,"energy_relative_error":error}),
        );
    }
    if let Some(path) = std::env::var_os("ZEROVERSE_SKY_COST") {
        std::fs::write(path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
    }
}
