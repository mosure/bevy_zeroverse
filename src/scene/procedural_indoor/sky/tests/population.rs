//! Counterbalanced CPU qualification of the actual encoded sky map.
use super::*;
use crate::scene::procedural_indoor::domain::SceneDomain;
use serde_json::json;
use std::{collections::BTreeMap, hint::black_box, path::PathBuf, time::Instant};

fn horizon_detail(map: &SkyMap, mean: Vec3) -> f32 {
    // Fractional RMS luminance change across 5.625 degrees at 20 degrees elevation.
    let ring: [f32; 64] = std::array::from_fn(|i| {
        let az = Vec2::from_angle(std::f32::consts::TAU * i as f32 / 64.);
        let (y, radius) = 20_f32.to_radians().sin_cos();
        let d = Vec3::new(az.x * radius, y, az.y * radius);
        map.field
            .radiance(d, mean)
            .dot(Vec3::new(0.2126, 0.7152, 0.0722))
    });
    let squared: f32 = (0..ring.len())
        .map(|i| (ring[i] - ring[(i + 1) % ring.len()]).powi(2))
        .sum();
    (squared / ring.len() as f32).sqrt() / (ring.iter().sum::<f32>() / ring.len() as f32)
}

#[test]
#[ignore = "counterbalanced sky-map audit; ZEROVERSE_SKY_AUDIT_DIR optionally saves sampled maps"]
fn measure_directional_weather_population() {
    let out = std::env::var_os("ZEROVERSE_SKY_AUDIT_DIR").map(PathBuf::from);
    if let Some(out) = &out {
        std::fs::create_dir_all(out).unwrap();
    }
    let mut scene =
        IndoorManifest::generate_with_humans(73161, IndoorLayout::Cafe, 0.65, 0, 0.).unwrap();
    // Hold the scene and solar direction fixed across the two algorithms.
    scene.sun_elevation = 24_f32.to_radians();
    scene.sun_azimuth = -0.8;
    black_box(bake(&scene).unwrap());
    let mut counts = BTreeMap::new();
    let mut rows = Vec::new();
    for seed in 0..256 {
        let p = SceneDomain::sample(seed).photometry;
        let sky = p.sky_distribution.unwrap();
        let mean = p.sky_radiance;
        scene
            .program
            .as_mut()
            .unwrap()
            .domain
            .as_mut()
            .unwrap()
            .photometry = p;
        let layer = clouds::CloudLayer::sample(sky);
        let form = format!("{:?}", layer.form);
        let count = counts.entry(form.clone()).or_insert(0);
        *count += 1;
        let mut encode = |version| {
            scene.generator_version = version;
            let start = Instant::now();
            let map = black_box(bake(black_box(&scene)).unwrap());
            (map, start.elapsed().as_secs_f64() * 1e6)
        };
        let (old, new) = if seed % 2 == 0 {
            (
                encode(clouds::FIRST_VERSION - 1),
                encode(clouds::FIRST_VERSION),
            )
        } else {
            let new = encode(clouds::FIRST_VERSION);
            (encode(clouds::FIRST_VERSION - 1), new)
        };
        if let Some(dir) = out.as_ref().filter(|_| *count <= 2) {
            std::fs::write(
                dir.join(format!("sky-{seed}.rgba")),
                new.0.texture.data.as_ref().unwrap(),
            )
            .unwrap();
        }
        rows.push(json!({"seed":seed, "form":form, "beam_transmission":sky.beam_transmission,
            "cover_prior":layer.cover, "stretch":layer.stretch, "mean":mean, "emission":new.0.emission,
            "legacy_us":old.1, "current_us":new.1, "legacy_detail":horizon_detail(&old.0,mean),
            "current_detail":horizon_detail(&new.0,mean)}));
    }
    assert_eq!(counts.len(), 4);
    if let Some(dir) = out {
        let data = json!({"map_size":BASE_SIZE, "counts":counts, "rows":rows});
        std::fs::write(
            dir.join("population.json"),
            serde_json::to_vec_pretty(&data).unwrap(),
        )
        .unwrap();
    }
    eprintln!("256 matched sky pairs {counts:?}");
}
