mod detail;
#[cfg(not(target_arch = "wasm32"))]
mod population;

use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;

// Independent quadrature using a uniform projected disk, including decoded texel filtering.
fn projected_mean(field: &SkyField, mean: Vec3) -> Vec3 {
    let mut integral = Vec3::ZERO;
    for i in 0..8192 {
        let r = ((i as f32 + 0.5) / 8192.).sqrt();
        let spin = Vec2::from_angle(i as f32 * 2.3999631);
        let d = Vec3::new(r * spin.x, (1. - r * r).sqrt(), r * spin.y);
        let radiance = field.radiance(d, mean);
        assert!(radiance.is_finite() && radiance.min_element() > 0.);
        integral += radiance;
    }
    integral / 8192.
}

#[test]
fn directional_radiance_preserves_metered_irradiance_at_every_weather_extreme() {
    let mut scene =
        IndoorManifest::generate_with_humans(73161, IndoorLayout::Cafe, 0.65, 0, 0.).unwrap();
    for transmission in [0., 0.04, 0.45, 0.92, 1.] {
        let sky = SkyDistribution::sample(101, transmission);
        scene
            .program
            .as_mut()
            .unwrap()
            .domain
            .as_mut()
            .unwrap()
            .photometry
            .sky_distribution = Some(sky);
        let map = bake(&scene).unwrap();
        let mean = scene.sky_radiance();
        assert!(
            (projected_mean(&map.field, mean) / mean - 1.)
                .abs()
                .max_element()
                < 0.004
        );
        let horizon = map.field.radiance(Vec3::X, mean);
        let zenith = map.field.radiance(Vec3::Y, mean);
        if transmission == 0. {
            assert!(zenith.y > 2.3 * horizon.y);
        }
        if transmission == 1. {
            assert!(zenith.z / zenith.x > 1.5 * horizon.z / horizon.x);
        }
        assert_eq!(
            map.texture.data.as_ref().unwrap().len(),
            map.field.size.pow(2) * 4
        );
        assert_eq!(map.texture.data, bake(&scene).unwrap().texture.data);
    }
}

#[test]
fn changing_rig_or_material_does_not_resample_weather_and_legacy_light_is_uniform() {
    let mut scene =
        IndoorManifest::generate_with_humans(74222, IndoorLayout::Gallery, 0.65, 3, 0.).unwrap();
    let original = bake(&scene).unwrap();
    scene.cameras.clear();
    scene.world_yaw = 1.23;
    scene
        .apply_appearance(super::super::appearance::AppearanceSettings {
            material_seed: Some(2),
            illumination_scale: 0.5,
            ..default()
        })
        .unwrap();
    let dim = bake(&scene).unwrap();
    assert_eq!(original.texture.data, dim.texture.data);
    assert_eq!(original.emission * 0.5, dim.emission);
    scene
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .photometry
        .sky_distribution = None;
    assert!(bake(&scene).is_none());
    assert_eq!(SkyField::default().radiance(Vec3::X, Vec3::ONE), Vec3::ONE);
}

#[test]
fn cloud_forms_span_weather_conditions_and_preserve_metered_light() {
    use super::super::domain::SceneDomain;
    use clouds::{CloudForm, CloudLayer};

    let mut scene =
        IndoorManifest::generate_with_humans(74222, IndoorLayout::Gallery, 0.65, 0, 0.).unwrap();
    let mut counts = [0usize; 4];
    for seed in 0..512 {
        let p = SceneDomain::sample(seed).photometry;
        let sky = p.sky_distribution.unwrap();
        let layer = CloudLayer::sample(sky);
        let index = match layer.form {
            CloudForm::Clear => 0,
            CloudForm::Cirrus => 1,
            CloudForm::Cumulus => 2,
            CloudForm::Stratus => 3,
        };
        assert!((0.0..=1.).contains(&layer.cover));
        if layer.form == CloudForm::Clear {
            assert!(sky.beam_transmission > 0.4 && layer.cover == 0.);
        }
        counts[index] += 1;
        // Independently integrate several sampled skies per form, including
        // the effect of quantization and bilinear sampling of the actual map.
        if counts[index] <= 4 {
            let mean = p.sky_radiance;
            scene
                .program
                .as_mut()
                .unwrap()
                .domain
                .as_mut()
                .unwrap()
                .photometry = p;
            let map = bake(&scene).unwrap();
            let error = (projected_mean(&map.field, mean) / mean - 1.)
                .abs()
                .max_element();
            assert!(error < 0.004, "seed {seed} {:?}: {error}", layer.form);
            let replay = bake(&scene).unwrap();
            assert_eq!(map.texture.data, replay.texture.data);
            assert_eq!(map.emission, replay.emission);
        }
    }
    assert!(
        counts.iter().all(|&count| (32..300).contains(&count)),
        "{counts:?}"
    );
}

#[test]
fn older_manifests_restore_the_directional_sky_with_the_same_photometry() {
    let mut scene =
        IndoorManifest::generate_with_humans(73161, IndoorLayout::Cafe, 0.65, 0, 0.).unwrap();
    // Stored values from the independently exported generator-149 cafe snapshot.
    scene.sun_elevation = 1.2517447;
    scene.sun_azimuth = -0.65481734;
    let photometry = &mut scene
        .program
        .as_mut()
        .unwrap()
        .domain
        .as_mut()
        .unwrap()
        .photometry;
    photometry.sky_radiance = Vec3::new(2_237.633_3, 2_357.997_3, 2_545.867_7);
    photometry.sky_distribution = Some(SkyDistribution {
        beam_transmission: 0.41196972,
        haze: 0.55872554,
        cloud_frequency: 5.058318,
        cloud_seed: 992_879_480,
    });
    let new = bake(&scene).unwrap();
    scene.generator_version = 149;
    let old = bake(&scene).unwrap();
    assert_ne!(new.texture.data, old.texture.data);
    let pixels = old.texture.data.as_ref().unwrap();
    for (x, y, rgba) in [
        (0, 0, [164, 167, 172, 255]),
        (13, 9, [190, 195, 204, 255]),
        (31, 31, [239, 241, 245, 255]),
        (48, 25, [187, 197, 212, 255]),
        (61, 51, [166, 170, 178, 255]),
        (63, 63, [163, 166, 170, 255]),
    ] {
        let i = 4 * (y * BASE_SIZE + x);
        assert_eq!(pixels[i..i + 4], rgba);
    }
    assert!(old
        .emission
        .abs_diff_eq(Vec3::new(3_798.736_8, 3_745.213, 3_658.301_5), 0.05));
    let saved = serde_json::to_string(&scene).unwrap();
    let replay = bake(&serde_json::from_str(&saved).unwrap()).unwrap();
    assert_eq!(old.texture.data, replay.texture.data);
    assert_eq!(old.emission, replay.emission);
}
