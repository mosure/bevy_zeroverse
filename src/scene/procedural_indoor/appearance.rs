//! Appearance factors applied after furnishing, before material and light creation.
//! They never resample architecture, objects, people, cameras or family identity.
use super::{
    domain::SceneDomain,
    layout::{stream, IndoorManifest},
    materials,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AppearanceSettings {
    /// Per-camera RGB sensor policy, applied after rendering.
    pub sensor: crate::render::sensor::SensorArtifactSettings,
    pub material_seed: Option<u64>,
    pub lighting_seed: Option<u64>,
    /// Scale material relief and pattern contrast; geometry detail is unchanged.
    pub material_detail: f32,
    /// Uniform dimming of electric, sun, sky and ambient illumination.
    pub illumination_scale: f32,
    /// Added to EV100: positive values darken the renderer's exposure.
    pub exposure_ev100_offset: f32,
}
impl Default for AppearanceSettings {
    fn default() -> Self {
        Self {
            sensor: Default::default(),
            material_seed: None,
            lighting_seed: None,
            material_detail: 1.,
            illumination_scale: 1.,
            exposure_ev100_offset: 0.,
        }
    }
}
impl AppearanceSettings {
    pub fn parse(json: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(json).map_err(|e| format!("indoor_appearance: {e}"))?;
        settings.validate()?;
        Ok(settings)
    }
    pub fn validate(&self) -> Result<(), String> {
        self.sensor.validate()?;
        if !(0.0..=1.0).contains(&self.material_detail)
            || !(0.05..=1.0).contains(&self.illumination_scale)
            || !(-2.0..=2.0).contains(&self.exposure_ev100_offset)
        {
            return Err("indoor_appearance requires material_detail in [0,1], illumination_scale in [0.05,1], exposure_ev100_offset in [-2,2]".into());
        }
        Ok(())
    }
}

/// Older saved rooms omitted the inactive aperture policy. Early finite-aperture
/// recordings always applied both blurs. New manifests store the complete policy.
pub(super) fn deserialize_recorded<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<AppearanceSettings>, D::Error> {
    let Some(mut value) = Option::<serde_json::Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    if let Some(sensor) = value.get_mut("sensor").and_then(|s| s.as_object_mut()) {
        if let Some(focus) = sensor.get_mut("depth_of_field") {
            if let Some(fields) = focus.as_object_mut() {
                fields.entry("probability").or_insert(0.0.into());
                fields
                    .entry("combine_with_uniform_blur")
                    .or_insert(true.into());
            }
        } else {
            sensor.insert(
                "depth_of_field".into(),
                serde_json::json!({"probability": 0.0}),
            );
        }
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(serde::de::Error::custom)
}

impl IndoorManifest {
    pub fn material_seed(&self) -> u64 {
        self.appearance
            .as_ref()
            .and_then(|a| a.material_seed)
            .unwrap_or(self.seed)
    }
    pub fn apply_appearance(&mut self, settings: AppearanceSettings) -> Result<(), String> {
        settings.validate()?;
        if self.appearance.is_some() {
            return Err(
                "apply appearance to a fresh manifest; repeated dimming is ambiguous".into(),
            );
        }
        // A sensor-only intervention must preserve the original lighting and per-view RGB source.
        if settings.material_seed.is_none()
            && settings.lighting_seed.is_none()
            && settings.material_detail == 1.
            && settings.illumination_scale == 1.
            && settings.exposure_ev100_offset == 0.
        {
            self.appearance = Some(settings);
            return Ok(());
        }
        let program = self
            .program
            .as_mut()
            .ok_or("appearance factors require a procedural program")?;
        let domain = program
            .domain
            .as_mut()
            .ok_or("appearance factors require photometry")?;
        if let Some(seed) = settings.material_seed {
            program.materials = materials::program::sample(seed);
            materials::program::room_floor_finish(
                &mut program.materials,
                self.floor_style,
                self.layout,
                self.generator_version,
            );
            if let Some(stock) = program
                .finishes
                .as_mut()
                .and_then(|f| f.interior_glazing.as_mut())
                .and_then(|p| p.vision_panels.as_mut())
            {
                stock.apply_material_seed(seed);
            }
        }
        for recipe in &mut program.materials {
            recipe.detail_scale =
                (settings.material_detail != 1.).then_some(settings.material_detail);
            recipe.relief_m *= settings.material_detail;
            recipe.contrast *= settings.material_detail;
        }
        if let Some(seed) = settings.lighting_seed {
            let lighting =
                SceneDomain::sample_with_illuminants(seed, domain.photometry.illuminant_model);
            domain.photometry = lighting.photometry;
            domain.target_lux = lighting.target_lux;
            domain.fixture_kelvin = lighting.fixture_kelvin;
            let mut rng = stream(seed, 348);
            self.sun_elevation = rng.random_range(0.08..1.3);
            self.sun_azimuth = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        }
        self.target_lux = domain.target_lux;
        self.daylight_lux = domain.photometry.sun_lux;
        self.light_kelvin = domain.fixture_kelvin;
        let reseed = settings.lighting_seed.is_some();
        let scale = settings.illumination_scale;
        let offset = settings.exposure_ev100_offset;
        self.appearance = Some(settings);
        if reseed {
            self.meter_indoor_lighting();
        }
        let domain = self.program.as_mut().unwrap().domain.as_mut().unwrap();
        domain.target_lux *= scale;
        domain.photometry.sun_lux *= scale;
        domain.photometry.sky_radiance *= scale;
        domain.photometry.environment_intensity *= scale;
        domain.photometry.ev100 += offset;
        domain.validate()?;
        self.target_lux = domain.target_lux;
        self.daylight_lux = domain.photometry.sun_lux;
        self.lighting = domain.photometry.mood();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saved_rooms_replay_their_blur_policy_and_new_requests_inherit_the_current_share() {
        let appearance = AppearanceSettings::parse(r#"{"sensor":{"probability":1}}"#).unwrap();
        assert_eq!(appearance.sensor.depth_of_field.probability, 0.20);
        let mut scene =
            IndoorManifest::generate(7, super::super::layout::IndoorLayout::Mixed, 0.65, 2)
                .unwrap();
        scene.apply_appearance(appearance.clone()).unwrap();
        let mut saved = serde_json::to_value(&scene).unwrap();
        let read = |data| {
            serde_json::from_value::<IndoorManifest>(data)
                .unwrap()
                .appearance
                .unwrap()
        };
        assert_eq!(read(saved.clone()), appearance);
        let packed = rmp_serde::to_vec_named(&scene).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<IndoorManifest>(&packed)
                .unwrap()
                .appearance
                .as_ref(),
            Some(&appearance)
        );
        let key = "/appearance/sensor/depth_of_field";
        let focus = saved.pointer_mut(key).unwrap().as_object_mut().unwrap();
        focus.remove("combine_with_uniform_blur");
        let stacked = read(saved.clone());
        assert!(stacked.sensor.depth_of_field.combine_with_uniform_blur);
        assert_eq!(stacked.sensor.depth_of_field.probability, 0.20);
        saved["appearance"]["sensor"]
            .as_object_mut()
            .unwrap()
            .remove("depth_of_field");
        let previous = read(saved);
        assert_eq!(previous.sensor.depth_of_field.probability, 0.);
        for i in 0..32 {
            let p = previous.sensor.profile(scene.seed, i).unwrap();
            assert!(p.depth_of_field.is_none() && p.blur_axes_px512[0] > 0.);
        }
    }

    #[test]
    fn detail_intervention_survives_every_sampled_finish_structure() {
        let original =
            IndoorManifest::generate(7, super::super::layout::IndoorLayout::Mixed, 0.65, 2)
                .unwrap();
        for detail in [0., 0.25, 1.] {
            let mut scene = original.clone();
            scene
                .apply_appearance(AppearanceSettings {
                    material_detail: detail,
                    ..Default::default()
                })
                .unwrap();
            for (base, changed) in original
                .program
                .as_ref()
                .unwrap()
                .materials
                .iter()
                .zip(&scene.program.as_ref().unwrap().materials)
            {
                for slot in 0..12 {
                    let a = base.variant(slot);
                    let b = changed.variant(slot);
                    b.validate().unwrap();
                    assert!(
                        (b.relief_m - a.relief_m * detail).abs() < 1e-9,
                        "{:?}/{slot}",
                        a.surface
                    );
                    assert!((b.contrast - a.contrast * detail).abs() < 1e-7);
                    assert_eq!(a.roughness, b.roughness);
                    assert_eq!(a.color, b.color);
                }
            }
        }
    }
    #[test]
    fn factors_preserve_geometry_people_cameras_and_the_scene_family_seed() {
        use super::super::architecture::interior_glazing::InteriorGlazing;
        let original =
            IndoorManifest::generate(7, super::super::layout::IndoorLayout::Mixed, 0.65, 2)
                .unwrap();
        let stock = |s: &IndoorManifest| {
            InteriorGlazing::for_scene(s)
                .unwrap()
                .vision_panels
                .clone()
                .unwrap()
        };
        let initial = stock(&original);
        for settings in [
            AppearanceSettings {
                material_seed: Some(55),
                ..Default::default()
            },
            AppearanceSettings {
                lighting_seed: Some(88),
                ..Default::default()
            },
            AppearanceSettings {
                material_detail: 0.2,
                ..Default::default()
            },
            AppearanceSettings {
                illumination_scale: 0.05,
                exposure_ev100_offset: 1.,
                ..Default::default()
            },
        ] {
            let mut scene = original.clone();
            scene.apply_appearance(settings.clone()).unwrap();
            assert_eq!(scene.seed, original.seed);
            assert_eq!(scene.objects, original.objects);
            assert_eq!(scene.humans, original.humans);
            assert_eq!(scene.cameras, original.cameras);
            assert_eq!(scene.envelope, original.envelope);
            let mut installed = stock(&scene);
            if settings.material_seed.is_some() {
                assert_ne!(
                    installed.glass.glass_recipe().attenuation,
                    initial.glass.glass_recipe().attenuation
                );
                assert_ne!(
                    installed.glass.frost_roughness,
                    initial.glass.frost_roughness
                );
                installed.glass.installation = initial.glass.installation;
                installed.glass.frost_roughness = initial.glass.frost_roughness;
            }
            assert_eq!(installed, initial);
            assert_eq!(
                scene.program.as_ref().unwrap().partitions,
                original.program.as_ref().unwrap().partitions
            );
            super::super::validation::validate_layout(&scene).unwrap();
            if settings.lighting_seed.is_none() && settings.illumination_scale == 1. {
                assert_eq!(
                    scene.domain().unwrap().photometry,
                    original.domain().unwrap().photometry
                );
            }
            if settings.material_seed.is_none() && settings.material_detail == 1. {
                assert_eq!(
                    scene.program.as_ref().unwrap().materials,
                    original.program.as_ref().unwrap().materials
                );
            }
            assert!(scene.apply_appearance(settings).is_err());
        }
    }
}
