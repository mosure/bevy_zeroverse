//! Finite-aperture optics for a logical camera, in metres and f-stops.
use super::SamplingCurve;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DepthOfFieldSettings {
    /// Share of augmented cameras that use finite-aperture blur.
    pub probability: f32,
    /// Also apply the sampled frame-wide blur to cameras with finite-aperture optics.
    pub combine_with_uniform_blur: bool,
    pub focus_distance_m: [f32; 2],
    pub f_number: [f32; 2],
    pub focus_curve: SamplingCurve,
    pub aperture_curve: SamplingCurve,
    /// Override the lens/mount-dependent sensor format, for example `[24,24]`.
    pub sensor_short_edge_mm: Option<[f32; 2]>,
}

impl Default for DepthOfFieldSettings {
    fn default() -> Self {
        Self {
            probability: 0.20,
            combine_with_uniform_blur: false,
            focus_distance_m: [0.65, 12.],
            f_number: [1.4, 8.],
            focus_curve: Default::default(),
            aperture_curve: Default::default(),
            sensor_short_edge_mm: None,
        }
    }
}

impl DepthOfFieldSettings {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.).contains(&self.probability) {
            return Err("sensor.depth_of_field.probability must be in [0,1]".into());
        }
        for (name, [lo, hi], limits) in [
            ("focus_distance_m", self.focus_distance_m, 0.25..=100.),
            ("f_number", self.f_number, 1.0..=32.),
            (
                "sensor_short_edge_mm",
                self.sensor_short_edge_mm.unwrap_or([3., 24.]),
                2.0..=54.,
            ),
        ] {
            if !(limits.contains(&lo) && limits.contains(&hi) && lo <= hi) {
                return Err(format!(
                    "sensor.depth_of_field.{name} must have ordered endpoints in {limits:?}"
                ));
            }
        }
        self.focus_curve.validate("depth_of_field.focus_curve")?;
        self.aperture_curve
            .validate("depth_of_field.aperture_curve")
    }

    /// Focus-distance quantile in metres, conditional on camera type and mount.
    pub fn focus_quantile(&self, q: f32, angular: bool, ceiling: bool) -> f32 {
        let power = if ceiling {
            0.40
        } else if angular {
            0.73
        } else {
            1.
        };
        log_sample(
            self.focus_distance_m,
            self.focus_curve.quantile(q).powf(power),
        )
    }

    /// F-number quantile. The neutral curve is uniform in photographic stops.
    pub fn aperture_quantile(&self, q: f32) -> f32 {
        log_sample(self.f_number, self.aperture_curve.quantile(q))
    }

    pub(super) fn sample(
        &self,
        seed: u64,
        index: usize,
        angular: bool,
        ceiling: bool,
    ) -> Option<DepthOfFieldProfile> {
        if self.probability <= 0. {
            return None;
        }
        let mut rng = crate::scene::procedural_indoor::layout::stream(
            seed,
            0x464f_4355_0000_0000 | index as u64,
        );
        if rng.random::<f32>() >= self.probability {
            return None;
        }
        // Cover compact, interchangeable-lens and security cameras. Mount and
        // lens shift the distributions without assigning a single look to a rig.
        let compact = rng.random_bool(if ceiling {
            0.97
        } else if angular {
            0.80
        } else {
            0.38
        });
        let short_edge =
            self.sensor_short_edge_mm
                .unwrap_or(if compact { [3.0, 8.8] } else { [12., 24.] });
        Some(DepthOfFieldProfile {
            focus_distance_m: self.focus_quantile(rng.random(), angular, ceiling),
            f_number: self.aperture_quantile(rng.random()),
            sensor_short_edge_mm: log_sample(short_edge, rng.random::<f32>()),
            aperture_blades: rng.random_range(5..=11),
            aperture_rotation_rad: rng.random_range(0.0..std::f32::consts::TAU),
        })
    }
}

fn log_sample([lo, hi]: [f32; 2], u: f32) -> f32 {
    if u == 0. {
        lo
    } else if u == 1. {
        hi
    } else {
        lo * (hi / lo).powf(u)
    }
}

/// Seed-stable realized optics. Focal length in pixels is given by the exported
/// calibration. The physical sensor short edge converts it to millimetres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepthOfFieldProfile {
    pub focus_distance_m: f32,
    pub f_number: f32,
    pub sensor_short_edge_mm: f32,
    pub aperture_blades: u32,
    pub aperture_rotation_rad: f32,
}

impl DepthOfFieldProfile {
    /// Resolve the metric lens from the actual image dimensions and calibration.
    pub fn resolve(&self, k: &crate::camera::lens::CameraCalibration) -> ResolvedDepthOfField {
        let [w, h] = k.image_size;
        let (fx, fy) = (k.k[0][0], k.k[1][1]);
        let pitch_m = self.sensor_short_edge_mm * 0.001 / w.min(h) as f32;
        let s = self.focus_distance_m;
        let short_focal_px = if w < h { fx } else { fy };
        // An extreme telephoto crop with very close focus can imply an
        // impossible object distance. Bound the physical format at 1:1 macro.
        let f = (short_focal_px * pitch_m).min(0.5 * s);
        let gain = 0.5 * f / self.f_number * s / (s - f);
        ResolvedDepthOfField {
            focal_length_mm: 1000. * f,
            effective_sensor_short_edge_mm: 1000. * f / short_focal_px * w.min(h) as f32,
            coc_gain_px_m: [fx * gain, fy * gain],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDepthOfField {
    pub focal_length_mm: f32,
    pub effective_sensor_short_edge_mm: f32,
    /// Unclipped blur radii in output pixels equal these gains times
    /// `abs(1 / subject_distance_m - 1 / focus_distance_m)`.
    pub coc_gain_px_m: [f32; 2],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::lens::CameraCalibration;
    use crate::render::sensor::{CameraSensorProfile, SensorArtifactSettings};

    #[test]
    fn depth_of_field_sampling_is_seeded_conditioned_and_replays_existing_optics() {
        let old = SensorArtifactSettings {
            probability: 0.65,
            depth_of_field: DepthOfFieldSettings {
                probability: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let new = SensorArtifactSettings {
            depth_of_field: DepthOfFieldSettings {
                probability: 0.5,
                ..Default::default()
            },
            ..old
        };
        let stacked = SensorArtifactSettings {
            depth_of_field: DepthOfFieldSettings {
                combine_with_uniform_blur: true,
                ..new.depth_of_field
            },
            ..new
        };
        let mut sampled = 0;
        let mut ceiling_focus = Vec::new();
        let mut room_focus = Vec::new();
        let mut compact_counts = [0usize; 3];
        let mut blades = [false; 7];
        for seed in 0..4096 {
            let base = old.profile(seed, 3);
            let v = new.profile(seed, 3);
            let combined = stacked.profile(seed, 3);
            let focus = v.and_then(|p| p.depth_of_field);
            assert_eq!(
                combined,
                base.map(|p| CameraSensorProfile {
                    depth_of_field: focus,
                    ..p
                })
            );
            let expected = combined.map(|mut p| {
                if focus.is_some() {
                    p.blur_axes_px512 = [0.; 2];
                }
                p
            });
            assert_eq!(v, expected);
            assert_eq!(v, new.profile(seed, 3));
            if let Some(p) = v.and_then(|v| v.depth_of_field) {
                sampled += 1;
                let fisheye = new
                    .sample_profile(seed, 3, true, false)
                    .unwrap()
                    .depth_of_field
                    .unwrap();
                let mounted = new
                    .sample_profile(seed, 3, true, true)
                    .unwrap()
                    .depth_of_field
                    .unwrap();
                assert!(p.focus_distance_m <= fisheye.focus_distance_m);
                assert!(fisheye.focus_distance_m <= mounted.focus_distance_m);
                assert_eq!(p.f_number, mounted.f_number);
                assert!((1.4..=8.).contains(&p.f_number));
                assert!((0.65..=12.).contains(&p.focus_distance_m));
                for (count, optic) in compact_counts.iter_mut().zip([p, fisheye, mounted]) {
                    *count += usize::from(optic.sensor_short_edge_mm < 10.);
                    blades[(optic.aperture_blades - 5) as usize] = true;
                }
                ceiling_focus.push(mounted.focus_distance_m);
                room_focus.push(p.focus_distance_m);
            }
        }
        assert!((1220..1450).contains(&sampled), "{sampled}");
        for (count, expected) in compact_counts.into_iter().zip([0.38, 0.80, 0.97]) {
            assert!((count as f32 / sampled as f32 - expected).abs() < 0.04);
        }
        assert!(blades.into_iter().all(|seen| seen));
        for v in [&mut room_focus, &mut ceiling_focus] {
            v.sort_unstable_by(f32::total_cmp);
        }
        assert!(room_focus[sampled / 2] < 3.3 && ceiling_focus[sampled / 2] > 5.0);
        let json = serde_json::to_value(old).unwrap();
        assert_eq!(json["depth_of_field"]["probability"], 0.);
        assert_eq!(
            serde_json::from_value::<SensorArtifactSettings>(json).unwrap(),
            old
        );
    }

    #[test]
    fn default_dynamic_camera_population_splits_the_existing_blur_budget() {
        let config = crate::app::BevyZeroverseConfig {
            dynamic_scene: true,
            ..Default::default()
        };
        let sensor = config
            .effective_indoor_appearance()
            .unwrap()
            .unwrap()
            .sensor;
        assert_eq!(sensor.probability, 0.25);
        assert_eq!(sensor.depth_of_field.probability, 0.20);
        let mut by_camera = [[0usize; 3]; 8];
        for seed in 0..8192 {
            for (i, counts) in by_camera.iter_mut().enumerate() {
                match sensor.profile(seed, i) {
                    None => counts[0] += 1,
                    Some(p) if p.depth_of_field.is_some() => {
                        assert_eq!(p.blur_axes_px512, [0.; 2]);
                        counts[2] += 1;
                    }
                    Some(p) => {
                        assert!(p.blur_axes_px512.iter().all(|&r| r > 0.));
                        counts[1] += 1;
                    }
                }
            }
        }
        let mut totals = [0; 3];
        for counts in by_camera {
            for (i, expected) in [0.75, 0.20, 0.05].into_iter().enumerate() {
                assert!(
                    (counts[i] as f32 / 8192. - expected).abs() < 0.02,
                    "{counts:?}"
                );
                totals[i] += counts[i];
            }
        }
        for (count, expected) in totals.into_iter().zip([0.75, 0.20, 0.05]) {
            assert!((count as f32 / 65536. - expected).abs() < 0.005);
        }
        println!("Dynamic preset, 8192 rooms x 8 cameras: [clean, uniform blur, depth of field] = {totals:?}");
    }

    #[test]
    fn thin_lens_matches_known_metric_camera_and_scales_with_aperture_and_resolution() {
        let mut p = DepthOfFieldProfile {
            focus_distance_m: 2.,
            f_number: 2.,
            sensor_short_edge_mm: 24.,
            aperture_blades: 7,
            aperture_rotation_rad: 0.,
        };
        // Square 24 mm sensor, 12 mm lens, 512 px focal length.
        let k =
            |n| CameraCalibration::centered_pinhole(n, n, std::f32::consts::FRAC_PI_2, 1.).unwrap();
        let gain = p.resolve(&k(1024)).coc_gain_px_m[0];
        assert!((gain - 1.54527).abs() < 0.001);
        assert!((gain * 0.5 - 0.77264).abs() < 0.001); // infinity at 2 m focus
        assert!((p.resolve(&k(512)).coc_gain_px_m[0] * 2. - gain).abs() < 1e-5);
        p.f_number = 4.;
        assert!((p.resolve(&k(1024)).coc_gain_px_m[0] * 2. - gain).abs() < 1e-5);
        let extreme = CameraCalibration::centered_pinhole(64, 1024, 0.2, 0.0625).unwrap();
        p.focus_distance_m = 0.25;
        let close = p.resolve(&extreme);
        assert_eq!(close.focal_length_mm, 125.0);
        assert!(close.effective_sensor_short_edge_mm < p.sensor_short_edge_mm);
        assert!(close.coc_gain_px_m.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn fixed_ranges_and_explicit_zero_and_full_shares() {
        let mut s = DepthOfFieldSettings {
            probability: 1.,
            focus_distance_m: [2., 2.],
            f_number: [4., 4.],
            ..Default::default()
        };
        assert!(s.validate().is_ok());
        let optic = s.sample(5, 0, false, false).unwrap();
        assert_eq!((optic.focus_distance_m, optic.f_number), (2., 4.));
        s.f_number = [4., 2.];
        assert!(s.validate().is_err());
        s.f_number = [1., f32::NAN];
        assert!(s.validate().is_err());
        s = DepthOfFieldSettings {
            probability: 0.,
            ..Default::default()
        };
        assert!(s.sample(5, 0, false, false).is_none());
        let only = SensorArtifactSettings {
            probability: 1.,
            blur: 0.,
            smudge: 0.,
            flare: 0.,
            noise: 0.,
            depth_of_field: DepthOfFieldSettings {
                probability: 1.,
                ..s
            },
            ..Default::default()
        };
        assert!(only.profile(22, 0).unwrap().depth_of_field.is_some());
        assert!(SensorArtifactSettings {
            probability: 0.,
            ..only
        }
        .profile(22, 0)
        .is_none());
    }
}
