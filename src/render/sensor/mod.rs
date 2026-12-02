//! Seeded, display-linear RGB image formation for logical indoor capture cameras.
//! Optical parameters are fixed on the camera. Only read/shot noise changes with time.
use bevy::prelude::Component;
use rand::Rng;
use serde::{Deserialize, Serialize};
mod focus;
mod sampling;
pub use focus::{DepthOfFieldProfile, DepthOfFieldSettings, ResolvedDepthOfField};
pub use sampling::{EffectSampling, SamplingCurve, SensorEffect, SensorSampling};

/// Probability selects cameras, independently of the rig and the scene contents.
/// Blur, smudge, flare and noise control severity in [0, 1]. The depth-of-field
/// share assigns some selected cameras finite-aperture optics in place of uniform blur.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SensorArtifactSettings {
    /// Change the optical realization of a fixed room without moving any geometry or cameras.
    pub seed_offset: u32,
    pub probability: f32,
    pub blur: f32,
    pub smudge: f32,
    pub flare: f32,
    pub noise: f32,
    pub sampling: SensorSampling,
    pub depth_of_field: DepthOfFieldSettings,
}
impl Default for SensorArtifactSettings {
    fn default() -> Self {
        Self {
            seed_offset: 0,
            probability: 0.,
            blur: 0.85,
            smudge: 0.75,
            flare: 0.65,
            noise: 0.8,
            sampling: Default::default(),
            depth_of_field: Default::default(),
        }
    }
}
impl SensorArtifactSettings {
    pub fn validate(&self) -> Result<(), String> {
        if [
            self.probability,
            self.blur,
            self.smudge,
            self.flare,
            self.noise,
        ]
        .into_iter()
        .all(|x| (0.0..=1.).contains(&x))
        {
            for effect in SensorEffect::ALL {
                effect.validate(self)?;
            }
            self.depth_of_field.validate()
        } else {
            Err(
                "sensor probability, blur, smudge, flare and noise must be finite and in [0,1]"
                    .into(),
            )
        }
    }
    pub fn profile(&self, room_seed: u64, camera: usize) -> Option<CameraSensorProfile> {
        self.sample_profile(room_seed, camera, false, false)
    }
    /// Includes the physical sensor and focus-distance distributions of this lens and mount.
    pub fn profile_for_camera(
        &self,
        room_seed: u64,
        index: usize,
        camera: &crate::scene::procedural_indoor::layout::IndoorCamera,
    ) -> Option<CameraSensorProfile> {
        self.sample_profile(
            room_seed,
            index,
            camera.fisheye.is_some(),
            camera.ceiling_mount.is_some(),
        )
    }
    fn sample_profile(
        &self,
        room_seed: u64,
        camera: usize,
        angular: bool,
        ceiling: bool,
    ) -> Option<CameraSensorProfile> {
        if self.probability == 0.
            || (self.depth_of_field.probability == 0.
                && SensorEffect::ALL
                    .into_iter()
                    .all(|effect| effect.probability(self) == 0.))
        {
            return None;
        }
        let seed = room_seed ^ u64::from(self.seed_offset).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut rng = crate::scene::procedural_indoor::layout::stream(
            seed,
            0x5345_4e53_0000_0000 | camera as u64,
        );
        if rng.random::<f32>() >= self.probability {
            return None;
        }
        let depth_of_field = self.depth_of_field.sample(seed, camera, angular, ceiling);
        let frame_allowed =
            depth_of_field.is_none() || self.depth_of_field.combine_with_uniform_blur;
        let [blur, smudge, flare, noise] = SensorEffect::ALL.map(|effect| {
            (effect != SensorEffect::Blur || frame_allowed) && effect.selected(self, seed, camera)
        });
        if depth_of_field.is_none() && !(blur || smudge || flare || noise) {
            return None;
        }
        // Always draw the same variates: interventions on one control must preserve the rest.
        let axis = rng.random_range(0.0..std::f32::consts::PI);
        let strength = |effect: SensorEffect, active, q| {
            if active {
                effect.strength_quantile(self, q)
            } else {
                0.
            }
        };
        let blur = strength(SensorEffect::Blur, blur, rng.random());
        let aspect = rng.random_range(0.15..1.);
        let smear_angle = rng.random_range(0.0..std::f32::consts::PI);
        let (sin, cos) = smear_angle.sin_cos();
        let width = rng.random_range(0.09..0.34);
        Some(CameraSensorProfile {
            blur_axes_px512: [blur, blur * aspect],
            blur_direction: [axis.cos(), axis.sin()],
            smudge_center_uv: [rng.random_range(0.04..0.96), rng.random_range(0.04..0.96)],
            smudge_direction: [cos, sin],
            smudge_radii: [width, width * rng.random_range(0.28..0.82)],
            smudge_mix: strength(SensorEffect::Smudge, smudge, rng.random()),
            scatter_px512: rng.random_range(3.5..13.),
            flare_gain: strength(SensorEffect::Flare, flare, rng.random()),
            ghost_scale: rng.random_range(0.48..1.18),
            highlight_knee: rng.random_range(0.53..0.82),
            ghost_radius_px512: rng.random_range(2.8..9.),
            ghost_tint: [
                rng.random_range(0.68..1.),
                rng.random_range(0.74..1.),
                rng.random_range(0.63..1.),
            ],
            read_std: {
                let read = rng.random_range(0.0007..0.006);
                if !noise {
                    0.
                } else if self.sampling.noise.strength == SamplingCurve::default() {
                    self.noise * read
                } else {
                    let q = ((read - 0.0007_f32) / 0.0053).clamp(0., 1.);
                    self.noise * (0.0007 + 0.0053 * self.sampling.noise.strength.quantile(q))
                }
            },
            shot_std: strength(SensorEffect::Noise, noise, rng.random()),
            noise_key: rng.random(),
            depth_of_field,
        })
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraSensorProfile {
    /// Blur and scatter lengths are output pixels at a 512-pixel short edge.
    pub blur_axes_px512: [f32; 2],
    pub blur_direction: [f32; 2],
    pub smudge_center_uv: [f32; 2],
    pub smudge_direction: [f32; 2],
    /// Semiaxes in units of the short edge, invariant to sensor aspect.
    pub smudge_radii: [f32; 2],
    pub smudge_mix: f32,
    pub scatter_px512: f32,
    pub flare_gain: f32,
    pub ghost_scale: f32,
    pub highlight_knee: f32,
    pub ghost_radius_px512: f32,
    pub ghost_tint: [f32; 3],
    /// Display-linear per-channel variance = read_std² + shot_std² × signal.
    pub read_std: f32,
    pub shot_std: f32,
    pub noise_key: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_of_field: Option<DepthOfFieldProfile>,
}
impl CameraSensorProfile {
    pub(crate) fn optical_camera(profile: Option<&Self>) -> bevy::prelude::Camera3d {
        use bevy::render::render_resource::TextureUsages;
        let mut camera = bevy::prelude::Camera3d::default();
        if profile.is_some_and(|p| p.depth_of_field.is_some()) {
            camera.depth_texture_usages = (TextureUsages::from(camera.depth_texture_usages)
                | TextureUsages::TEXTURE_BINDING)
                .into();
        }
        camera
    }

    pub fn noise_seed(&self, normalized_time: f32) -> u32 {
        self.noise_key
            ^ if normalized_time == 0. {
                0
            } else {
                normalized_time.to_bits()
            }
    }

    pub(crate) fn uniform(&self, factor: u32, center: [f32; 2], time: f32) -> ResolveParams {
        ResolveParams {
            header: [factor, self.noise_seed(time), 0, 0],
            blur: [
                self.blur_direction[0],
                self.blur_direction[1],
                self.blur_axes_px512[0],
                self.blur_axes_px512[1],
            ],
            patch: [
                self.smudge_center_uv[0],
                self.smudge_center_uv[1],
                self.smudge_radii[0],
                self.smudge_radii[1],
            ],
            scatter: [
                self.smudge_direction[0],
                self.smudge_direction[1],
                self.smudge_mix,
                self.scatter_px512,
            ],
            ghost: [center[0], center[1], self.ghost_scale, self.highlight_knee],
            tint: [
                self.ghost_tint[0],
                self.ghost_tint[1],
                self.ghost_tint[2],
                self.flare_gain,
            ],
            sensor: [self.read_std, self.shot_std, self.ghost_radius_px512, 0.],
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ResolveParams {
    pub header: [u32; 4],
    blur: [f32; 4],
    patch: [f32; 4],
    scatter: [f32; 4],
    ghost: [f32; 4],
    tint: [f32; 4],
    sensor: [f32; 4],
}

impl ResolveParams {
    pub(super) fn has_sensor_effects(&self) -> bool {
        self.blur[2] > 0.
            || self.scatter[2] > 0.
            || self.tint[3] > 0.
            || self.sensor[0] + self.sensor[1] > 0.
    }

    /// Size of the optional exact highlight lattice. Tiny frames, extreme aspect
    /// ratios and ghosts with little on-sensor coverage use the direct shader.
    pub(crate) fn flare_grid(&self, size: bevy::math::UVec2) -> Option<bevy::math::UVec2> {
        use bevy::math::Vec2;
        let scale = self.ghost[2];
        if size.min_element() < 128 || self.tint[3] <= 0. || !scale.is_finite() || scale <= 0. {
            return None;
        }
        let size = size.as_vec2();
        let radius = (14. + self.sensor[2]) * (size.min_element() / 512.);
        if !radius.is_finite() || radius < 2. {
            return None;
        }
        // src is accepted on [-radius, size+radius); floor(src/radius-.5)
        // can start at -2. Two border cells per side cover rounding at the far edge.
        let grid = (size / radius).ceil() + 4.;
        if grid.max_element() > 256. {
            return None;
        }
        let center = Vec2::new(self.ghost[0], self.ghost[1]) * size;
        let first = (center + (center - size - radius) * scale).clamp(Vec2::ZERO, size);
        let last = (center + (center + radius) * scale).clamp(Vec2::ZERO, size);
        // Amortize the extra small pass only when many pixels share its cells.
        ((last - first).element_product() >= 32. * grid.element_product()).then(|| grid.as_uvec2())
    }
}

pub fn captures_rgb(config: &crate::app::BevyZeroverseConfig) -> bool {
    if config.render_modes.is_empty() {
        config.render_mode == super::RenderMode::Color
    } else {
        config.render_modes.contains(&super::RenderMode::Color)
    }
}

pub(crate) fn metadata(
    scene: &crate::scene::procedural_indoor::layout::IndoorManifest,
    views: &[crate::sample::View],
    camera_count: usize,
    unbounded: bool,
) -> Option<serde_json::Value> {
    let policy = scene.appearance.as_ref()?.sensor;
    if policy.probability == 0. || camera_count == 0 {
        return None;
    }
    let cameras: Vec<_> = (0..camera_count)
        .map(|i| {
            scene
                .cameras
                .get(i)
                .and_then(|c| policy.profile_for_camera(scene.seed, i, c))
        })
        .collect();
    let noise_seeds: Vec<_> = views
        .chunks(camera_count)
        .map(|step| {
            step.iter()
                .zip(&cameras)
                .map(|(v, c)| c.map(|c| c.noise_seed(v.time)))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut result = serde_json::json!({"schema_version": 1, "stage":if unbounded { "unbounded_linear_rgb" } else { "tonemapped_linear_rgb_before_srgb" },
        "policy": policy, "cameras": cameras, "noise_seeds_by_step": noise_seeds});
    if policy.depth_of_field.probability > 0. {
        result["resolved_depth_of_field_by_camera"] = serde_json::json!(cameras
            .iter()
            .enumerate()
            .map(|(i, profile)| {
                let focus = (*profile)?.depth_of_field?;
                Some(focus.resolve(views.get(i)?.calibration.as_ref()?))
            })
            .collect::<Vec<_>>());
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flare_grid_covers_admitted_border_cells_and_skips_unprofitable_views() {
        use bevy::math::UVec2;
        let profile = SensorArtifactSettings {
            probability: 1.,
            ..Default::default()
        }
        .profile(42, 0)
        .unwrap();
        let mut params = profile.uniform(2, [0.46, 0.54], 0.);
        params.ghost[2] = 1.;
        for size in [
            UVec2::splat(512),
            UVec2::new(577, 391),
            UVec2::new(379, 803),
        ] {
            let grid = params.flare_grid(size).unwrap();
            let r = (14. + params.sensor[2]) * (size.min_element() as f32 / 512.);
            for (extent, cells) in [(size.x, grid.x), (size.y, grid.y)] {
                for source in [-r, 0., extent as f32, (extent as f32 + r).next_down()] {
                    let slot = (source / r - 0.5).floor() as i32 + 2;
                    assert!((0..cells as i32).contains(&slot));
                }
            }
        }
        assert!(params.flare_grid(UVec2::new(64, 64)).is_none());
        assert!(params.flare_grid(UVec2::new(16_384, 128)).is_none());
        params.ghost[0] = 5.;
        assert!(params.flare_grid(UVec2::splat(512)).is_none());
        params.ghost[0] = 0.5;
        params.tint[3] = 0.;
        assert!(params.flare_grid(UVec2::splat(512)).is_none());
    }
    #[test]
    fn independent_replayable_cameras_and_factors() {
        let mut s = SensorArtifactSettings {
            probability: 0.65,
            ..Default::default()
        };
        let mut pairs = [0usize; 4];
        for seed in 0..1024 {
            let a = s.profile(seed, 0);
            let b = s.profile(seed, 1);
            pairs[2 * usize::from(a.is_some()) + usize::from(b.is_some())] += 1;
            if let (Some(a), Some(b)) = (a, b) {
                assert_ne!(a.noise_key, b.noise_key);
                assert_eq!(Some(a), s.profile(seed, 0));
                let resampled = SensorArtifactSettings {
                    seed_offset: 17,
                    probability: 1.,
                    ..s
                }
                .profile(seed, 0)
                .unwrap();
                assert_ne!(resampled.noise_key, a.noise_key);
                assert_ne!(a.noise_seed(0.), a.noise_seed(0.5));
                assert_eq!(a.noise_seed(0.), a.noise_seed(-0.));
                let isolated = SensorArtifactSettings { blur: 0., ..s }
                    .profile(seed, 0)
                    .unwrap();
                assert_eq!(
                    CameraSensorProfile {
                        blur_axes_px512: [0.; 2],
                        ..a
                    },
                    isolated
                );
            }
        }
        assert!(pairs.into_iter().all(|n| n > 70));
        assert!(SensorArtifactSettings::default().profile(7, 0).is_none());
        s.probability = 1.;
        assert!(SensorArtifactSettings {
            blur: 0.,
            smudge: 0.,
            flare: 0.,
            noise: 0.,
            depth_of_field: DepthOfFieldSettings {
                probability: 0.,
                ..Default::default()
            },
            ..s
        }
        .profile(7, 0)
        .is_none());
        assert!(SensorArtifactSettings {
            noise: f32::NAN,
            ..s
        }
        .validate()
        .is_err());
    }
}
