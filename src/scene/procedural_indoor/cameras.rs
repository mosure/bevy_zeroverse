//! The manifest, runtime, camera heatmaps and collision validation share one path.
mod baseline;
pub mod ceiling;
pub(super) mod clearance;
pub mod coherence;
pub(crate) mod coverage;
pub mod diagnostics;
pub mod diversity;
pub mod handheld;
pub mod intrinsics;
pub mod mixture;
mod motion;
pub mod multiview;
mod navigation;
mod program;
pub mod rig;
mod roll;
pub use roll::{horizon_roll_radians, RollDistribution};
/// Maximum number of logical cameras supported by one procedural indoor room.
pub const MAX_INDOOR_CAMERAS: usize = 256;

/// First generator where furnishing a side room cannot relocate a peer camera.
const POLICY_FRAMING_VERSION: u32 = 434;

mod sampling;
#[cfg(test)]
mod stage41_tests;
pub mod viewpoint;
use super::layout::{IndoorCamera, IndoorManifest};
use crate::camera::{
    ExtrinsicsSampler, ExtrinsicsSamplerType, LookingAtSampler, TrajectorySampler,
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CameraSettings {
    /// Optional native sensor formats sampled before camera placement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formats: Option<bevy_zeroverse_capture::formats::CameraFormatPolicy>,
    /// Optional per-view mounting mixture. None retains room-only sampling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ceiling_mount: Option<ceiling::CeilingCameraSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lenses: Option<crate::camera::lens::LensSampling>,
    pub intrinsics: intrinsics::IntrinsicsSettings,
    /// Maximum seedable optical-center displacement, in image width/height units.
    #[serde(skip_serializing_if = "principal_point_centered")]
    pub principal_point_jitter: Vec2,
    /// Explicit capture timeline duration. None means seconds are unspecified.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f32>,
    /// Free orientation increments in a metric local camera frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handheld: Option<handheld::HandheldSettings>,
    /// Seeded reference-edge strata, selected before placement retries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap_mixture: Option<mixture::OverlapMixture>,
    /// Keep every capture in the recorded primary reconstruction room, including its full path.
    pub primary_room: bool,
    /// Spatial bounds for position normalization and O-voxels, independent of the camera path.
    #[serde(skip_serializing_if = "super::program::region::ReconstructionScope::is_primary")]
    pub reconstruction_scope: super::program::region::ReconstructionScope,
    /// Probability that each camera moves through time. Zero fixes every pose;
    /// intrinsics are fixed for every camera regardless of this setting.
    pub motion_fraction: f32,
    /// Signed room-camera bank around the optical axis, independent of mounting height and lens.
    pub roll: RollDistribution,
    pub path_length_min: f32,
    pub path_length_max: f32,
    pub long_path_fraction: f32,
    /// Optional shared-surface policy. Every view is paired with camera zero.
    pub multiview: Option<multiview::MultiViewSettings>,
}
fn principal_point_centered(v: &Vec2) -> bool {
    *v == Vec2::ZERO
}
impl Default for CameraSettings {
    fn default() -> Self {
        Self {
            formats: None,
            ceiling_mount: None,
            lenses: None,
            intrinsics: default(),
            principal_point_jitter: Vec2::ZERO,
            duration_seconds: None,
            handheld: None,
            overlap_mixture: None,
            primary_room: true,
            reconstruction_scope: default(),
            motion_fraction: 1.0,
            roll: RollDistribution::default(),
            path_length_min: 0.03,
            path_length_max: 8.0,
            long_path_fraction: 0.45,
            multiview: Some(Default::default()),
        }
    }
}
// Archives predating multiview store the other path settings but omit this
// field. Their existing independent cameras must not acquire a false guarantee.
pub(super) fn deserialize_archived_settings<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<CameraSettings, D::Error> {
    #[derive(Deserialize)]
    #[serde(default, deny_unknown_fields)]
    struct Archived {
        formats: Option<bevy_zeroverse_capture::formats::CameraFormatPolicy>,
        ceiling_mount: Option<ceiling::CeilingCameraSettings>,
        lenses: Option<crate::camera::lens::LensSampling>,
        intrinsics: intrinsics::IntrinsicsSettings,
        principal_point_jitter: Vec2,
        duration_seconds: Option<f32>,
        handheld: Option<handheld::HandheldSettings>,
        overlap_mixture: Option<mixture::OverlapMixture>,
        primary_room: bool,
        reconstruction_scope: super::program::region::ReconstructionScope,
        motion_fraction: f32,
        roll: RollDistribution,
        path_length_min: f32,
        path_length_max: f32,
        long_path_fraction: f32,
        #[serde(default)]
        #[serde(deserialize_with = "multiview::deserialize_archived_policy")]
        multiview: Option<multiview::MultiViewSettings>,
    }
    impl Default for Archived {
        fn default() -> Self {
            let independent = CameraSettings::independent();
            Self {
                formats: None,
                ceiling_mount: None,
                lenses: None,
                intrinsics: intrinsics::IntrinsicsSettings::legacy(),
                principal_point_jitter: Vec2::ZERO,
                duration_seconds: None,
                handheld: None,
                overlap_mixture: None,
                primary_room: independent.primary_room,
                reconstruction_scope: independent.reconstruction_scope,
                motion_fraction: independent.motion_fraction,
                roll: RollDistribution::level(),
                path_length_min: independent.path_length_min,
                path_length_max: independent.path_length_max,
                long_path_fraction: independent.long_path_fraction,
                multiview: None,
            }
        }
    }
    let archived = Archived::deserialize(deserializer)?;
    Ok(CameraSettings {
        formats: archived.formats,
        ceiling_mount: archived.ceiling_mount,
        lenses: archived.lenses,
        intrinsics: archived.intrinsics,
        principal_point_jitter: archived.principal_point_jitter,
        duration_seconds: archived.duration_seconds,
        handheld: archived.handheld,
        overlap_mixture: archived.overlap_mixture,
        primary_room: archived.primary_room,
        reconstruction_scope: archived.reconstruction_scope,
        motion_fraction: archived.motion_fraction,
        roll: archived.roll,
        path_length_min: archived.path_length_min,
        path_length_max: archived.path_length_max,
        long_path_fraction: archived.long_path_fraction,
        multiview: archived.multiview,
    })
}

impl CameraSettings {
    pub(super) fn slot_extent(
        &self,
        index: usize,
    ) -> Option<bevy_zeroverse_capture::formats::CameraExtent> {
        match &self.formats {
            Some(bevy_zeroverse_capture::formats::CameraFormatPolicy::PerCamera { extents }) => {
                extents.get(index).copied()
            }
            _ => None,
        }
    }
    pub(super) fn archived_independent() -> Self {
        Self {
            intrinsics: intrinsics::IntrinsicsSettings::legacy(),
            roll: RollDistribution::level(),
            ..Self::independent()
        }
    }
    /// Independent cameras using the current intrinsic distribution.
    pub fn independent() -> Self {
        Self {
            multiview: None,
            ..Default::default()
        }
    }
    pub fn parse(json: &str) -> Result<Self, String> {
        let settings: Self =
            serde_json::from_str(json).map_err(|e| format!("indoor_camera: {e}"))?;
        settings.validate()?;
        Ok(settings)
    }
    pub fn validate(&self) -> Result<(), String> {
        if let Some(formats) = &self.formats {
            formats.validate()?;
        }
        if let Some(mount) = &self.ceiling_mount {
            mount.validate()?;
        }
        self.intrinsics.validate()?;
        if let Some(lenses) = &self.lenses {
            lenses.validate()?;
        }
        if !(0.0..=1.0).contains(&self.motion_fraction) {
            return Err("indoor_camera.motion_fraction must be in [0,1]".into());
        }
        self.roll.validate()?;
        if !self.principal_point_jitter.is_finite()
            || self.principal_point_jitter.cmplt(Vec2::ZERO).any()
            || self.principal_point_jitter.cmpgt(Vec2::splat(0.2)).any()
        {
            return Err("principal_point_jitter must be finite and in [0,0.2] per axis".into());
        }
        if self
            .duration_seconds
            .is_some_and(|seconds| !seconds.is_finite() || !(0.001..=3600.0).contains(&seconds))
        {
            return Err("indoor_camera.duration_seconds must be in [0.001,3600]".into());
        }
        if let Some(handheld) = &self.handheld {
            handheld.validate()?;
        }
        if let Some(mixture) = &self.overlap_mixture {
            mixture.validate()?;
            if self.multiview.is_none() {
                return Err("overlap_mixture requires multiview spacing constraints".into());
            }
            if self
                .multiview
                .as_ref()
                .is_some_and(|p| p.graph == multiview::OverlapGraph::Connected)
            {
                return Err("overlap_mixture uses explicit reference edges and cannot be combined with a connected graph".into());
            }
        }
        if !self.path_length_min.is_finite()
            || !self.path_length_max.is_finite()
            || self.path_length_min < 0.0
            || self.path_length_max < self.path_length_min
            || self.path_length_max > 100.0
            || !(0.0..=1.0).contains(&self.long_path_fraction)
        {
            return Err("indoor_camera requires 0 <= path_length_min <= path_length_max <= 100 metres and long_path_fraction in [0,1]".into());
        }
        if let Some(policy) = &self.multiview {
            policy.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraMotion {
    /// Absolute endpoint orientations for free camera motion; None uses look targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientations: Option<[Quat; 2]>,
    pub control: [Vec3; 2],
    pub target_end: Vec3,
    /// Additional local +Z bank in radians at the two look-at knots.
    pub roll: [f32; 2],
    /// Collision-checked, arc-length-parametrized route including both endpoints.
    /// Empty retains the local cubic trajectory used by older manifests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub route: Vec<Vec3>,
}
impl IndoorCamera {
    /// Move the camera path while retaining the proposed world-space look targets.
    fn offset_path(&mut self, delta: Vec3) {
        self.start += delta;
        self.end += delta;
        if let Some(motion) = &mut self.motion {
            for p in motion.control.iter_mut().chain(&mut motion.route) {
                *p += delta;
            }
        }
    }

    fn aim_at(&mut self, point: Vec3) {
        let delta = point - self.target;
        self.target = point;
        if let Some(motion) = &mut self.motion {
            motion.target_end += delta;
        }
    }

    pub fn aspect(&self, fallback: f32) -> f32 {
        self.output_extent.map_or(fallback, |e| e.aspect())
    }
    pub(crate) fn sensor_size(&self, fallback: f32) -> [u32; 2] {
        self.output_extent
            .map_or_else(|| [(1000. * fallback).round() as u32, 1000], |e| e.size())
    }
    pub fn runtime_trajectory(&self) -> TrajectorySampler {
        if let Some(mount) = &self.ceiling_mount {
            if let Some(m) = &self.motion {
                return TrajectorySampler::CubicBezier {
                    positions: [self.start, m.control[0], m.control[1], self.end],
                    rotations: [mount.rotation; 2],
                };
            }
            let pose = Transform::from_translation(self.start).with_rotation(mount.rotation);
            return TrajectorySampler::Static {
                start: ExtrinsicsSampler {
                    position: ExtrinsicsSamplerType::Transform(pose),
                    // Static sampling uses the authoritative mounted orientation,
                    // including roll; a Y-up look-at is singular at straight down.
                    cache: Some(pose),
                    ..default()
                },
            };
        }
        if let Some(m) = &self.motion {
            let orientation = |position, target, roll| {
                Transform::from_translation(position)
                    .looking_at(target, Vec3::Y)
                    .rotation
                    * Quat::from_rotation_z(self.roll_radians + roll)
            };
            if !m.route.is_empty() {
                return TrajectorySampler::WaypointPath {
                    positions: m.route.clone(),
                    rotations: m
                        .route
                        .iter()
                        .enumerate()
                        .map(|(i, p)| {
                            let t = i as f32 / (m.route.len() - 1).max(1) as f32;
                            orientation(
                                *p,
                                self.target.lerp(m.target_end, t),
                                m.roll[0] + t * (m.roll[1] - m.roll[0]),
                            )
                        })
                        .collect(),
                };
            }
            TrajectorySampler::CubicBezier {
                positions: [self.start, m.control[0], m.control[1], self.end],
                rotations: m.orientations.unwrap_or_else(|| {
                    [
                        orientation(self.start, self.target, m.roll[0]),
                        orientation(self.end, m.target_end, m.roll[1]),
                    ]
                }),
            }
        } else {
            let pose = |p| {
                let mut tf = Transform::from_translation(p).looking_at(self.target, Vec3::Y);
                tf.rotate_local_z(self.roll_radians);
                tf
            };
            let sampler = |transform| ExtrinsicsSampler {
                position: ExtrinsicsSamplerType::Transform(transform),
                looking_at: LookingAtSampler::Exact(self.target),
                cache: Some(transform),
            };
            if self.start == self.end {
                TrajectorySampler::Static {
                    start: sampler(pose(self.start)),
                }
            } else if self.roll_radians == 0. {
                // Preserve the horizon-locked interpolation of archived linear trajectories.
                TrajectorySampler::Linear {
                    start: sampler(pose(self.start)),
                    end: sampler(pose(self.end)),
                }
            } else {
                // Linear position with explicit orientations; legacy Linear levels its output.
                TrajectorySampler::WaypointPath {
                    positions: vec![self.start, self.end],
                    rotations: [self.start, self.end].map(|p| pose(p).rotation).to_vec(),
                }
            }
        }
    }
    pub fn transform_at(&self, progress: f32) -> Transform {
        self.runtime_trajectory().sample(progress)
    }
    pub fn path_length(&self) -> f32 {
        if self.motion.is_none() && self.start == self.end {
            return 0.;
        }
        if let Some(m) = &self.motion {
            if !m.route.is_empty() {
                return m.route.windows(2).map(|p| p[0].distance(p[1])).sum();
            }
        }
        diversity::Track::new(self)
            .0
            .windows(2)
            .map(|p| p[0].distance(p[1]))
            .sum()
    }
}
impl IndoorManifest {
    /// Sample a complete camera set for the actual capture aspect ratio. No GPU
    /// work or learned models are needed. Failure leaves the old set intact.
    pub fn resample_cameras(
        &mut self,
        count: usize,
        settings: CameraSettings,
        aspect_ratio: f32,
    ) -> Result<(), String> {
        self.resample_cameras_typed(count, settings, aspect_ratio)
            .map_err(|error| error.to_string())
    }

    pub(crate) fn resample_cameras_typed(
        &mut self,
        count: usize,
        settings: CameraSettings,
        aspect_ratio: f32,
    ) -> Result<(), crate::sample::failure::CaptureError> {
        settings.validate()?;
        if count > MAX_INDOOR_CAMERAS || !aspect_ratio.is_finite() || aspect_ratio <= 0.0 {
            return Err(
                "camera sampling requires at most 256 cameras and a positive finite aspect ratio"
                    .into(),
            );
        }
        let mut settings = settings;
        let formats = settings.formats.take();
        if let Some(policy) = &formats {
            settings.formats = Some(
                bevy_zeroverse_capture::formats::CameraFormatPolicy::PerCamera {
                    extents: policy.resolve(self.seed, count)?,
                },
            );
        }
        let old_settings = std::mem::replace(&mut self.camera_settings, settings);
        let old_aspect = std::mem::replace(&mut self.camera_aspect_ratio, aspect_ratio);
        let old_cameras = std::mem::take(&mut self.cameras);
        let old_diagnostics = std::mem::take(&mut self.camera_diagnostics);
        if let Err(error) = self.sample_cameras(count) {
            self.camera_settings = old_settings;
            self.camera_aspect_ratio = old_aspect;
            self.cameras = old_cameras;
            self.camera_diagnostics = old_diagnostics;
            return Err(crate::sample::failure::CaptureError::rejected(
                self.seed,
                crate::sample::failure::SceneRejectionKind::CameraPlacement,
                error,
            ));
        }
        self.camera_settings.formats = formats;
        Ok(())
    }

    pub fn in_primary_room(&self, p: Vec3, clearance: f32) -> bool {
        self.primary_region().contains_projection(p.xz(), clearance)
    }
    pub(crate) fn validate_fitted_camera_clearance(&self) -> Result<(), String> {
        let moving: Vec<_> = self.motion_reservations().collect();
        if moving.is_empty() {
            return Ok(());
        }
        if let Some(index) = self
            .cameras
            .iter()
            .position(|camera| !clearance::clears_fitted_motion(self, camera, &moving))
        {
            return Err(format!(
                "seed {}: camera {index} cannot clear the fitted room and its moving occupants",
                self.seed
            ));
        }
        Ok(())
    }

    pub fn camera_curve_clear(&self, camera: &IndoorCamera) -> bool {
        clearance::Clearance::default().curve_clear(self, camera)
    }
}

/// Camera-free regression room from the 0.75.0 generator. Its furnishing and
/// the fixed eight-camera policy form the previously admitted training fixture.
#[cfg(test)]
fn training_studio_fixture() -> IndoorManifest {
    let archive = include_bytes!("../../../tests/fixtures/studio_65573956_g293.json.zst");
    let reader = ruzstd::decoding::StreamingDecoder::new(&archive[..]).unwrap();
    let scene: IndoorManifest = serde_json::from_reader(reader).unwrap();
    assert_eq!((scene.seed, scene.generator_version), (65_573_956, 293));
    scene
}

#[cfg(test)]
mod tests {
    use super::super::layout::{IndoorLayout, ObjectKind};
    use super::*;

    #[test]
    fn primary_room_paths_and_long_routes_respect_furniture() {
        let mut routed = 0;
        for seed in 0..48 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 2, 0.25)
                    .unwrap();
            for c in &scene.cameras {
                assert!(scene.camera_curve_clear(c));
                for step in 0..=64 {
                    assert!(
                        scene.in_primary_room(c.transform_at(step as f32 / 64.0).translation, 0.0)
                    );
                }
                if c.path_length() > 2.0 {
                    routed += 1;
                }
            }
        }
        assert!(
            routed >= 8,
            "long trajectories collapsed into static viewpoints: {routed}"
        );
        let mut scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Conference, 0.5, 0, 0.0).unwrap();
        let mut obstacle = scene
            .objects
            .iter()
            .find(|o| matches!(o.kind, ObjectKind::Table | ObjectKind::Desk))
            .unwrap()
            .clone();
        scene.room_size = Vec3::new(10.0, 3.5, 10.0);
        // The obstacle oracle uses a ten-metre square. The generated boardroom
        // can be narrower than the distance between the two test endpoints.
        scene.envelope = None;
        scene.program = None;
        scene.entry_door = None;
        scene.ceiling_installation = None;
        scene.floor_plan = super::super::floorplan::FloorPlan::OpenHall;
        obstacle.position = Vec3::ZERO;
        obstacle.yaw = 0.0;
        obstacle.size = Vec3::new(2.0, 2.0, 3.0);
        scene.objects = vec![obstacle];
        let a = Vec3::new(-3.0, 1.5, 0.0);
        let b = Vec3::new(3.0, 1.5, 0.0);
        assert!(scene.camera_path_clear(a, a) && scene.camera_path_clear(b, b));
        assert!(!scene.camera_path_clear(a, b));
        let route = super::navigation::route(&scene, &Default::default(), a, b)
            .expect("route around central obstacle");
        assert!(route.len() > 2);
        assert!(route
            .windows(2)
            .all(|p| scene.camera_path_clear(p[0], p[1])));
    }

    #[test]
    fn zero_length_capture_paths_freeze_orientation_as_well_as_position() {
        for seed in 0..8 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.35, 0, 0.5)
                    .unwrap();
            scene.camera_settings = CameraSettings {
                path_length_min: 0.0,
                path_length_max: 0.0,
                ..default()
            };
            scene.sample_cameras(2).unwrap();
            for camera in &scene.cameras {
                assert_eq!(camera.path_length(), 0.0);
                assert_eq!(camera.transform_at(0.0), camera.transform_at(0.5));
                assert_eq!(camera.transform_at(0.0), camera.transform_at(1.0));
            }
        }
    }

    #[test]
    fn camera_policy_rejects_bad_ranges_and_round_trips_routes() {
        for json in [
            r#"{"path_length_min":-1}"#,
            r#"{"path_length_min":9,"path_length_max":2}"#,
            r#"{"long_path_fraction":1.1}"#,
        ] {
            assert!(CameraSettings::parse(json).is_err());
        }
        let scene =
            IndoorManifest::generate_with_humans(3, IndoorLayout::Mixed, 0.6, 2, 0.0).unwrap();
        let restored: IndoorManifest =
            serde_json::from_str(&serde_json::to_string(&scene).unwrap()).unwrap();
        for (a, b) in scene.cameras.iter().zip(restored.cameras) {
            for step in 0..=20 {
                assert_eq!(
                    a.transform_at(step as f32 / 20.0),
                    b.transform_at(step as f32 / 20.0)
                );
            }
        }
    }
}

#[cfg(test)]
mod native_format_tests {
    use super::*;
    use bevy_zeroverse_capture::formats::{CameraExtent, CameraFormatPolicy};
    #[test]
    fn mounted_and_room_cameras_share_the_seeded_format_policy() {
        use crate::scene::procedural_indoor::{layout::IndoorLayout, validation::validate_layout};
        let settings=CameraSettings::parse(r#"{"ceiling_mount":{"probability":0.5},"formats":{"mode":"weighted","choices":[{"width":129,"height":97,"weight":1},{"width":97,"height":129,"weight":1},{"width":128,"height":128,"weight":1}]}}"#).unwrap();
        let mut roles = [0u32; 2];
        let mut sizes = std::collections::HashSet::new();
        for seed in 0..4 {
            let mut scene = IndoorManifest::generate(seed, IndoorLayout::Mixed, 0.65, 0).unwrap();
            scene.resample_cameras(4, settings.clone(), 1.).unwrap();
            validate_layout(&scene).unwrap();
            let bank = settings.formats.as_ref().unwrap().resolve(seed, 4).unwrap();
            for (slot, (camera, extent)) in scene.cameras.iter().zip(bank).enumerate() {
                let mounted = settings.ceiling_mounted(seed, slot);
                assert_eq!(camera.is_ceiling_mounted(), mounted);
                assert_eq!(camera.output_extent, Some(extent));
                roles[usize::from(mounted)] += 1;
                sizes.insert(extent);
            }
        }
        assert!(roles.iter().all(|&n| n > 0));
        assert_eq!(sizes.len(), 3);
    }

    #[test]
    fn seeded_camera_formats_are_bound_before_admission_and_replay() {
        let fixture = training_studio_fixture();
        let bank = vec![
            CameraExtent {
                width: 512,
                height: 384,
            },
            CameraExtent {
                width: 384,
                height: 512,
            },
            CameraExtent {
                width: 256,
                height: 256,
            },
        ];
        let mut settings = CameraSettings::independent();
        settings.ceiling_mount = None;
        settings.formats = Some(CameraFormatPolicy::PerCamera {
            extents: bank.clone(),
        });
        let mut first = fixture.clone();
        first.resample_cameras(3, settings.clone(), 1.).unwrap();
        let mut replay = fixture.clone();
        replay.resample_cameras(3, settings, 1.).unwrap();
        assert_eq!(
            serde_json::to_value(&first.cameras).unwrap(),
            serde_json::to_value(&replay.cameras).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&first.camera_diagnostics).unwrap(),
            serde_json::to_value(&replay.camera_diagnostics).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&first.objects).unwrap(),
            serde_json::to_value(&fixture.objects).unwrap()
        );
        for (c, e) in first.cameras.iter().zip(&bank) {
            assert_eq!(c.output_extent, Some(*e));
            assert_eq!(c.aspect(1.), e.aspect());
            assert!(first.camera_curve_clear(c));
        }
        let omitted = CameraSettings::parse("{}").unwrap();
        assert!(omitted.formats.is_none());
        assert!(serde_json::to_value(omitted)
            .unwrap()
            .get("formats")
            .is_none());
    }
}
