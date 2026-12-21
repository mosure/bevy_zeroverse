//! One continuous camera-spacing control expands into explicit, archived settings.
//! Custom advanced settings never get overwritten by a hidden preset on regeneration.
use super::{multiview::MultiViewSettings, CameraSettings};
use serde::{Deserialize, Deserializer};

impl MultiViewSettings {
    /// 0 is a close camera rig; 1 permits room-spanning baselines with lower overlap.
    /// Distances are metres. This controls proposals, not measured pixel visibility.
    pub fn from_baseline(baseline: f32) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&baseline) {
            return Err("camera baseline must be finite and in [0,1]".into());
        }
        Ok(Self {
            mixed_rig: true,
            graph: Default::default(),
            min_overlap: 0.65 - 0.50 * baseline.powf(0.7),
            min_baseline: 0.04 + 0.46 * baseline,
            min_reference_baseline: 0.06 + 2.30 * baseline,
            max_baseline: 0.35 + 9.65 * baseline,
            min_spread: 0.20 + 0.10 * baseline,
            trajectory_variation: baseline,
            target_variation: baseline,
        })
    }

    /// Return the slider value only when all advanced controls match its program.
    /// Editing any advanced value leaves the configuration in explicit custom mode.
    pub fn baseline(&self) -> Option<f32> {
        if self.graph != super::multiview::OverlapGraph::Reference {
            return None;
        }
        let value = ((self.min_reference_baseline - 0.06) / 2.30).clamp(0.0, 1.0);
        let expected = Self::from_baseline(value).ok()?;
        [
            self.min_overlap - expected.min_overlap,
            self.min_baseline - expected.min_baseline,
            self.min_reference_baseline - expected.min_reference_baseline,
            self.max_baseline - expected.max_baseline,
            self.min_spread - expected.min_spread,
            self.trajectory_variation - expected.trajectory_variation,
            self.target_variation - expected.target_variation,
        ]
        .iter()
        .all(|d| d.abs() < 1e-5)
        .then_some(value)
    }

    /// Explicit opt-in plus an unchanged baseline program. Numeric coincidence
    /// with a preset never changes the meaning of an archived/custom policy.
    pub fn mixed_rig_baseline(&self) -> Option<f32> {
        self.mixed_rig.then(|| self.baseline()).flatten()
    }
}

impl<'de> Deserialize<'de> for CameraSettings {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Expand the shorthand before parsing concrete settings. Serializing always
        // records the exact advanced values, so archives have no preset precedence.
        let mut value = serde_json::Value::deserialize(deserializer)?;
        if let Some(object) = value.as_object_mut() {
            if let Some(baseline) = object.remove("baseline") {
                if object.contains_key("multiview") {
                    return Err(serde::de::Error::custom(
                        "indoor_camera: use baseline or explicit multiview settings, not both",
                    ));
                }
                let baseline: f32 =
                    serde_json::from_value(baseline).map_err(serde::de::Error::custom)?;
                let policy =
                    MultiViewSettings::from_baseline(baseline).map_err(serde::de::Error::custom)?;
                object.insert("multiview".into(), serde_json::to_value(policy).unwrap());
            }
        }
        #[derive(Deserialize)]
        #[serde(default, deny_unknown_fields)]
        struct Concrete {
            formats: Option<bevy_zeroverse_capture::formats::CameraFormatPolicy>,
            ceiling_mount: Option<super::ceiling::CeilingCameraSettings>,
            lenses: Option<crate::camera::lens::LensSampling>,
            intrinsics: super::intrinsics::IntrinsicsSettings,
            principal_point_jitter: bevy::prelude::Vec2,
            duration_seconds: Option<f32>,
            handheld: Option<super::handheld::HandheldSettings>,
            overlap_mixture: Option<super::mixture::OverlapMixture>,
            primary_room: bool,
            reconstruction_scope: super::super::program::region::ReconstructionScope,
            motion_fraction: f32,
            roll: super::RollDistribution,
            path_length_min: f32,
            path_length_max: f32,
            long_path_fraction: f32,
            multiview: Option<MultiViewSettings>,
        }
        impl Default for Concrete {
            fn default() -> Self {
                let c = CameraSettings::default();
                Self {
                    formats: c.formats,
                    ceiling_mount: c.ceiling_mount,
                    lenses: c.lenses,
                    intrinsics: c.intrinsics,
                    principal_point_jitter: c.principal_point_jitter,
                    duration_seconds: c.duration_seconds,
                    handheld: c.handheld,
                    overlap_mixture: c.overlap_mixture,
                    primary_room: c.primary_room,
                    reconstruction_scope: c.reconstruction_scope,
                    motion_fraction: c.motion_fraction,
                    roll: c.roll,
                    path_length_min: c.path_length_min,
                    path_length_max: c.path_length_max,
                    long_path_fraction: c.long_path_fraction,
                    multiview: c.multiview,
                }
            }
        }
        let c: Concrete = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self {
            formats: c.formats,
            ceiling_mount: c.ceiling_mount,
            lenses: c.lenses,
            intrinsics: c.intrinsics,
            principal_point_jitter: c.principal_point_jitter,
            duration_seconds: c.duration_seconds,
            handheld: c.handheld,
            overlap_mixture: c.overlap_mixture,
            primary_room: c.primary_room,
            reconstruction_scope: c.reconstruction_scope,
            motion_fraction: c.motion_fraction,
            roll: c.roll,
            path_length_min: c.path_length_min,
            path_length_max: c.path_length_max,
            long_path_fraction: c.long_path_fraction,
            multiview: c.multiview,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, IndoorManifest},
        validation::validate_layout,
    };

    #[test]
    fn narrow_and_wide_programs_control_realized_paths_without_changing_rooms() {
        for seed in 24000..24008 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25)
                    .unwrap();
            let original = scene.clone();
            for baseline in [0.0, 1.0] {
                let policy = MultiViewSettings::from_baseline(baseline).unwrap();
                scene
                    .resample_cameras(
                        4,
                        CameraSettings {
                            multiview: Some(policy.clone()),
                            ..Default::default()
                        },
                        4.0 / 3.0,
                    )
                    .unwrap();
                validate_layout(&scene).unwrap();
                assert_eq!(scene.objects, original.objects);
                assert_eq!(scene.humans, original.humans);
                let geometry = scene.camera_group_geometry().unwrap();
                assert!(geometry.accepts(&policy));
                if baseline == 0.0 {
                    assert!(geometry.max_reference_baseline_m <= 0.35001);
                } else {
                    assert!(geometry.min_reference_baseline_m >= 2.35999);
                }
            }
        }
    }

    #[test]
    fn baseline_expands_roundtrips_and_does_not_overwrite_custom_controls() {
        for value in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let c = CameraSettings::parse(&format!(r#"{{"baseline":{value}}}"#)).unwrap();
            let p = c.multiview.as_ref().unwrap();
            assert!((p.baseline().unwrap() - value).abs() < 1e-5);
            p.validate().unwrap();
            let json = serde_json::to_string(&c).unwrap();
            assert_eq!(CameraSettings::parse(&json).unwrap(), c);
            let mut custom = p.clone();
            custom.min_overlap = 0.123;
            assert!(custom.baseline().is_none());
            let mut gaze = p.clone();
            gaze.target_variation = (value + 0.3) % 1.0;
            assert!(gaze.baseline().is_none());
        }
        for json in [
            r#"{"baseline":-0.1}"#,
            r#"{"baseline":1.1}"#,
            r#"{"baseline":null}"#,
            r#"{"baseline":0.5,"multiview":null}"#,
            r#"{"baseline":0.5,"multiview":{}}"#,
        ] {
            assert!(CameraSettings::parse(json).is_err(), "{json}");
        }
        assert!(MultiViewSettings::from_baseline(f32::NAN).is_err());
        assert!(MultiViewSettings::from_baseline(f32::INFINITY).is_err());
    }

    #[test]
    fn furnished_hallway_uses_the_requested_rig_and_replays_its_old_framing() {
        use bevy::prelude::*;
        // Freeze the furnished opening from before the partition stock changed.
        // The regression compares camera policies on exactly the same doorway.
        let mut room =
            IndoorManifest::furnished_fixture(520, 912304, IndoorLayout::Hallway, 0.65, 0.25)
                .unwrap();
        let present_version = bevy_zeroverse_capture::GENERATOR_VERSION;
        let objects = room.objects.clone();
        let humans = room.humans.clone();
        let topology = room.room_topology();
        let shared_opening = |s: &IndoorManifest| {
            topology.portals.iter().any(|door| {
                let w = &s.program.as_ref().unwrap().partitions[door.partition];
                let across = if w.axis == 0 { 0 } else { 2 };
                let along = 2 - across;
                s.cameras.iter().all(|camera| {
                    let pose = camera.transform_at(0.);
                    let ray = pose.rotation * Vec3::NEG_Z;
                    let t = (door.center[across] - pose.translation[across]) / ray[across];
                    let hit = pose.translation + t * ray;
                    t > 0.
                        && (hit[along] - door.center[along]).abs() < door.width_m * 0.5
                        && (0.0..door.headroom_m).contains(&hit.y)
                })
            })
        };
        let aspect = 224. / 176.;
        room.generator_version = 433;
        room.resample_cameras(4, CameraSettings::default(), aspect)
            .unwrap();
        assert!(shared_opening(&room));
        room.generator_version = present_version;
        for settings in [
            r#"{"baseline":0}"#,
            r#"{"baseline":0.5}"#,
            r#"{"baseline":1}"#,
            r#"{"multiview":{"min_overlap":0.25,"min_baseline":0.22,"min_reference_baseline":1.1,"max_baseline":6,"min_spread":0.15,"trajectory_variation":0.55,"target_variation":0}}"#,
            r#"{"multiview":{"graph":"connected","min_overlap":0.25,"min_baseline":0.22,"min_reference_baseline":1.1,"max_baseline":6,"min_spread":0.15,"trajectory_variation":0.55,"target_variation":0}}"#,
            r#"{"multiview":null}"#,
        ] {
            let settings = CameraSettings::parse(settings).unwrap();
            room.resample_cameras(4, settings.clone(), aspect).unwrap();
            assert_eq!(room.objects, objects);
            assert_eq!(room.humans, humans);
            assert!(room.cameras.iter().all(|c| room.camera_curve_clear(c)));
            assert!(room.accepts_camera_geometry() && room.accepts_camera_visibility());
            if let Some(policy) = settings.multiview.as_ref() {
                if policy.target_variation == 0.
                    && policy.graph == super::super::multiview::OverlapGraph::Reference
                {
                    assert!(room
                        .cameras
                        .iter()
                        .all(|c| c.target.distance(room.cameras[0].target) < 0.06));
                }
                if policy.baseline() == Some(0.) {
                    assert!(shared_opening(&room));
                }
                if policy.baseline().is_some_and(|b| b > 0.99) {
                    assert!(!shared_opening(&room));
                }
            } else {
                assert!(!shared_opening(&room));
            }
            let expected = room.cameras.clone();
            room.resample_cameras(4, settings, aspect).unwrap();
            assert_eq!(room.cameras, expected);
        }
    }

    #[test]
    fn current_hallway_preserves_visibility_and_requested_baseline_across_its_new_doors() {
        let mut room =
            IndoorManifest::generate_with_humans(912304, IndoorLayout::Hallway, 0.65, 0, 0.25)
                .unwrap();
        let initial = room.door_installations();
        assert!(initial.len() > 1);
        for baseline in [0., 0.5, 1.] {
            let policy = MultiViewSettings::from_baseline(baseline).unwrap();
            let settings = CameraSettings {
                multiview: Some(policy.clone()),
                ..Default::default()
            };
            room.resample_cameras(4, settings.clone(), 224. / 176.)
                .unwrap();
            validate_layout(&room).unwrap();
            assert_eq!(initial, room.door_installations());
            assert!(room.accepts_camera_geometry() && room.accepts_camera_visibility());
            assert!(room.camera_group_geometry().unwrap().accepts(&policy));
            assert!(room.cameras.iter().all(|c| room.camera_curve_clear(c)));
            let expected = room.cameras.clone();
            room.resample_cameras(4, settings, 224. / 176.).unwrap();
            assert_eq!(room.cameras, expected);
        }
    }

    #[test]
    fn baseline_does_not_change_single_camera_and_narrow_rigs_keep_close_gaze() {
        for seed in 0..8 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.25)
                    .unwrap();
            scene
                .resample_cameras(1, CameraSettings::parse(r#"{"baseline":0}"#).unwrap(), 1.6)
                .unwrap();
            let one = scene.cameras.clone();
            scene
                .resample_cameras(1, CameraSettings::parse(r#"{"baseline":1}"#).unwrap(), 1.6)
                .unwrap();
            assert_eq!(one, scene.cameras);
            scene
                .resample_cameras(4, CameraSettings::parse(r#"{"baseline":0}"#).unwrap(), 1.6)
                .unwrap();
            assert!(scene
                .cameras
                .iter()
                .skip(1)
                .all(|c| c.target.distance(scene.cameras[0].target) < 0.06));
            validate_layout(&scene).unwrap();
        }
    }

    #[test]
    fn compact_training_room_supports_eleven_wide_views_without_relaxing_bounds() {
        let mut scene =
            IndoorManifest::generate_with_humans(11, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
        let settings = CameraSettings::parse(r#"{"baseline":1}"#).unwrap();
        scene.resample_cameras(11, settings.clone(), 1.6).unwrap();
        assert_eq!(scene.cameras.len(), 11);
        validate_layout(&scene).unwrap();
        let policy = settings.multiview.as_ref().unwrap();
        assert!(scene.camera_group_geometry().unwrap().accepts(policy));
        assert!(scene
            .camera_overlap()
            .iter()
            .all(|edge| policy.accepts(&edge.samples)));
    }
}
