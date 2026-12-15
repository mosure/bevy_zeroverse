//! Camera-group diagnostics share the sampler's time convention and geometry.
use super::super::{
    cameras::{diversity::PATH_SAMPLES, horizon_roll_radians},
    layout::IndoorManifest,
    metrics_sort::NumericCollector,
};
use bevy::prelude::*;
use std::io::{self, Write};

/// Report the admitted lens, not the perspective proposal used to search a pose.
pub(super) fn optics(
    camera: &super::super::layout::IndoorCamera,
    width: u32,
    height: u32,
) -> io::Result<[f32; 6]> {
    let offset = camera.principal_point_offset.unwrap_or_default();
    let Some(sensor) = camera.fisheye else {
        let fy = height as f32 / (2. * (camera.fov_degrees.to_radians() * 0.5).tan());
        let cx = width as f32 * (0.5 + offset.x);
        let cy = height as f32 * (0.5 + offset.y);
        return Ok([
            fy,
            fy,
            cx,
            cy,
            ((cx / fy).atan() + ((width as f32 - cx) / fy).atan()).to_degrees(),
            ((cy / fy).atan() + ((height as f32 - cy) / fy).atan()).to_degrees(),
        ]);
    };
    let c = sensor
        .calibration([width, height], offset.to_array())
        .map_err(io::Error::other)?;
    let [fx, fy, cx, cy] = [c.k[0][0], c.k[1][1], c.k[0][2], c.k[1][2]];
    let radius = sensor.lens.radius(sensor.lens.max_angle as f64) as f32 * (1. - 1e-6);
    let polar = |pixel| -> io::Result<f32> {
        let r = c
            .ray(pixel)
            .ok_or_else(|| io::Error::other("invalid angular section for camera metrics"))?;
        Ok(r[0].hypot(r[1]).atan2(-r[2]))
    };
    let hfov = polar([(cx - fx * radius).max(0.), cy])?
        + polar([(cx + fx * radius).min(width as f32), cy])?;
    let vfov = polar([cx, (cy - fy * radius).max(0.)])?
        + polar([cx, (cy + fy * radius).min(height as f32)])?;
    Ok([fx, fy, cx, cy, hfov.to_degrees(), vfov.to_degrees()])
}

pub(super) fn record(
    scene: &IndoorManifest,
    numeric: &mut NumericCollector,
    paths: &mut impl Write,
    groups: &mut impl Write,
) -> io::Result<()> {
    let d = &scene.camera_diagnostics;
    for (name, n) in [
        ("reference_proposals", d.reference_proposals),
        ("long_reference_requests", d.long_reference_requests),
        ("short_reference_recoveries", d.short_reference_recoveries),
        ("group_restarts", d.group_restarts),
        ("peer_proposals", d.peer_proposals),
        ("endpoint_adjustments", d.endpoint_adjustments),
    ] {
        numeric.push(&format!("camera_search_{name}"), n as f64)?;
    }
    for (name, n) in ["clearance", "view", "endpoint", "curve", "coverage"]
        .into_iter()
        .zip(d.reference_rejections)
    {
        numeric.push(&format!("camera_reference_rejected_{name}"), n as f64)?;
    }
    for (name, n) in ["clearance", "rig", "length", "curve", "coverage", "overlap"]
        .into_iter()
        .zip(d.peer_rejections)
    {
        numeric.push(&format!("camera_peer_rejected_{name}"), n as f64)?;
    }
    if let Some(group) = scene.camera_group_geometry() {
        writeln!(
            groups,
            "{},{},{},{},{},{}",
            scene.seed,
            group.min_pairwise_baseline_m,
            group.min_reference_baseline_m,
            group.max_reference_baseline_m,
            group
                .min_horizontal_spread
                .map(|v| v.to_string())
                .unwrap_or_default(),
            group
                .min_relative_motion
                .map(|v| v.to_string())
                .unwrap_or_default()
        )?;
        for (name, value) in [
            (
                "camera_group_min_reference_baseline_m",
                Some(group.min_reference_baseline_m),
            ),
            (
                "camera_group_min_pairwise_baseline_m",
                Some(group.min_pairwise_baseline_m),
            ),
            (
                "camera_group_max_reference_baseline_m",
                Some(group.max_reference_baseline_m),
            ),
            (
                "camera_group_min_horizontal_spread",
                group.min_horizontal_spread,
            ),
            (
                "camera_group_min_relative_motion",
                group.min_relative_motion,
            ),
        ] {
            if let Some(value) = value {
                numeric.push(name, value as f64)?;
            }
        }
    }
    let mut start_axes = Vec::with_capacity(scene.cameras.len());
    for (i, camera) in scene.cameras.iter().enumerate() {
        numeric.push("camera_fisheye", f64::from(camera.fisheye.is_some()))?;
        if let Some(lens) = camera.fisheye {
            numeric.push(
                "camera_angular_diameter_degrees",
                (2. * lens.lens.max_angle.to_degrees()) as f64,
            )?;
            numeric.push("camera_fisheye_anisotropy", lens.anisotropy as f64)?;
            numeric.push(
                "camera_fisheye_circular",
                f64::from(lens.fit == crate::camera::lens::FisheyeFit::Circular),
            )?;
            for (i, k) in lens.lens.coefficients.iter().enumerate() {
                numeric.push(&format!("camera_fisheye_k{}", i + 1), *k as f64)?;
            }
        }
        let mut path = camera.runtime_trajectory();
        let mut near_horizontal = 0usize;
        for step in 0..PATH_SAMPLES {
            let time = step as f32 / (PATH_SAMPLES - 1) as f32;
            let pose = path.sample(time);
            let p = pose.translation;
            let axis = pose.rotation * Vec3::NEG_Z;
            if step == 0 {
                start_axes.push(axis);
            }
            let pitch = axis.y.clamp(-1., 1.).asin().to_degrees();
            let roll = horizon_roll_radians(pose.rotation);
            if let Some(angle) = roll {
                if step == 0 {
                    numeric.push("camera_roll_start_radians", angle as f64)?;
                } else if step + 1 == PATH_SAMPLES {
                    numeric.push("camera_roll_end_radians", angle as f64)?;
                }
                if !camera.is_ceiling_mounted() {
                    numeric.push("room_camera_path_roll_degrees", angle.to_degrees() as f64)?;
                }
            }
            near_horizontal += usize::from(pitch.abs() <= 5.);
            numeric.push("camera_path_pitch_degrees", pitch as f64)?;
            numeric.push(
                "camera_path_eye_height_m",
                (p.y - scene.floor_height(p.xz())) as f64,
            )?;
            writeln!(
                paths,
                "{},{},{},{},{},{},{}",
                scene.seed,
                i,
                time,
                p.x,
                p.y,
                p.z,
                roll.map(|r| r.to_degrees().to_string()).unwrap_or_default()
            )?;
        }
        numeric.push(
            "camera_near_horizontal_path_fraction",
            near_horizontal as f64 / PATH_SAMPLES as f64,
        )?;
    }
    let reference_target = scene
        .cameras
        .first()
        .filter(|c| {
            !c.is_ceiling_mounted() && c.motion.as_ref().is_none_or(|m| m.orientations.is_none())
        })
        .map(|c| c.target);
    for (i, a) in scene.cameras.iter().enumerate() {
        if let Some(toward_landmark) = reference_target
            .filter(|_| i > 0 && !a.is_ceiling_mounted())
            .and_then(|target| (target - a.start).try_normalize())
        {
            numeric.push(
                "room_peer_reference_target_angle_degrees",
                start_axes[i].angle_between(toward_landmark).to_degrees() as f64,
            )?;
        }
        for (j, b) in scene.cameras.iter().enumerate().skip(i + 1) {
            numeric.push(
                "camera_pair_start_axis_angle_degrees",
                start_axes[i].angle_between(start_axes[j]).to_degrees() as f64,
            )?;
            let da = a.end - a.start;
            let db = b.end - b.start;
            // A fixed camera or a path returning to its origin has no net heading.
            if da.length_squared().min(db.length_squared()) > 0.01_f32.powi(2) {
                numeric.push(
                    "camera_pair_net_travel_angle_degrees",
                    da.angle_between(db).to_degrees() as f64,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn fisheye_metrics_use_actual_focal_axes_and_angles_beyond_180_degrees() {
        use crate::calibration::{Fisheye, FisheyeFit, FisheyeSensor};
        let sensor = FisheyeSensor {
            lens: Fisheye {
                coefficients: [0.; 4],
                max_angle: 100_f32.to_radians(),
            },
            fit: FisheyeFit::Elliptical,
            anisotropy: 1.1,
        };
        let camera = super::super::super::layout::IndoorCamera {
            output_extent: None,
            roll_radians: 0.,
            ceiling_mount: None,
            fisheye: Some(sensor),
            principal_point_offset: None,
            start: Vec3::ZERO,
            end: Vec3::ZERO,
            target: Vec3::NEG_Z,
            fov_degrees: 60.,
            motion: None,
        };
        let [fx, fy, _, _, horizontal, vertical] = super::optics(&camera, 640, 400).unwrap();
        let c = sensor.calibration([640, 400], [0.; 2]).unwrap();
        assert_eq!([fx, fy], [c.k[0][0], c.k[1][1]]);
        assert!((horizontal - 200.).abs() < 0.001 && (vertical - 200.).abs() < 0.001);
    }

    use super::*;
    use crate::scene::procedural_indoor::{
        cameras::CameraMotion,
        layout::{IndoorCamera, IndoorLayout},
    };

    #[test]
    fn pair_metrics_use_actual_axes_and_exclude_stationary_headings() {
        let mut scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let moving = |x, dx, rotation| {
            let start = Vec3::new(x, 1.5, 0.);
            let end = start + Vec3::X * dx;
            IndoorCamera {
                output_extent: None,
                start,
                end,
                target: start + Vec3::NEG_Z,
                fov_degrees: 60.,
                fisheye: None,
                ceiling_mount: None,
                principal_point_offset: None,
                roll_radians: 0.,
                motion: Some(CameraMotion {
                    control: [start.lerp(end, 0.33), start.lerp(end, 0.67)],
                    roll: [0.; 2],
                    route: vec![],
                    target_end: end + Vec3::NEG_Z,
                    orientations: Some([rotation; 2]),
                }),
            }
        };
        scene.cameras = vec![
            moving(-1., 0.5, Quat::IDENTITY),
            moving(1., -0.5, Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)),
            moving(3., 0., Quat::IDENTITY),
        ];
        let directory = tempfile::tempdir().unwrap();
        let mut numeric = NumericCollector::new(directory.path()).unwrap();
        record(&scene, &mut numeric, &mut Vec::new(), &mut Vec::new()).unwrap();
        let values = numeric.finish().unwrap();
        let motion = &values["camera_pair_net_travel_angle_degrees"];
        assert_eq!(motion.count, 1);
        assert!((motion.mean - 180.).abs() < 0.001);
        let axis = &values["camera_pair_start_axis_angle_degrees"];
        assert_eq!(axis.count, 3);
        assert!((axis.mean - 60.).abs() < 0.001);
        assert!(!values.contains_key("room_peer_reference_target_angle_degrees"));
    }

    #[test]
    fn path_metrics_use_rendered_orientation_and_floor_relative_height() {
        let mut scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        scene.camera_settings.multiview = None;
        let position = Vec3::new(0., scene.floor_height(Vec2::ZERO) + 1.4, 0.);
        scene.cameras = vec![IndoorCamera {
            output_extent: None,
            roll_radians: -0.07,
            ceiling_mount: None,
            fisheye: None,
            principal_point_offset: None,
            start: position,
            end: position,
            // Deliberately different from explicit orientations, as in handheld captures.
            target: position + Vec3::new(0., -2., -2.),
            fov_degrees: 60.,
            motion: Some(CameraMotion {
                orientations: Some(
                    [Quat::from_rotation_x(2_f32.to_radians()) * Quat::from_rotation_z(-0.07); 2],
                ),
                control: [position; 2],
                target_end: position + Vec3::NEG_Z * 3.,
                roll: [0.; 2],
                route: Vec::new(),
            }),
        }];
        let directory = tempfile::tempdir().unwrap();
        let mut numeric = NumericCollector::new(directory.path()).unwrap();
        record(&scene, &mut numeric, &mut Vec::new(), &mut Vec::new()).unwrap();
        let values = numeric.finish().unwrap();
        assert!((values["camera_roll_start_radians"].mean + 0.07).abs() < 1e-5);
        assert!((values["camera_roll_end_radians"].mean + 0.07).abs() < 1e-5);
        assert_eq!(values["room_camera_path_roll_degrees"].count, PATH_SAMPLES);
        assert_eq!(values["camera_path_pitch_degrees"].count, PATH_SAMPLES);
        assert!((values["camera_path_pitch_degrees"].mean - 2.).abs() < 1e-4);
        assert!((values["camera_path_eye_height_m"].mean - 1.4).abs() < 1e-5);
        assert_eq!(values["camera_near_horizontal_path_fraction"].mean, 1.);
    }
}
