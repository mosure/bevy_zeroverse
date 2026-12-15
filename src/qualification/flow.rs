use anyhow::{ensure, Result};
use bevy::prelude::*;
use bevy_zeroverse::{
    render::semantic::SemanticLabel, sample::Sample,
    scene::procedural_indoor::humans::activity::SupportedAction,
};
use std::path::Path;

/// Independent camera-only reprojection separates actor deformation from camera
/// motion. Classes belonging to accepted object mechanisms are excluded from
/// the static controls, including carried items and attached door notes.
pub fn validate(
    sample: &Sample,
    width: u32,
    height: u32,
    directory: &Path,
) -> Result<serde_json::Value> {
    let mut reports = Vec::new();
    let mut dynamic_person_pixels = 0;
    let mut dynamic_room_pixels = 0;
    let mut moving_classes = Vec::new();
    if let Some(scene) = &sample.indoor {
        if let Some(motion) = &scene.fast_human_motion {
            moving_classes.extend(
                motion
                    .actors
                    .iter()
                    .filter_map(|a| a.pickup)
                    .filter_map(|p| scene.objects.get(p.object_id))
                    .filter_map(|o| SemanticLabel::from_label(o.kind.class_name())),
            );
        }
        for a in &scene.supported_activities {
            if matches!(
                a.action,
                SupportedAction::Pedal { .. } | SupportedAction::BeltWalk
            ) {
                moving_classes.extend(SemanticLabel::from_label(
                    scene.objects[a.support_id].kind.class_name(),
                ));
            }
        }
    }
    if let Some(report) = sample
        .indoor
        .as_ref()
        .and_then(|s| s.indoor_motion.as_ref())
    {
        use bevy_zeroverse::scene::procedural_indoor::motion::MotionKind;
        for m in report.mechanisms.iter().filter(|m| m.rejection.is_none()) {
            if !m.semantic_labels.is_empty() {
                moving_classes.extend(
                    m.semantic_labels
                        .iter()
                        .filter_map(|s| SemanticLabel::from_label(s)),
                );
                continue;
            }
            // Backward-compatible interpretation of older capture receipts.
            moving_classes.extend(match m.kind {
                MotionKind::WindowSash => vec![SemanticLabel::Window],
                MotionKind::TeachingBoard => vec![SemanticLabel::Whiteboard],
                MotionKind::Chair => vec![SemanticLabel::Chair],
                MotionKind::WasherSpin => {
                    vec![SemanticLabel::WashingMachine, SemanticLabel::Clothes]
                }
                MotionKind::Fan => vec![SemanticLabel::CeilingFan],
                MotionKind::Door => vec![SemanticLabel::Door, SemanticLabel::DoorHardware],
                MotionKind::Cabinet => vec![SemanticLabel::Cabinet, SemanticLabel::CabinetHardware],
                MotionKind::Covering => vec![SemanticLabel::Blinds, SemanticLabel::Curtain],
                MotionKind::Appliance | MotionKind::Prop | MotionKind::Cart => sample
                    .indoor
                    .as_ref()
                    .into_iter()
                    .flat_map(|s| {
                        m.object_id
                            .iter()
                            .chain(&m.carried_object_ids)
                            .filter_map(|&id| s.objects.get(id))
                            .filter_map(|o| SemanticLabel::from_label(o.kind.class_name()))
                    })
                    .collect(),
            });
        }
    }
    let moving_colors: Vec<_> = moving_classes
        .into_iter()
        .map(|c| c.color().to_linear().to_f32_array())
        .collect();
    let person = SemanticLabel::Person.color().to_linear().to_f32_array();
    let count = width as usize * height as usize;
    for (i, source) in sample.views.iter().enumerate() {
        ensure!(
            source.optical_flow.len() == count * 16 && source.motion_vectors.len() == count * 16,
            "flow dimensions"
        );
        let flow: &[[f32; 4]] = bytemuck::cast_slice(&source.optical_flow);
        let motion: &[[f32; 4]] = bytemuck::cast_slice(&source.motion_vectors);
        let depth: &[[f32; 4]] = bytemuck::cast_slice(&source.depth);
        let semantic: &[[f32; 4]] = bytemuck::cast_slice(&source.semantic);
        let next = sample.views.get(i + sample.view_dim as usize);
        let mut valid = 0;
        let mut visible = 0;
        let mut moving_people = 0;
        let mut moving_room = 0;
        let mut static_errors = Vec::new();
        let mut expected_static_valid = 0;
        let mut missing_static_valid = 0;
        let mut magnitude = 0.0_f32;
        let world_from_view = Mat4::from_cols_array_2d(&source.world_from_view);
        let source_calibration = source
            .calibration
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing source calibration"))?;
        let target_projection = next.map(|target| {
            (
                Mat4::from_cols_array_2d(&target.world_from_view).inverse(),
                target.calibration.as_ref(),
                target.near,
                target.far,
            )
        });
        let mut rgb = Vec::with_capacity(count * 3);
        for (pixel, (&p, &m)) in flow.iter().zip(motion).enumerate() {
            ensure!(
                p.iter().chain(m.iter()).all(|v| v.is_finite()),
                "nonfinite flow"
            );
            ensure!(
                [0.0, 1.0].contains(&p[2]) && [0.0, 1.0].contains(&p[3]) && p[3] <= p[2],
                "invalid flow masks"
            );
            ensure!(
                (p[0] / width as f32 - m[0]).abs() < 1e-7
                    && (p[1] / height as f32 - m[1]).abs() < 1e-7
                    && p[2..] == m[2..],
                "pixel/normalized flow disagreement"
            );
            if next.is_none() {
                ensure!(p == [0.0; 4], "terminal flow must be invalid");
            }
            let is_person = semantic[pixel][..3] == person[..3];
            let is_room_motion = moving_colors.iter().any(|c| c[..3] == semantic[pixel][..3]);
            let camera_only =
                target_projection.and_then(|(view, target_calibration, near, far)| {
                    let x = (pixel % width as usize) as f32 + 0.5;
                    let y = (pixel / width as usize) as f32 + 0.5;
                    let z = depth[pixel][0];
                    let point = world_from_view.transform_point3(Vec3::from_array(
                        source_calibration.unproject([x, y], z)?,
                    ));
                    let q = view.transform_point3(point);
                    if -q.z <= near + 1e-4 || -q.z >= far - 1e-4 {
                        return None;
                    }
                    let pixel = target_calibration?.project(q.to_array())?;
                    Some(Vec2::from_array(pixel) - Vec2::new(x, y))
                });
            if !is_person && !is_room_motion && camera_only.is_some() {
                expected_static_valid += 1;
                missing_static_valid += usize::from(p[2] == 0.0);
            }
            if p[2] == 0.0 {
                ensure!(p[..2] == [0.0; 2], "invalid vectors must be zero");
                rgb.extend_from_slice(&[0, 0, 0]);
                continue;
            }
            valid += 1;
            visible += usize::from(p[3] == 1.0);
            magnitude = magnitude.max(p[0].hypot(p[1]));
            if let Some(camera_only) = camera_only {
                let residual = camera_only.distance(Vec2::new(p[0], p[1]));
                if is_person {
                    moving_people += usize::from(residual > 0.05);
                } else {
                    if is_room_motion {
                        moving_room += usize::from(residual > 0.05);
                    } else {
                        static_errors.push(residual);
                    }
                }
            }
            let hue = p[1].atan2(p[0]).to_degrees().rem_euclid(360.0);
            let color = Color::hsv(
                hue,
                (p[0].hypot(p[1]) / 40.0).min(1.0),
                if p[3] > 0.0 { 1.0 } else { 0.45 },
            )
            .to_srgba();
            rgb.extend_from_slice(&[
                (color.red * 255.0) as u8,
                (color.green * 255.0) as u8,
                (color.blue * 255.0) as u8,
            ]);
        }
        static_errors.sort_by(f32::total_cmp);
        let p99 = static_errors
            .get(static_errors.len() * 99 / 100)
            .copied()
            .unwrap_or(0.0);
        ensure!(
            p99 < 0.03,
            "static control flow disagrees with camera reprojection: p99={p99}px"
        );
        ensure!(
            missing_static_valid == 0,
            "view {i} lost {missing_static_valid}/{expected_static_valid} static correspondences"
        );
        dynamic_person_pixels += moving_people;
        dynamic_room_pixels += moving_room;
        image::save_buffer(
            directory.join(format!("flow_{i:02}.png")),
            &rgb,
            width,
            height,
            image::ColorType::Rgb8,
        )?;
        std::fs::write(
            directory.join(format!("flow_{i:02}.f32")),
            &source.optical_flow,
        )?;
        reports.push(serde_json::json!({"view":i,"valid_pixels":valid,"visible_pixels":visible,"moving_person_pixels":moving_people,"moving_room_pixels":moving_room,"maximum_displacement_pixels":magnitude,"static_camera_reprojection_p99_pixels":p99,"expected_static_valid_pixels":expected_static_valid,"missing_static_valid_pixels":missing_static_valid}));
    }
    Ok(
        serde_json::json!({"moving_person_pixels":dynamic_person_pixels,"moving_room_pixels":dynamic_room_pixels,"views":reports}),
    )
}
