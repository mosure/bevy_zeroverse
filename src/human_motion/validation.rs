//! Conservative geometric admission checks. Guidance is never a collision guarantee.
use super::MotionPlan;
use crate::scene::procedural_indoor::layout::IndoorManifest;
use bevy::prelude::*;

pub fn bounds_overlap(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    a.0.cmplt(b.1).all() && a.1.cmpgt(b.0).all()
}

pub fn point_inside(p: Vec3, bounds: (Vec3, Vec3), margin: f32) -> bool {
    p.cmpgt(bounds.0 - Vec3::splat(margin)).all() && p.cmplt(bounds.1 + Vec3::splat(margin)).all()
}

pub fn path_distance(p: Vec3, plan: &MotionPlan) -> f32 {
    plan.request
        .waypoints
        .windows(2)
        .map(|w| {
            let a = w[0].position.with_y(0.0);
            let b = w[1].position.with_y(0.0);
            let d = b - a;
            p.with_y(0.0).distance(
                a + d * ((p.with_y(0.0) - a).dot(d) / d.length_squared().max(1e-9)).clamp(0.0, 1.0),
            )
        })
        .fold(f32::INFINITY, f32::min)
}

pub fn expected_position(plan: &MotionPlan, frame: usize) -> Vec3 {
    let points = &plan.request.waypoints;
    let next = points.partition_point(|w| w.frame < frame);
    if next == 0 {
        return points[0].position;
    }
    if next == points.len() {
        return points[next - 1].position;
    }
    let (a, b) = (&points[next - 1], &points[next]);
    a.position.lerp(
        b.position,
        (frame - a.frame) as f32 / (b.frame - a.frame) as f32,
    )
}

pub fn validate_behavior(
    plan: &MotionPlan,
    clip: &burn_human_motion::MotionClip,
) -> Result<(), String> {
    let a = clip.frames.first().unwrap().root_translation;
    let b = clip.frames.last().unwrap().root_translation;
    let excursion = clip
        .frames
        .iter()
        .map(|f| f.root_translation.with_y(0.0).distance(a.with_y(0.0)))
        .fold(0.0, f32::max);
    match plan.behavior.as_str() {
        "sit" if a.y - b.y < 0.18 => Err("sit prompt did not produce a sitting transition".into()),
        "stand" if b.y - a.y < 0.18 => {
            Err("stand prompt did not produce a standing transition".into())
        }
        _ if (matches!(plan.behavior.as_str(), "enter" | "leave" | "walk")
            || plan
                .prompt_recipe
                .as_ref()
                .is_some_and(|r| r.gait.is_some()))
            && excursion < 0.40 =>
        {
            Err("locomotion prompt produced insufficient displacement".into())
        }
        _ => Ok(()),
    }
}

/// The room sampler only assigns these gaits to level floors. Check the
/// *retargeted* body: a correct root path can conceal a folded or floating gait.
#[cfg(feature = "human_motion")]
#[derive(Default)]
pub(super) struct WalkingPosture {
    tilted_frames: usize,
    airborne_frames: usize,
}

#[cfg(feature = "human_motion")]
impl WalkingPosture {
    pub fn check(
        &mut self,
        actions: &[super::ActionPhase],
        frame: usize,
        joints: &[Vec3],
        stature: f32,
    ) -> Result<(), String> {
        // A squat, floor reach or jump at a scheduled stop can intentionally
        // leave upright walking posture. Allow its approach and recovery too.
        if actions.iter().any(|a| {
            (a.start_frame.saturating_sub(8)..=a.end_frame.saturating_add(8)).contains(&frame)
        }) {
            *self = Self::default();
            return Ok(());
        }
        let torso = joints[2] - joints[0]; // shoulder midpoint relative to hips
        let tilted = torso.y < 0.5 * torso.length(); // over 60 degrees from upright
        let lowest_foot = [15, 16, 19, 20]
            .into_iter()
            .map(|i| joints[i].y)
            .fold(f32::INFINITY, f32::min);
        let airborne = lowest_foot > 0.12 * stature / 1.75;
        self.tilted_frames = if tilted { self.tilted_frames + 1 } else { 0 };
        self.airborne_frames = if airborne {
            self.airborne_frames + 1
        } else {
            0
        };
        if self.tilted_frames >= 10 {
            return Err(format!(
                "frame {frame}: walking torso stayed over 60 degrees from upright"
            ));
        }
        if self.airborne_frames >= 10 {
            return Err(format!(
                "frame {frame}: both walking feet stayed above the floor"
            ));
        }
        Ok(())
    }
}

pub fn validate_positions(
    scene: &IndoorManifest,
    positions: &[Vec3],
    bounds: (Vec3, Vec3),
    obstacles: &[(Vec3, Vec3)],
) -> Result<(), String> {
    if positions.iter().any(|p| !p.is_finite()) {
        return Err("non-finite deformed body".into());
    }
    if bounds.0.y < -0.025 || bounds.1.y > scene.room_size.y - 0.03 {
        return Err(format!(
            "body intersects floor or ceiling (y {:.3}..{:.3})",
            bounds.0.y, bounds.1.y
        ));
    }
    if let Some(e) = &scene.envelope {
        if positions.iter().any(|p| {
            p.z < scene.room_size.z * 0.5 - 0.02
                && (!crate::scene::procedural_indoor::envelope::polygon::contains(
                    &e.footprint,
                    p.xz(),
                    0.005,
                ) || p.y < e.floor_height(p.xz()) - 0.025
                    || p.y > scene.ceiling_height(p.xz()) - 0.03)
        }) {
            return Err("deformed body intersects architectural envelope".into());
        }
    }
    for &obstacle in obstacles {
        if bounds_overlap(bounds, obstacle)
            && positions.iter().any(|&p| point_inside(p, obstacle, 0.008))
        {
            return Err(format!(
                "deformed body intersects obstacle {:?}..{:?}",
                obstacle.0.to_array(),
                obstacle.1.to_array()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::human_motion::{planning, HumanMotionConfig};
    use crate::scene::procedural_indoor::layout::IndoorLayout;
    #[cfg(feature = "human_motion")]
    #[test]
    fn gait_checks_allow_brief_flight_and_scheduled_floor_actions() {
        use crate::human_motion::{ActionPhase, MotionFamily};
        let mut posture = WalkingPosture::default();
        let mut joints = [Vec3::Y; 21];
        joints[2] += Vec3::Y * 0.5;
        for f in 0..9 {
            posture.check(&[], f, &joints, 1.75).unwrap();
        }
        joints[16].y = 0.03;
        posture.check(&[], 9, &joints, 1.75).unwrap();
        joints[16].y = 0.25;
        for f in 10..19 {
            posture.check(&[], f, &joints, 1.75).unwrap();
        }
        assert!(posture
            .check(&[], 19, &joints, 1.75)
            .unwrap_err()
            .contains("feet"));
        joints[16].y = 0.02;
        joints[2] = joints[0] + Vec3::X * 0.5;
        let phase = ActionPhase {
            family: MotionFamily::Floor,
            action: "pick_up".into(),
            hand: "left".into(),
            side: "left".into(),
            repetitions: 1,
            amplitude: 0.5,
            start_frame: 24,
            end_frame: 50,
            peak_pelvis_height: 0.5,
            clearance_radius: 0.9,
        };
        for f in 20..=58 {
            posture
                .check(std::slice::from_ref(&phase), f, &joints, 1.75)
                .unwrap();
        }
        for f in 59..68 {
            posture
                .check(std::slice::from_ref(&phase), f, &joints, 1.75)
                .unwrap();
        }
        assert!(posture
            .check(&[phase], 68, &joints, 1.75)
            .unwrap_err()
            .contains("torso"));
    }
    #[test]
    fn return_walk_is_moving_even_when_its_endpoints_coincide() {
        use burn_human_motion::{MotionClip, PoseFrame, RigDefinition, RigJoint, Waypoint};
        let config = HumanMotionConfig::default();
        let plan = MotionPlan {
            actor_id: 0,
            behavior: "walk".into(),
            support_chair: None,
            prompt_recipe: None,
            request: config.request(
                "A person walks and returns.".into(),
                9,
                [Vec3::ZERO, Vec3::X, Vec3::ZERO]
                    .into_iter()
                    .enumerate()
                    .map(|(i, p)| Waypoint {
                        frame: i * 2,
                        position: p,
                        heading: None,
                        constrain_height: true,
                    })
                    .collect(),
            ),
        };
        let rig = RigDefinition {
            id: "one-joint-test".into(),
            joints: vec![RigJoint {
                name: "root".into(),
                parent: None,
                offset: Vec3::ZERO,
                bind_rotation: Quat::IDENTITY,
            }],
        };
        let mut clip = MotionClip {
            schema_version: 1,
            rig,
            fps: 20.0,
            provenance: "test".into(),
            identity: None,
            frames: [Vec3::ZERO, Vec3::X, Vec3::ZERO]
                .map(|p| PoseFrame {
                    root_translation: p,
                    local_rotations: vec![Quat::IDENTITY],
                    foot_contacts: [true; 4],
                })
                .to_vec(),
        };
        assert!(validate_behavior(&plan, &clip).is_ok());
        for frame in &mut clip.frames {
            frame.root_translation = Vec3::ZERO;
        }
        assert!(validate_behavior(&plan, &clip).is_err());
    }
    #[test]
    fn swept_routes_respect_glass_furniture_and_doorway() {
        let mut scene =
            IndoorManifest::generate_with_humans(34, IndoorLayout::Mixed, 0.5, 0, 0.0).unwrap();
        let door = scene.entry_door.as_mut().unwrap();
        door.program.mechanism =
            crate::scene::procedural_indoor::architecture::doors::DoorMechanism::Hinged;
        door.program.opening = 1.;
        door.width = 1.3;
        let boxes = planning::obstacles(&scene, usize::MAX, None);
        let z = scene.room_size.z * 0.5;
        let a = Vec3::new(scene.door_x, 0.0, z - 0.8);
        let b = a.with_z(z + 0.8);
        assert!(planning::segment_clear(a, b, 1.8, 0.34, &boxes));
        assert!(!planning::segment_clear(
            Vec3::new(0.0, 0.0, z - 0.8),
            Vec3::new(0.0, 0.0, z + 0.8),
            1.8,
            0.34,
            &boxes
        ));
        let block = (Vec3::new(-0.3, 0.0, -0.3), Vec3::new(0.3, 1.0, 0.3));
        let path = planning::route(
            &scene,
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            1.8,
            0.34,
            &[block],
        )
        .unwrap();
        assert!(path.len() > 2);
        assert!(path
            .windows(2)
            .all(|p| planning::segment_clear(p[0], p[1], 1.8, 0.34, &[block])));
    }
    #[test]
    fn policies_are_bounded_and_reproducible() {
        for bad in [
            r#"{"fraction":-1}"#,
            r#"{"batch_size":9}"#,
            r#"{"frames":41}"#,
            r#"{"unknown":1}"#,
        ] {
            assert!(HumanMotionConfig::parse(bad).is_err());
        }
        let config = HumanMotionConfig {
            fraction: 1.0,
            ..Default::default()
        };
        let mut prompts = std::collections::HashSet::new();
        let (mut plans_total, mut travel_total) = (0, 0);
        for seed in 0..128 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.4, 0, 0.7)
                    .unwrap();
            planning::prepare_scene(&mut scene, &config).unwrap();
            let (a, _) = planning::plan(&scene, &config).unwrap();
            let (b, _) = planning::plan(&scene, &config).unwrap();
            assert_eq!(
                serde_json::to_string(&a).unwrap(),
                serde_json::to_string(&b).unwrap()
            );
            assert!(a.len() <= config.max_actors);
            for plan in a {
                plan.request.validate().unwrap();
                plans_total += 1;
                travel_total += usize::from(
                    plan.prompt_recipe
                        .as_ref()
                        .is_some_and(|r| r.gait.is_some()),
                );
                prompts.insert(plan.request.prompt);
            }
        }
        assert!(
            prompts.len() > 30,
            "insufficient prompt variation: {}",
            prompts.len()
        );
        assert!(travel_total * 4 > plans_total, "geometry retries collapsed weighted travel into stationary gestures: {travel_total}/{plans_total}");
    }

    #[test]
    fn explicit_prompts_preserve_contact_furniture_and_reject_invalid_ids() {
        let scene =
            IndoorManifest::generate_with_humans(0, IndoorLayout::Mixed, 0.35, 2, 0.7).unwrap();
        let mut config = HumanMotionConfig {
            fraction: 1.0,
            frames: 120,
            locomotion_fraction: 0.,
            ..Default::default()
        };
        let automatic = planning::plan(&scene, &config)
            .unwrap()
            .0
            .into_iter()
            .find(|p| p.support_chair.is_some())
            .unwrap();
        config.fraction = 0.0;
        config.trajectories = vec![crate::human_motion::HumanTrajectory {
            actor_id: automatic.actor_id,
            prompt: automatic.request.prompt,
            waypoints: automatic.request.waypoints,
            support_chair: automatic.support_chair,
        }];
        let (explicit, rejected) = planning::plan(&scene, &config).unwrap();
        assert!(rejected.is_empty());
        assert_eq!(explicit[0].support_chair, automatic.support_chair);
        config.trajectories[0].support_chair = Some(usize::MAX);
        assert!(planning::plan(&scene, &config).is_err());
    }
}
