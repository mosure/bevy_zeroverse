//! Give some working glances a nearby subject. Use the final panel transforms
//! and stored neck pose, independent of the capture rig and world rotation.
use super::*;
use crate::scene::procedural_indoor::{layout::IndoorObject, objects::computers};

pub(super) fn panel(screen: &IndoorObject, version: u32, uv: Vec2) -> (Vec3, Vec3) {
    let (center, extent, rotation) = match screen.kind {
        ObjectKind::Laptop => {
            let center = computers::laptop_screen_center(screen);
            let lid = Quat::from_rotation_x(PI * 0.5 - computers::lid_angle(screen));
            // Use only the middle of the open lid, clear of hinges and cameras.
            (center, screen.size.xy(), lid)
        }
        ObjectKind::Monitor | ObjectKind::Display => {
            let model = computers::display_parameters(screen);
            let glass = computers::displays::geometry_at_version(screen, &model, version);
            let center = glass.panel_transform.transform_point(Vec3::new(
                0.,
                glass.height_m * model.chin_fraction * 0.5,
                glass.panel_m * 0.5,
            ));
            (
                center,
                glass.active_size_m(&model),
                glass.panel_transform.rotation,
            )
        }
        _ => unreachable!(),
    };
    let tf = screen.transform();
    (
        tf.transform_point(center + rotation * (uv * extent).extend(0.)),
        tf.rotation * rotation * Vec3::Z,
    )
}

pub(super) fn choice(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    sight: &mut sight::Sightlines,
) -> Option<super::focus::Look> {
    if h.pose != HumanPoseKind::SeatedWorking || h.neighbor || h.portrait().is_none() {
        return None;
    }
    let pose = h.pose_program.as_ref()?;
    if pose.hand_fixation.is_some() || pose.exercise.is_some() {
        return None;
    }
    let desk = scene.objects[h.chair?].interaction_target?;
    let study_place = scene.has_study_places(&scene.objects[desk]);
    let mut rng = stream(h.seed, u64::from_le_bytes(*b"DeskLook"));
    if !rng.random_bool(0.80) {
        return None;
    }
    let focus = super::focus::Focus::new(h)?;
    scene
        .objects
        .iter()
        .filter(|o| {
            o.support == Some(desk)
                && (!study_place || o.interaction_target == h.chair)
                && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop)
        })
        .filter_map(|screen| {
            let uv = Vec2::new(rng.random_range(-0.26..0.26), rng.random_range(-0.17..0.22));
            let (target, normal) = panel(screen, scene.generator_version, uv);
            let delta = target - focus.eye;
            let distance = delta.length();
            if !(0.35..1.65).contains(&distance) || normal.dot(-delta) < 0.80 * distance {
                return None;
            }
            let look = focus.toward(target)?;
            if !sight.visible_object(scene, h, screen.id, look.eyes, target) {
                return None;
            }
            // Nearby screens requiring a smaller turn are preferred. Side monitors
            // and the laptop below a docked monitor can still be chosen.
            let cost = distance * 0.34 + look.yaw.abs() * 0.45 + rng.random_range(0.0..0.40);
            Some((cost, look))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, angles)| angles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_respects_the_installed_desk_blockers_and_hand_tasks() {
        let look = |room: &IndoorManifest, h: &IndoorHuman| {
            choice(room, h, &mut sight::Sightlines::default())
        };
        // In a room with mixed equipment the first worker to focus on
        // a screen can be using a single laptop. Exercise a real pair.
        let (mut scene, mut worker, panels) = (544..576)
            .find_map(|seed| {
                let scene = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Coworking,
                    0.52,
                    0,
                    1.,
                )
                .unwrap();
                let (worker, panels) = scene.humans.iter().find_map(|h| {
                    look(&scene, h)?;
                    let desk = scene.objects[h.chair?].interaction_target?;
                    let panels: Vec<_> = scene
                        .objects
                        .iter()
                        .filter(|o| {
                            o.support == Some(desk)
                                && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Laptop)
                        })
                        .cloned()
                        .collect();
                    (panels.len() >= 2).then(|| (h.clone(), panels))
                })?;
                Some((scene, worker, panels))
            })
            .expect("no occupied desk with a pair of displays in the coworking sample");
        let pose = worker.pose_program.as_ref().unwrap();
        let expected = look(&scene, &worker);
        let aim = expected.unwrap();
        assert_eq!((aim.yaw, aim.pitch), (worker.head_yaw, pose.head_pitch));
        assert_eq!(pose.seated_focus_m, Some(aim.distance_m));
        assert_eq!(look(&scene, &worker), expected);
        worker.pose_program.as_mut().unwrap().hand_fixation = Some(eyes::HandFixation {
            right_hand_weight: 0.5,
            engagement: 0.81,
        });
        assert!(look(&scene, &worker).is_none());
        worker.pose_program.as_mut().unwrap().hand_fixation = None;
        let n = scene.objects.len();
        for mut panel in panels.iter().cloned() {
            panel.support = None;
            panel.id = scene.objects.len();
            // A second item over the glass is not the selected screen.
            scene.objects.push(panel);
        }
        assert!(look(&scene, &worker).is_none());
        scene.objects.truncate(n);
        assert_eq!(look(&scene, &worker), expected);
        for panel in panels {
            scene.objects[panel.id].yaw += PI;
        }
        assert!(look(&scene, &worker).is_none());
    }
}
