//! Fit hand use after the chair, worktop, screens and clutter have settled.
//! A failed reach keeps the admitted pose. It cannot displace a neighbour,
//! resample a person, move a chair or remove a prop.
use super::super::contact::WorktopContact;
use super::*;
use crate::scene::procedural_indoor::{envelope::polygon, layout::IndoorObject};

pub(in crate::scene::procedural_indoor) mod rim;

pub(in super::super) const VERSION: u32 = 489;

/// Intersect the arm's horizontal heading with the usable part of a convex
/// desktop. Shrink by the palm margin and reserve the fingertip span at the
/// far end. Worktop outlines have positive winding in the local XZ plane.
pub(super) fn desk_target(
    surface: &WorktopContact,
    origin: Vec3,
    goal: Vec3,
    reach: f32,
    s: f32,
) -> Option<Vec3> {
    let delta = goal - origin;
    let direction = delta.xz().try_normalize()?;
    let mut near = 0.18 * s;
    let mut far = (reach * reach - delta.y * delta.y).max(0.).sqrt() - 0.001 * s;
    if near >= far {
        return None;
    }
    for (p, q) in polygon::edges(&surface.outline) {
        let side = q - p;
        let required = 0.046 * s * side.length() - side.perp_dot(origin.xz() - p);
        let rate = side.perp_dot(direction);
        if rate > 0. {
            near = near.max(required / rate);
        } else if rate < 0. {
            far = far.min(required / rate - 0.15 * s);
        } else if required > 0. {
            return None;
        }
        if near > far {
            return None;
        }
    }
    let p = origin.xz() + direction * delta.xz().length().clamp(near, far);
    Some(Vec3::new(p.x, goal.y, p.y))
}

/// Work near the keys, pause with a forearm drawn back, or rest it over
/// the corresponding thigh. Keep the same trunk and installed seat height.
fn aim(h: &mut IndoorHuman, arm: usize, offset: Vec3) {
    let pose = h.pose_program.as_mut().unwrap();
    let torso = pose.torso_rotation().inverse();
    pose.aim_wrist(arm, torso * (offset - h.joints[5 + 4 * arm]), h.stature);
}

fn pose_at_desk(
    scene: &IndoorManifest,
    base: &IndoorHuman,
    table: &IndoorObject,
    columns: &PlacementStructure,
) -> Option<IndoorHuman> {
    let worker = base.pose == HumanPoseKind::SeatedWorking;
    let mut rng = stream(base.seed, u64::from_le_bytes(*b"DeskRest"));
    let s = base.stature / 1.75;
    let top = table.position.y + table.size.y - base.position.y;
    if !worker
        && (base.joints[7].y.min(base.joints[11].y) < top + 0.07 * s || rng.random_bool(0.12))
    {
        return None;
    }
    let fit = crate::scene::procedural_indoor::layout::SeatFit::new(base.chair?, table.id);
    let lead = rng.random_range(0..2);
    let both = worker && rng.random_bool(0.55);
    let lengths = base.arm_lengths();
    let reach = 0.95 * (lengths[0] + lengths[1]);
    let mut h = base.clone();
    let mut surface = std::cell::OnceCell::new();
    for proposal in 0..6 {
        if proposal != 0 {
            h.clone_from(base);
        }
        let active = lead ^ (proposal % 2);
        let mut plant = [None; 2];
        match proposal {
            // A speaker may keep the original raised gesture in the other arm.
            0 if !worker => {
                if !poses::table::rest_hands(&mut h, 0, scene.generator_version) {
                    return None;
                }
            }
            0..=2 => {
                let contact = surface.get_or_init(|| WorktopContact::new(base, table));
                for (arm, sign) in [-1., 1.].into_iter().enumerate() {
                    if arm != active && !(both && proposal == 0) {
                        if worker && proposal == 0 {
                            aim(
                                &mut h,
                                arm,
                                Vec3::new(
                                    sign * rng.random_range(0.14..0.26) * s,
                                    top + rng.random_range(0.075..0.135) * s,
                                    -rng.random_range(0.22..0.38) * s,
                                ),
                            );
                        }
                        continue;
                    }
                    let root = base.joints[5 + 4 * arm];
                    let target = Vec3::new(
                        sign * rng.random_range(0.11..0.26) * s,
                        top + 0.045 * s,
                        -rng.random_range(0.26..0.42) * s,
                    );
                    plant[arm] = desk_target(contact, root, target, reach, s);
                    let low = target.with_y(top + rng.random_range(0.067..0.103) * s);
                    aim(&mut h, arm, low);
                }
            }
            3 | 4 => {
                // The wrist can tuck beside the waist when the desk is too
                // close to put the whole hand between the top and the thigh.
                let sign = if active == 0 { -1. } else { 1. };
                let hip = base.joints[13 + 4 * active];
                let goal = Vec3::new(
                    sign * rng.random_range(0.175..0.24) * s,
                    hip.y + rng.random_range(0.155..0.234) * s,
                    -rng.random_range(0.12..0.205) * s,
                );
                aim(&mut h, active, goal);
            }
            _ => {
                // A pulled-out seat can be well beyond reach of the desk.
                for i in [1, 2] {
                    poses::table::rest_hands(&mut h, i, scene.generator_version);
                }
            }
        }
        let pose = h.pose_program.as_ref()?;
        h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
        if let Some(contact) = surface
            .get_mut()
            .filter(|_| plant.iter().any(Option::is_some))
        {
            contact.palms = [false; 2];
            for (arm, wrist) in plant.into_iter().enumerate() {
                if let Some(wrist) = wrist {
                    contact.try_palm(&mut h, arm, wrist, reach);
                }
            }
            if contact.palms != [false; 2] {
                h.worktop_contact = Some(contact.clone());
            }
        }
        update_bounds(&mut h);
        if placement_clear_at_seat(scene, &h, columns, Some(&fit)) {
            return Some(h);
        }
    }
    None
}

pub(super) fn settle_desk_hands(scene: &mut IndoorManifest, columns: &PlacementStructure) {
    if scene.generator_version < VERSION {
        return;
    }
    for i in 0..scene.humans.len() {
        let h = &scene.humans[i];
        if !matches!(
            h.pose,
            HumanPoseKind::SeatedWorking | HumanPoseKind::SeatedTalking
        ) || h.worktop_contact.is_some()
            || h.waiting_seat().is_some()
            || h.pose_program.is_none()
            || h.exercise_support().is_some()
        {
            continue;
        }
        let Some(table) = h
            .chair
            .and_then(|id| scene.objects[id].interaction_target)
            .map(|id| &scene.objects[id])
            .filter(|o| o.kind == ObjectKind::Desk)
        else {
            continue;
        };
        if let Some(fitted) = pose_at_desk(scene, h, table, columns) {
            scene.humans[i] = fitted;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seated_reach_preserves_both_margins_on_rotated_desks() {
        for angle in [-0.7, 0., 0.37, 1.25] {
            let local = Quat::from_rotation_y(angle);
            let outline = [(-0.6, -0.97), (0.6, -0.97), (0.6, -0.28), (-0.6, -0.28)]
                .map(|(x, z)| (local * Vec3::new(x, 0., z)).xz())
                .to_vec();
            let top = WorktopContact {
                table: 0,
                height: 0.75,
                outline,
                palms: [false; 2],
            };
            let root = local * Vec3::new(0.19, 1.04, 0.);
            for z in [-0.17, -0.39, -0.75] {
                let goal = local * Vec3::new(0.15, 0.795, z);
                let wrist = desk_target(&top, root, goal, 0.52, 1.).unwrap();
                let heading = (wrist - root).with_y(0.).normalize();
                assert!(wrist.distance(root) < 0.52 && top.contains(wrist, 0.045));
                assert!(top.contains(wrist + 0.15 * heading, 0.045));
                assert!((wrist.y - goal.y).abs() < 1e-6);
                assert_eq!(Some(wrist), desk_target(&top, root, goal, 0.52, 1.));
            }
            assert!(desk_target(&top, root, root, 0.52, 1.).is_none());
            for goal in [
                Vec3::new(0.15, 0.4, -0.4),
                Vec3::new(0.19, 0.80, 0.32),
                Vec3::new(0.7, 0.80, -0.1),
            ] {
                assert!(desk_target(&top, root, local * goal, 0.52, 1.).is_none());
            }
        }
    }

    #[test]
    fn occupied_desks_replay_after_fitting_and_keep_a_range_of_hand_heights() {
        let sample = || {
            IndoorManifest::generate_with_humans(549, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap()
        };
        let a = sample();
        let b = sample();
        super::super::super::validate(&a).unwrap();
        assert_eq!(a.humans, b.humans);
        let mut wrists = Vec::new();
        for h in &a.humans {
            let Some(t) = h
                .chair
                .and_then(|id| a.objects[id].interaction_target)
                .map(|id| &a.objects[id])
                .filter(|t| t.kind == ObjectKind::Desk)
            else {
                continue;
            };
            let height = t.position.y + t.size.y - h.position.y;
            for i in [7, 11] {
                wrists.push(h.joints[i].y - height);
            }
            if let Some(w) = &h.worktop_contact {
                assert_eq!(t.id, w.table);
                for (i, &plant) in w.palms.iter().enumerate() {
                    if plant {
                        let [wrist, hand] = [7, 8].map(|k| h.joints[k + 4 * i]);
                        assert!(w.contains(wrist, 0.044 * h.stature / 1.75));
                        assert!(w.contains(hand * 2. - wrist, 0.044 * h.stature / 1.75));
                    }
                }
            }
        }
        assert!(wrists.iter().any(|&w| w.abs() < 0.08) && wrists.iter().any(|&w| w > 0.18));
    }

    #[test]
    fn hands_and_knees_clear_desk_hardware_without_losing_the_occupant() {
        use crate::scene::procedural_indoor::{
            humans::{build_human, poses::contact_tests::contact_above},
            objects,
            validation::validate_layout,
        };
        use IndoorLayout::{Library, Mixed};
        for (seed, layout, owner, device) in [
            (
                5_021_002,
                Mixed,
                7_636_113_841_354_615_797,
                ObjectKind::Mouse,
            ),
            (
                5_022_375,
                Mixed,
                10_494_350_490_704_710_539,
                ObjectKind::Mouse,
            ),
            (
                5_023_238,
                Mixed,
                7_747_076_118_342_196_687,
                ObjectKind::Mouse,
            ),
            (
                5_024_745,
                Library,
                1_159_618_298_305_450_169,
                ObjectKind::Laptop,
            ),
            // A knee under the reception desk cleared the keyboard
            // diagonally while falling inside its padded box.
            (
                5_908_123,
                Mixed,
                2_462_588_726_511_252_399,
                ObjectKind::Keyboard,
            ),
        ] {
            let scene = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.45).unwrap();
            validate_layout(&scene).unwrap();
            let h = scene.wearer(owner);
            let table = scene.objects[h.chair.unwrap()].interaction_target.unwrap();
            let asset = scene
                .objects
                .iter()
                .find(|o| o.support == Some(table) && o.kind == device)
                .unwrap();
            assert!(crate::scene::procedural_indoor::humans::supported_prop_clear(&scene, asset));
            let mut mesh = objects::build_manifest_object(&scene, asset);
            let local =
                h.transform().compute_affine().inverse() * asset.transform().compute_affine();
            for g in mesh.parts.values_mut() {
                for p in &mut g.positions {
                    *p = local.transform_point3(Vec3::from_array(*p)).to_array();
                }
            }
            // Start just below the desktop to test even the laptop base.
            let cutoff = local.translation.y - 0.01;
            assert!(
                !contact_above::<false>(cutoff, &mesh, &build_human(h), None),
                "{seed} {device:?}"
            );
        }
    }
}
