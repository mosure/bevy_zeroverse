//! Bounded optical proposals for a person inside an adjoining room.
use super::super::{
    coverage::{Coverage, VisibilityView},
    diversity::{self, Track},
    multiview,
};
use super::*;
use crate::scene::procedural_indoor::layout::{stream, IndoorManifest};
use rand::Rng;

fn place_route(camera: &mut IndoorCamera, eye: Vec3, direction: Vec3, rng: &mut impl Rng) {
    let path = camera.end - camera.start;
    let heading = direction.x.atan2(direction.z) - path.x.atan2(path.z)
        + if rng.random_bool(0.5) {
            std::f32::consts::PI
        } else {
            0.
        }
        + rng.random_range(-0.45..0.45);
    let rotation = Quat::from_rotation_y(heading);
    let start = camera.start;
    let fit = |p| eye + rotation * (p - start);
    camera.start = eye;
    camera.end = fit(camera.end);
    if let Some(m) = &mut camera.motion {
        for p in m.control.iter_mut().chain(&mut m.route) {
            *p = fit(*p);
        }
    }
}

fn group_spacing(
    cameras: &[IndoorCamera],
    i: usize,
    c: &IndoorCamera,
    policy: &multiview::MultiViewSettings,
) -> bool {
    let tracks: Vec<_> = cameras
        .iter()
        .enumerate()
        .map(|(j, other)| Track::new(if i == j { c } else { other }))
        .collect();
    diversity::geometry(&tracks, None).is_none_or(|g| g.accepts(policy))
}

fn install_if_connected(
    cameras: &mut [IndoorCamera],
    views: &mut [Vec<VisibilityView>],
    i: usize,
    candidate: IndoorCamera,
    coverage: &Coverage,
    policy: &multiview::MultiViewSettings,
    tree: &mut multiview::SpanningTree,
) -> bool {
    let next = coverage.checkpoints(&candidate);
    let previous_views = std::mem::replace(&mut views[i], next);
    let previous = std::mem::replace(&mut cameras[i], candidate);
    if tree.accepts(cameras, views, coverage, policy, Some(i)) {
        return true;
    }
    cameras[i] = previous;
    views[i] = previous_views;
    false
}

/// Reuse calibrated paths from the accepted prefix. Try at most one foreground
/// peer per rig, retaining the original if its alternative gaze disconnects the graph.
pub(super) fn share_occupant(
    scene: &mut IndoorManifest,
    slot: usize,
    coverage: &Coverage,
    views: &mut [Vec<VisibilityView>],
) {
    let Some((point, head)) = coverage.person_in_view(&views[slot][0]) else {
        return;
    };
    let times = &multiview::CHECK_TIMES;
    let Some(policy) = scene.camera_settings.multiview.as_ref() else {
        return;
    };
    let sampled_baseline = scene.generator_version >= super::super::POLICY_FRAMING_VERSION;
    if sampled_baseline && policy.target_variation == 0. {
        return;
    }
    let origin = scene.cameras[slot].start;
    let mut peers: Vec<_> = (1..scene.cameras.len())
        .filter(|&i| {
            i != slot
                && !scene.cameras[i].is_ceiling_mounted()
                && scene.cameras[i]
                    .motion
                    .as_ref()
                    .is_none_or(|m| m.orientations.is_none())
        })
        .collect();
    if peers
        .iter()
        .any(|&i| views[i].iter().all(|v| coverage.sees_body_patch(v, point)))
    {
        return;
    }
    peers.sort_by(|&a, &b| {
        scene.cameras[a]
            .start
            .distance_squared(origin)
            .total_cmp(&scene.cameras[b].start.distance_squared(origin))
    });
    let mut tree = multiview::SpanningTree::default();
    let mut original_tree = false;
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"BodyPeer"));
    let mut graph_tests = 0;
    let direction = (point - origin).with_y(0.).normalize_or_zero();
    // A narrow doorway may expose the torso but little else when looking
    // straight at it. Before moving any eye, try the same person's head at
    // the original baseline. Two successive gaze steps still respect a
    // reduced target variation. No additional route draws or graph budget.
    let portrait = head.filter(|_| scene.generator_version >= 480);
    let gaze_trials = 1 + usize::from(portrait.is_some());
    for trial in 0..gaze_trials + 3 {
        let move_eye = trial >= gaze_trials;
        let step = policy.target_variation;
        let (aim, variation) = match (trial, portrait) {
            (1, Some(head)) => (head, step + step * (1. - step)),
            _ => (point, step),
        };
        for &i in peers.iter().take(8) {
            let mut camera = scene.cameras[i].clone();
            scene.camera_diagnostics.shared_subject_candidates += 1;
            if move_eye {
                // Translate a slot's own route to another bearing on the opening.
                // Rotate the horizontal travel direction while preserving its arc length.
                // Keep the sampled distance and height to the subject camera.
                // The earlier proposal radius is part of archived rig replay.
                let offset = camera.start - origin;
                let separation = if sampled_baseline {
                    offset.xz().length()
                } else {
                    rng.random_range(policy.min_baseline.max(0.45)..=policy.min_baseline.max(1.9))
                };
                let sign = if rng.random_bool(0.5) { 1. } else { -1. };
                let bearing = Quat::from_rotation_y(rng.random_range(-0.72..0.72)) * direction;
                let height = if sampled_baseline {
                    offset.y
                } else {
                    rng.random_range(-0.18..0.18)
                };
                let eye = origin + bearing * separation * sign + Vec3::Y * height;
                place_route(&mut camera, eye, direction, &mut rng);
                if scene
                    .cameras
                    .iter()
                    .enumerate()
                    .any(|(j, c)| j != i && super::bodies_overlap(c, &camera))
                {
                    continue;
                }
            }
            if sampled_baseline {
                camera.target = camera.target.lerp(aim, variation);
                if let Some(m) = &mut camera.motion {
                    m.target_end = m.target_end.lerp(aim, variation);
                }
            } else {
                camera.aim_at(point);
                if let Some(m) = &mut camera.motion {
                    m.target_end = point;
                }
            }
            // Retain support for the original body patch, even on the
            // head-framing retry. Check intermediate poses there as well.
            let sees_patch =
                |k: usize| coverage.sees_body_patch(&coverage.frustum_at(&camera, times[k]), point);
            if ![0, 2, 4].into_iter().all(sees_patch)
                || (trial == 1 && !move_eye && ![1, 3].into_iter().all(sees_patch))
                || !coverage.suitable(&camera, false)
                || !coverage.clearance.curve_clear(scene, &camera)
            {
                continue;
            }
            if move_eye && !group_spacing(&scene.cameras, i, &camera, policy) {
                continue;
            }
            if !original_tree {
                original_tree = tree.accepts(&scene.cameras, views, coverage, policy, None);
            }
            graph_tests += 1;
            if install_if_connected(
                &mut scene.cameras,
                views,
                i,
                camera,
                coverage,
                policy,
                &mut tree,
            ) {
                scene.camera_diagnostics.shared_subject_updates += 1;
                return;
            }
            if graph_tests == 6 {
                return;
            }
        }
    }
}
