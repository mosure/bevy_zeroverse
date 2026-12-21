//! Bounded optical proposals for a person inside an adjoining room.
use super::super::{
    coverage::{Coverage, VisibilityView},
    diversity, multiview,
};
use super::*;
use crate::scene::procedural_indoor::layout::{stream, IndoorManifest};
use rand::Rng;

pub(super) const DETAIL_VERSION: u32 = 531;

/// Move toward the clear part of an already visible opening on the circle
/// set by the admitted eye separation. Keep some lateral parallax, and let
/// close cameras back away if advancing would carry the route into the bay.
fn through_opening(
    origin: Vec2,
    person: Vec2,
    (center, half_width): (Vec2, f32),
    radius: f32,
    travel: f32,
    near: bool,
    rng: &mut impl Rng,
) -> Option<(Vec2, f32)> {
    let axis = (person - center).try_normalize()?;
    let toward = center - origin;
    let across = toward - axis * toward.dot(axis);
    // Leave depth as well as sideways displacement even at oblique jambs.
    let shift = if near {
        // Centre the initial sightline in the opening. The graph checks
        // still decide whether this bearing is useful for reconstruction.
        across
    } else {
        across * rng.random_range(0.75..=1.)
    }
    .clamp_length_max(radius * 0.85);
    let along = (radius * radius - shift.length_squared()).max(0.).sqrt();
    let reserve = if near { 0.25 } else { travel };
    let sign = if toward.dot(axis) > along + reserve {
        1.
    } else {
        -1.
    };
    let eye = origin + shift + sign * axis * along;
    // For a poorly resolved subject, try a retreat from the near pose.
    // Spend up to half the travel recovering half the transverse offset to
    // the original sightline. This leaves room at the jamb on both sides
    // and avoids tracking straight back along the initial viewing ray.
    if near && travel > 0. {
        let lateral = (shift * 0.5).clamp_length_max(0.5 * travel);
        let depth = (travel * travel - lateral.length_squared()).sqrt();
        let retreat = -axis * depth - lateral;
        return Some((eye, retreat.x.atan2(retreat.y)));
    }
    // The sign that places a camera on the circle must not dictate its
    // motion. In a narrow hall the far pose often has space to approach
    // the opening, while the closer pose can retreat into the same aisle.
    let can_approach = (center - eye).dot(axis) > travel;
    let travel_sign = if can_approach && !near && rng.random_bool(0.56) {
        1.
    } else {
        -1.
    };
    let aim = (person - eye).try_normalize()? * travel_sign;
    let cone = (half_width * 0.6).atan2(center.distance(eye)).min(0.45);
    let yaw = aim.x.atan2(aim.y) + rng.random_range(-cone..=cone);
    Some((eye, yaw))
}

/// When a portrait puts the near ray against a jamb, keep the eye and
/// the lateral direction of travel. Limit the turn to what is needed to
/// keep the endpoint in the aisle. The whole route is still tested below.
fn along_opening(eye: Vec2, travel: Vec2, opening: Vec2) -> Option<(Vec2, f32)> {
    let inward = opening - eye;
    let radius = inward.length();
    let length = travel.length();
    if length <= 1e-4 || length >= 2. * radius || (inward - travel).length() >= radius {
        return None;
    }
    let radial = inward / radius;
    // A chord with radial component L / (2R) ends at the same
    // distance R from the opening. Allow another quarter of the shorter
    // of L and R inwards. The endpoint retains at least half the initial
    // squared distance, and an oblique approach need not turn as far.
    let max_radial = 0.5 * length / radius + 0.25 * (radius / length).min(1.);
    let along = max_radial.min(radial.dot(travel) / length).min(1.);
    let lateral = (1. - along * along)
        .sqrt()
        .copysign(radial.perp_dot(travel));
    let heading = radial * along + radial.perp() * lateral;
    Some((eye, heading.x.atan2(heading.y)))
}

fn place_route(camera: &mut IndoorCamera, eye: Vec3, heading: f32) {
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
pub(in super::super) fn share_occupant(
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
    // A very distant wide-angle peer can see all four body landmarks
    // yet contribute almost no pixels. Keep such a view as the fallback.
    // If the existing support is weak, require a *better* proposal at all
    // checkpoints. This never rejects a rig or enlarges the search budget.
    let mut min_area = 0.;
    for &i in &peers {
        if !views[i].iter().all(|v| coverage.sees_body_patch(v, point)) {
            continue;
        }
        if scene.generator_version < DETAIL_VERSION || min_area > 0. {
            // Two natural witnesses already provide independent evidence.
            return;
        }
        // Half the primary's linear scale, capped once an 18 cm patch
        // spans 1/60 of the short edge. Keep naturally distant scenes.
        min_area = views[slot]
            .iter()
            .map(|v| 0.25 * v.body_patch_area(point))
            .fold((0.08 / 0.18) / (60. * 60.), f32::min);
        if views[i]
            .iter()
            .all(|v| v.body_patch_area(point) >= min_area)
        {
            return;
        }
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
    let mut blocked_portrait = [false; 8];
    for trial in 0..gaze_trials + 3 {
        let move_eye = trial >= gaze_trials;
        // Keep both fixed-eye gazes ahead of any move. When the only
        // witness is poorly resolved, trade one free bearing for a
        // closer look. No extra proposal or graph budgets.
        let near = min_area > 0. && trial == gaze_trials + 1;
        let opening = if (near || trial == gaze_trials + 2) && scene.generator_version >= 527 {
            coverage.occupied_opening(scene, origin, point)
        } else {
            None
        };
        let step = policy.target_variation;
        let (aim, variation) = match (trial, portrait) {
            // Use the same two-step allowance as the stationary portrait
            // when a peer is looking back through a narrow passage.
            (_, Some(head)) if trial == 1 || (opening.is_some() && !near) => {
                (head, step + step * (1. - step))
            }
            _ => (point, step),
        };
        for (&i, blocked) in peers.iter().zip(&mut blocked_portrait) {
            let mut camera = scene.cameras[i].clone();
            let mut variation = variation;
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
                let path = camera.end - camera.start;
                let yaw = path.x.atan2(path.z);
                let guided = opening.and_then(|gap| {
                    if *blocked && !near {
                        if let Some(route) = along_opening(camera.start.xz(), path.xz(), gap.0) {
                            // This slot can already see the head and torso.
                            // Use half the second gaze adjustment so the
                            // peer retains more of the adjoining room.
                            variation = 0.5 * (step + variation);
                            return Some(route);
                        }
                    }
                    through_opening(
                        origin.xz(),
                        point.xz(),
                        gap,
                        separation,
                        path.xz().length(),
                        near,
                        &mut rng,
                    )
                });
                let (eye, turn) = if let Some((xz, heading)) = guided {
                    (Vec3::new(xz.x, camera.start.y, xz.y), heading - yaw)
                } else {
                    let sign = if rng.random_bool(0.5) { 1. } else { -1. };
                    let bearing = Quat::from_rotation_y(rng.random_range(-0.72..0.72)) * direction;
                    let height = if sampled_baseline {
                        offset.y
                    } else {
                        rng.random_range(-0.18..0.18)
                    };
                    let eye = origin + bearing * separation * sign + Vec3::Y * height;
                    let turn = direction.x.atan2(direction.z) - yaw
                        + if rng.random_bool(0.5) {
                            std::f32::consts::PI
                        } else {
                            0.
                        }
                        + rng.random_range(-0.45..0.45);
                    (eye, turn)
                };
                place_route(&mut camera, eye, turn);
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
            let sees_patch = |k: usize| {
                let v = coverage.frustum_at(&camera, times[k]);
                (min_area == 0. || v.body_patch_area(point) >= min_area)
                    && coverage.sees_body_patch(&v, point)
            };
            if ![0, 2, 4].into_iter().all(sees_patch)
                || ((min_area > 0. || opening.is_some() || trial == 1 && !move_eye)
                    && ![1, 3].into_iter().all(sees_patch))
                || !coverage.suitable(&camera, false)
            {
                continue;
            }
            if !coverage.clearance.curve_clear(scene, &camera) {
                // Spend one existing doorway proposal on this near miss.
                // Keep all five patch checks, route and graph admission.
                if scene.generator_version >= 536 && !move_eye && trial == 1 && min_area == 0. {
                    *blocked = true;
                }
                continue;
            }
            if move_eye && !diversity::accepts_replacement(&scene.cameras, i, &camera, policy) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocked_portrait_keeps_the_eye_and_limits_the_approach_on_either_side() {
        for seed in 0..256 {
            let mut rng = stream(seed, 433);
            let opening = Vec2::new(-2.1, 0.36);
            let radius = rng.random_range(0.5..3.);
            let normal =
                Vec2::from_angle(rng.random_range(-std::f32::consts::PI..std::f32::consts::PI));
            let start = opening - normal * radius;
            let len = radius * rng.random_range(0.08..1.68);
            for sign in [-1., 1.] {
                let delta = (normal + normal.perp() * 0.4 * sign).normalize() * len;
                let (eye, angle) = along_opening(start, delta, opening).unwrap();
                let chord = Vec2::new(angle.sin(), angle.cos()) * len;
                assert_eq!(eye, start);
                let limit = 0.5 * len * len / radius + 0.25 * len.min(radius);
                assert!((chord.length() - len).abs() < 2e-6);
                assert!(chord.dot(normal) <= delta.dot(normal) + 2e-6);
                assert!((chord.dot(normal) - limit.min(delta.dot(normal))).abs() < 2e-6);
                assert!((eye + chord).distance_squared(opening) >= 0.5 * radius * radius - 3e-6);
                assert!(chord.dot(normal.perp()) * sign > 0.);
                assert!(along_opening(start, -delta, opening).is_none());
            }
            assert!(along_opening(start, Vec2::ZERO, opening).is_none());
            assert!(along_opening(opening, normal, opening).is_none());
        }
    }

    #[test]
    fn portal_retry_uses_both_depth_directions_and_preserves_the_metric_baseline() {
        let mut toward = 0;
        let mut away = 0;
        let mut bearings = std::collections::BTreeSet::new();
        for seed in 0..256 {
            let mut r = stream(seed, 321);
            let center = Vec2::new(-2.4, 0.8);
            let axis =
                Vec2::from_angle(r.random_range(-std::f32::consts::PI..std::f32::consts::PI));
            let person = center + axis * 2.;
            let eye =
                center - axis * r.random_range(0.8..4.) + axis.perp() * r.random_range(-0.35..0.35);
            let separation = r.random_range(0.3..2.1);
            let travel = r.random_range(0.2..1.2);
            let choose = || {
                through_opening(
                    eye,
                    person,
                    (center, 0.58),
                    separation,
                    travel,
                    seed % 2 == 0,
                    &mut stream(seed, 77),
                )
                .unwrap()
            };
            let (p, yaw) = choose();
            assert_eq!((p, yaw), choose());
            assert!((p.distance(eye) - separation).abs() < 1e-5);
            assert!((p - center).dot(axis) < 0.);
            let movement = Vec2::new(yaw.sin(), yaw.cos());
            if movement.dot(axis) > 0. {
                toward += 1;
                assert!((p + movement * travel - center).dot(axis) < 1e-5);
            } else {
                away += 1;
            }
            bearings.insert((movement.dot(axis.perp()) * 100.).round() as i32);
        }
        assert!(toward > 40 && away > 40 && bearings.len() > 20);
    }
}
